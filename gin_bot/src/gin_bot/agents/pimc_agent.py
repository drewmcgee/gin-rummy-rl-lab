from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gin_bot import ginrl_pb2 as pb


@dataclass
class PublicState:
    to_act: int
    phase: int
    stock_count: int
    discard_top: int
    discard_mask: List[int]
    opp_discards: List[int]
    opp_pickups: List[int]
    hand: List[int]
    opponent_hand_size: int
    opponent_player: int


class GrpcGameInterface:
    def __init__(self, client, session_id: str, include_private: bool = True):
        self.client = client
        self.session_id = session_id
        self.include_private = include_private

    def snapshot(self) -> bytes:
        resp = self.client.snapshot(self.session_id)
        return resp.snapshot_id

    def restore(self, snapshot_id: bytes) -> Tuple[pb.Observation, List[pb.Action]]:
        resp = self.client.restore(self.session_id, snapshot_id)
        return resp.obs, list(resp.legal_actions)

    def set_determinization(self, opponent_player: int, opp_hand: Sequence[int], stock_order: Sequence[int]) -> None:
        self.client.set_determinization(self.session_id, opponent_player, list(opp_hand), list(stock_order))

    def step(self, action: pb.Action) -> Tuple[pb.Observation, float, bool, str, List[pb.Action]]:
        return self.client.step(self.session_id, action, include_private=self.include_private)


def _mask_to_ids(mask: Sequence[int]) -> List[int]:
    return [i for i, v in enumerate(mask) if int(v) != 0]


def _infer_opponent_hand_size(obs: pb.Observation, opponent_player: int) -> int:
    to_act = int(obs.to_act)
    phase = int(obs.phase)
    if phase == 1:  # NEED_DISCARD
        hand_to_act = 11
        hand_other = 10
    else:
        hand_to_act = 10
        hand_other = 10
    return hand_to_act if opponent_player == to_act else hand_other


def build_public_state(obs: pb.Observation, player_id: int) -> PublicState:
    if player_id == 0:
        hand = list(obs.hand_p0)
        opponent_player = 1
    else:
        hand = list(obs.hand_p1)
        opponent_player = 0

    if not hand:
        raise ValueError("PIMC requires include_private with your hand available.")

    discard_mask = list(obs.discard_pile)
    opp_discards = list(obs.opp_discards)
    opp_pickups = list(obs.opp_discard_pickups)
    opponent_hand_size = _infer_opponent_hand_size(obs, opponent_player)

    return PublicState(
        to_act=int(obs.to_act),
        phase=int(obs.phase),
        stock_count=int(obs.stock_count),
        discard_top=int(obs.discard_top),
        discard_mask=discard_mask,
        opp_discards=opp_discards,
        opp_pickups=opp_pickups,
        hand=hand,
        opponent_hand_size=opponent_hand_size,
        opponent_player=opponent_player,
    )


def sample_determinization(state: PublicState, rng: random.Random) -> Tuple[List[int], List[int]]:
    deck = set(range(52))
    discard = set(_mask_to_ids(state.discard_mask))
    if state.discard_top >= 0:
        discard.add(int(state.discard_top))

    known_opp = set(_mask_to_ids(state.opp_pickups)) - set(_mask_to_ids(state.opp_discards))
    your_hand = set(state.hand)

    unknown = list(deck - discard - known_opp - your_hand)
    opp_need = state.opponent_hand_size - len(known_opp)
    if opp_need < 0:
        raise ValueError("Known opponent cards exceed opponent hand size.")

    sampled_opp = rng.sample(unknown, opp_need) if opp_need > 0 else []
    opp_hand = list(known_opp) + list(sampled_opp)

    remaining = [c for c in unknown if c not in sampled_opp]
    rng.shuffle(remaining)
    if len(remaining) != state.stock_count:
        raise ValueError("Stock count mismatch in determinization sampler.")

    return opp_hand, remaining


def fixed_outcome_reward(info: str, reward_p0: float, player_id: int) -> float:
    base = reward_p0 if player_id == 0 else -reward_p0
    if base == 0:
        return 0.0
    term = (info or "").lower()
    if "gin" in term:
        return 1.1 if base > 0 else -1.1
    if "knock" in term:
        return 1.0 if base > 0 else -1.0
    return 0.0


class PIMCAgent:
    def __init__(
        self,
        ppo_model: torch.nn.Module,
        *,
        device: str,
        player_id: int = 0,
        top_n: int = 8,
        determinization_m: int = 16,
        rollout_policy: str = "meld_hunter",
        force_include_mh: bool = True,
        include_random_action: bool = False,
        reward_mode: str = "fixed_outcome",
        max_rollout_steps: int = 200,
        seed: Optional[int] = None,
        bc_model: Optional[torch.nn.Module] = None,
        debug: bool = False,
        force_include_knock: bool = False,
        force_include_gin: bool = False,
        knock_max_deadwood: int = -1,
    ):
        self.ppo_model = ppo_model
        self.bc_model = bc_model
        self.device = device
        self.player_id = player_id
        self.top_n = top_n
        self.determinization_m = determinization_m
        self.rollout_policy = rollout_policy
        self.force_include_mh = force_include_mh
        self.include_random_action = include_random_action
        self.reward_mode = reward_mode
        self.max_rollout_steps = max_rollout_steps
        self.rng = random.Random(seed)
        self.debug = debug
        self.force_include_knock = force_include_knock
        self.force_include_gin = force_include_gin
        self.knock_max_deadwood = knock_max_deadwood

        from gin_bot.meld_hunter_bot import pick_action_meld_hunter
        self.meld_hunter = pick_action_meld_hunter

        from gin_bot.minimal_ppo_gin_bot import (
            encode_obs_for_actor,
            index_to_action,
            legal_mask_from_actions,
            action_to_index,
        )
        self.encode_obs_for_actor = encode_obs_for_actor
        self.index_to_action = index_to_action
        self.legal_mask_from_actions = legal_mask_from_actions
        self.action_to_index = action_to_index

    def _candidate_actions(self, obs: pb.Observation, legal: List[pb.Action]) -> List[int]:
        obs_vec = self.encode_obs_for_actor(obs)
        obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.ppo_model(obs_t)
        logits = logits.squeeze(0)
        mask_np = self.legal_mask_from_actions(legal, gin_only_episode=False)
        mask_t = torch.tensor(mask_np, dtype=torch.bool, device=self.device)
        neg_inf = torch.finfo(logits.dtype).min
        masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=self.device, dtype=logits.dtype))
        probs = torch.softmax(masked_logits, dim=-1).cpu().numpy()

        legal_idxs = [i for i, v in enumerate(mask_np) if v]
        legal_probs = [(i, probs[i]) for i in legal_idxs]
        legal_probs.sort(key=lambda x: x[1], reverse=True)
        cand = [i for i, _ in legal_probs[: self.top_n]]

        if self.knock_max_deadwood >= 0:
            deadwood = int(getattr(obs, "deadwood_p0", -1))
            if self.player_id == 1:
                deadwood = int(getattr(obs, "deadwood_p1", -1))
            if deadwood >= 0 and deadwood > self.knock_max_deadwood:
                cand = [i for i in cand if int(self.index_to_action(i).type) != int(pb.KNOCK)]

        if self.force_include_mh:
            mh_action = self.meld_hunter(obs, legal)
            mh_idx = self.action_to_index(mh_action)
            if mh_idx not in cand:
                cand.append(mh_idx)

        if self.include_random_action:
            remaining = [i for i in legal_idxs if i not in cand]
            if remaining:
                cand.append(self.rng.choice(remaining))

        if self.force_include_knock or self.force_include_gin:
            for a in legal:
                if self.force_include_knock and self.knock_max_deadwood >= 0:
                    deadwood = int(getattr(obs, "deadwood_p0", -1))
                    if self.player_id == 1:
                        deadwood = int(getattr(obs, "deadwood_p1", -1))
                    if deadwood >= 0 and deadwood > self.knock_max_deadwood:
                        continue
                if self.force_include_knock and int(a.type) == int(pb.KNOCK):
                    idx = self.action_to_index(a)
                    if idx not in cand:
                        cand.append(idx)
                if self.force_include_gin and int(a.type) == int(pb.GIN):
                    idx = self.action_to_index(a)
                    if idx not in cand:
                        cand.append(idx)

        return cand

    def _rollout_action(
        self,
        obs: pb.Observation,
        legal: List[pb.Action],
    ) -> pb.Action:
        if self.rollout_policy == "random":
            return self.rng.choice(legal)
        if self.rollout_policy == "meld_hunter":
            return self.meld_hunter(obs, legal)

        if int(obs.to_act) == self.player_id:
            model = self.ppo_model if self.rollout_policy == "ppo" else self.bc_model
            if model is None:
                return self.meld_hunter(obs, legal)
            obs_vec = self.encode_obs_for_actor(obs)
            obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                logits, _ = model(obs_t)
            logits = logits.squeeze(0)
            mask_np = self.legal_mask_from_actions(legal, gin_only_episode=False)
            mask_t = torch.tensor(mask_np, dtype=torch.bool, device=self.device)
            neg_inf = torch.finfo(logits.dtype).min
            masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=self.device, dtype=logits.dtype))
            act_idx = int(torch.argmax(masked_logits).item())
            return self.index_to_action(act_idx)

        return self.meld_hunter(obs, legal)

    def select_action(self, obs: pb.Observation, legal: List[pb.Action], game: GrpcGameInterface) -> pb.Action:
        start = time.time()
        state = build_public_state(obs, self.player_id)
        candidates = self._candidate_actions(obs, legal)
        if not candidates:
            return self.meld_hunter(obs, legal)

        snapshot_id = game.snapshot()
        best_idx = candidates[0]
        best_mean = -1e9
        second_best = -1e9
        diag: Dict[int, Tuple[float, float]] = {}

        dets = [sample_determinization(state, self.rng) for _ in range(self.determinization_m)]

        for act_idx in candidates:
            returns: List[float] = []
            for det_opp, det_stock in dets:
                root_obs, root_legal = game.restore(snapshot_id)
                game.set_determinization(state.opponent_player, det_opp, det_stock)

                action = self.index_to_action(act_idx)
                obs_step, reward, done, info, legal_step = game.step(action)
                steps = 0
                while not done and steps < self.max_rollout_steps:
                    roll_action = self._rollout_action(obs_step, legal_step)
                    obs_step, reward, done, info, legal_step = game.step(roll_action)
                    steps += 1

                reward_p0 = float(reward)
                if self.reward_mode == "score":
                    reward_val = reward_p0 if self.player_id == 0 else -reward_p0
                else:
                    reward_val = fixed_outcome_reward(info, reward_p0, self.player_id)
                returns.append(reward_val)

            mean = float(np.mean(returns)) if returns else -1e9
            std = float(np.std(returns)) if returns else 0.0
            diag[act_idx] = (mean, std)
            if mean > best_mean:
                second_best = best_mean
                best_mean = mean
                best_idx = act_idx
            elif mean > second_best:
                second_best = mean

        elapsed = time.time() - start
        # Restore live session to root state before returning chosen action.
        game.restore(snapshot_id)
        if self.debug:
            gap = best_mean - second_best if second_best > -1e8 else 0.0
            print(
                f"[pimc] cand={len(candidates)} M={self.determinization_m} "
                f"best_idx={best_idx} q={best_mean:.3f} gap={gap:.3f} "
                f"time_ms={elapsed*1000.0:.1f}"
            )
        return self.index_to_action(best_idx)
