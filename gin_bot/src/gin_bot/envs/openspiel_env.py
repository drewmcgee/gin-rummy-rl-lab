from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from gin_bot.meld_hunter_bot import _min_deadwood, pick_action_meld_hunter
from gin_bot import ginrl_pb2 as pb
from gin_bot.minimal_ppo_gin_bot import (
    CARD_RANKS,
    CARD_SUITS,
    N_ACTIONS,
    N_CARDS,
)
from gin_bot.minimal_ppo_gin_bot import (
    OBS_HAND_DIM,
    OBS_DISCARD_TOP_DIM,
    OBS_DISCARD_PILE_DIM,
    OBS_OPP_DISCARD_DIM,
    OBS_OPP_PICKUP_DIM,
    OBS_SCALAR_DIM,
    OBS_DEADWOOD_DIM,
    OBS_IN_MELD_DIM,
    OBS_IN_PAIR_DIM,
    OBS_IN_RUN2_DIM,
)
from gin_bot.minimal_ppo_gin_bot import _MELD_MASKS

try:
    import pyspiel  # type: ignore
except Exception as exc:  # pragma: no cover - optional dependency
    raise ImportError("pyspiel is required for the OpenSpiel gin_rummy backend") from exc


class OpenSpielGinRummyEnv:
    """Thin wrapper around OpenSpiel gin_rummy with observation -> tensor helper.

    Actions (OpenSpiel):
      0-51=Discard card_id, 52=Draw upcard, 53=Draw stock, 54=Pass, 55=Knock
    """

    def __init__(self, seed: Optional[int] = None):
        self.game = pyspiel.load_game("gin_rummy")
        self.state = self.game.new_initial_state()
        self.rng = random.Random(seed)
        self.discards_p0 = np.zeros(N_CARDS, dtype=np.float32)
        self.discards_p1 = np.zeros(N_CARDS, dtype=np.float32)
        self.pickups_p0 = np.zeros(N_CARDS, dtype=np.float32)
        self.pickups_p1 = np.zeros(N_CARDS, dtype=np.float32)
        self.turn_count = 0
        self.draw_count = 0

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng.seed(seed)
        self.state = self.game.new_initial_state()
        self.discards_p0[:] = 0.0
        self.discards_p1[:] = 0.0
        self.pickups_p0[:] = 0.0
        self.pickups_p1[:] = 0.0
        self.turn_count = 0
        self.draw_count = 0
        self._advance_chance_nodes()

    def _advance_chance_nodes(self) -> None:
        while self.state.is_chance_node():
            outcomes = self.state.chance_outcomes()
            actions = [a for a, _p in outcomes]
            probs = [p for _a, p in outcomes]
            r = self.rng.random()
            acc = 0.0
            choice = actions[-1]
            for a, p in zip(actions, probs):
                acc += p
                if r <= acc:
                    choice = a
                    break
            self.state.apply_action(choice)

    def observation_tensor(self) -> torch.Tensor:
        obs = np.array(self.state.observation_tensor(), dtype=np.float32)
        return torch.from_numpy(obs).unsqueeze(0)

    def legal_actions(self) -> List[int]:
        return list(self.state.legal_actions())

    def step(self, action: int) -> None:
        player = self.state.current_player()
        if action == 52:  # draw upcard
            card = self.state.upcard()
            if card is not None and card >= 0:
                if player == 0:
                    self.pickups_p0[card] = 1.0
                else:
                    self.pickups_p1[card] = 1.0
            self.draw_count += 1
        elif action == 53:  # draw stock
            self.draw_count += 1
        elif 0 <= action <= 51:  # discard card
            if player == 0:
                self.discards_p0[action] = 1.0
            else:
                self.discards_p1[action] = 1.0
            self.turn_count += 1
        self.state.apply_action(action)
        self._advance_chance_nodes()

    def is_terminal(self) -> bool:
        return self.state.is_terminal()

    def rewards(self) -> Sequence[float]:
        return self.state.returns()


def model_action_to_openspiel(action_id: int) -> int:
    """Map model action space to OpenSpiel gin_rummy action ids."""
    if action_id == 0:  # draw stock
        return 53
    if action_id == 1:  # draw discard
        return 52
    if 2 <= action_id <= 53:  # discard card 0..51
        return action_id - 2
    if 54 <= action_id <= 105:  # knock card 0..51
        return 55
    if 106 <= action_id <= 157:
        return 55
    raise ValueError("OpenSpiel gin_rummy has no mapped action for this id.")


def model_action_to_openspiel_with_pass(
        action_id: int,
        legal_actions: Sequence[int],
) -> int:
    """Map model action into OpenSpiel action, using PASS if legal and model chose DRAW_STOCK."""
    if action_id == 0 and 54 in legal_actions:
        return 54
    return model_action_to_openspiel(action_id)


def openspiel_action_to_model(action_id: int) -> Optional[int]:
    """Map OpenSpiel action to model action id (returns None for PASS)."""
    if 0 <= action_id <= 51:
        return 2 + action_id
    if action_id == 52:
        return 1  # draw upcard
    if action_id == 53:
        return 0  # draw stock
    if action_id == 54:
        return 0  # pass -> map to draw stock
    if action_id == 55:
        return 54  # knock (card id 0 placeholder)
    raise ValueError(f"Unknown OpenSpiel action id: {action_id}")


def build_model_obs_from_state(
    state,
    player_id: int,
    opp_discards: np.ndarray,
    opp_pickups: np.ndarray,
    turn_count: int,
    draw_count: int,
) -> np.ndarray:
    hands = state.hands()
    hand_ids = hands[player_id]
    hand = np.zeros(N_CARDS, dtype=np.float32)
    hand_mask = 0
    for cid in hand_ids:
        hand[int(cid)] = 1.0
        hand_mask |= 1 << int(cid)

    discard_top = np.zeros(N_CARDS, dtype=np.float32)
    upcard = state.upcard()
    if upcard is not None and upcard >= 0:
        discard_top[int(upcard)] = 1.0

    discard_pile = np.zeros(N_CARDS, dtype=np.float32)
    for cid in state.discard_pile():
        if upcard is not None and cid == upcard:
            continue
        discard_pile[int(cid)] = 1.0

    scalars = np.array(
        [
            0.0,  # phase placeholder
            float(state.stock_size()) / 31.0,
            float(len(state.discard_pile())) / 31.0,
            float(turn_count) / 31.0,
            float(draw_count) / 31.0,
        ],
        dtype=np.float32,
    )

    deadwood = np.array([float(_min_deadwood(list(hand_ids))) / 100.0], dtype=np.float32)

    in_meld = np.zeros(N_CARDS, dtype=np.float32)
    if hand_mask != 0:
        for meld in _MELD_MASKS:
            if (meld & hand_mask) == meld:
                m = meld
                while m:
                    lsb = m & -m
                    idx = lsb.bit_length() - 1
                    in_meld[idx] = 1.0
                    m ^= lsb

    in_pair = np.zeros(N_CARDS, dtype=np.float32)
    rank_counts = [0] * 13
    for cid in hand_ids:
        rank_counts[CARD_RANKS[int(cid)]] += 1
    for cid in hand_ids:
        if rank_counts[CARD_RANKS[int(cid)]] >= 2:
            in_pair[int(cid)] = 1.0

    in_run2 = np.zeros(N_CARDS, dtype=np.float32)
    suit_rank = [[False] * 13 for _ in range(4)]
    for cid in hand_ids:
        suit_rank[CARD_SUITS[int(cid)]][CARD_RANKS[int(cid)]] = True
    for cid in hand_ids:
        r = CARD_RANKS[int(cid)]
        s = CARD_SUITS[int(cid)]
        has_neighbor = (r > 0 and suit_rank[s][r - 1]) or (r < 12 and suit_rank[s][r + 1])
        if has_neighbor:
            in_run2[int(cid)] = 1.0

    return np.concatenate(
        [
            hand,
            discard_top,
            discard_pile,
            opp_discards,
            opp_pickups,
            scalars,
            deadwood,
            in_meld,
            in_pair,
            in_run2,
        ],
        axis=0,
    )


def build_model_obs(env: OpenSpielGinRummyEnv, player_id: int) -> np.ndarray:
    if player_id == 0:
        opp_discards = env.discards_p1
        opp_pickups = env.pickups_p1
    else:
        opp_discards = env.discards_p0
        opp_pickups = env.pickups_p0
    return build_model_obs_from_state(
        env.state,
        player_id,
        opp_discards,
        opp_pickups,
        env.turn_count,
        env.draw_count,
    )


def legal_mask_from_openspiel(legal_actions: Sequence[int]) -> np.ndarray:
    mask = np.zeros(N_ACTIONS, dtype=np.bool_)
    for a in legal_actions:
        if 0 <= a <= 51:
            mask[2 + a] = True
        elif a == 52:
            mask[1] = True
        elif a == 53:
            mask[0] = True
        elif a == 54:
            mask[0] = True  # pass mapped to draw-stock
        elif a == 55:
            mask[54:106] = True  # any knock card maps to knock action
            mask[106:158] = True  # allow gin actions to map to knock
    return mask


def _discard_mask_from_state(state) -> List[int]:
    mask = [0] * N_CARDS
    for cid in state.discard_pile():
        if 0 <= int(cid) < N_CARDS:
            mask[int(cid)] = 1
    upcard = state.upcard()
    if upcard is not None and upcard >= 0:
        mask[int(upcard)] = 1
    return mask


def build_pb_obs_from_state(
    state,
    player_id: int,
    opp_discards: np.ndarray,
    opp_pickups: np.ndarray,
    turn_count: int,
    draw_count: int,
) -> pb.Observation:
    hands = state.hands()
    hand_p0 = [int(c) for c in hands[0]]
    hand_p1 = [int(c) for c in hands[1]]
    discard_top = state.upcard()
    obs = pb.Observation(
        to_act=int(state.current_player()),
        phase=0,
        stock_count=int(state.stock_size()),
        discard_top=int(discard_top) if discard_top is not None else -1,
        discard_count=int(len(state.discard_pile())),
        discard_pile=_discard_mask_from_state(state),
        opp_discards=[int(v) for v in list(opp_discards)],
        opp_discard_pickups=[int(v) for v in list(opp_pickups)],
        turn_count=int(turn_count),
        draw_count=int(draw_count),
        hand_p0=hand_p0,
        hand_p1=hand_p1,
        done=state.is_terminal(),
        deadwood_p0=int(_min_deadwood(hand_p0)) if hand_p0 else -1,
        deadwood_p1=int(_min_deadwood(hand_p1)) if hand_p1 else -1,
    )
    return obs


def openspiel_legal_to_pb_actions(legal_actions: Sequence[int], hand_ids: Sequence[int]) -> List[pb.Action]:
    actions: List[pb.Action] = []
    for a in legal_actions:
        if 0 <= a <= 51:
            actions.append(pb.Action(type=pb.DISCARD, card_id=int(a)))
        elif a == 52:
            actions.append(pb.Action(type=pb.DRAW_DISCARD, card_id=0))
        elif a == 53:
            actions.append(pb.Action(type=pb.DRAW_STOCK, card_id=0))
        elif a == 54:
            actions.append(pb.Action(type=pb.DRAW_STOCK, card_id=0))
        elif a == 55:
            for cid in hand_ids:
                actions.append(pb.Action(type=pb.KNOCK, card_id=int(cid)))
    return actions


def meld_hunter_action_from_openspiel(
    state,
    player_id: int,
    legal_actions: Sequence[int],
    opp_discards: np.ndarray,
    opp_pickups: np.ndarray,
    turn_count: int,
    draw_count: int,
) -> int:
    obs = build_pb_obs_from_state(
        state,
        player_id,
        opp_discards,
        opp_pickups,
        turn_count,
        draw_count,
    )
    hand_ids = state.hands()[player_id]
    legal_pb = openspiel_legal_to_pb_actions(legal_actions, hand_ids)
    if not legal_pb:
        return random.choice(list(legal_actions))
    chosen = pick_action_meld_hunter(obs, legal_pb)

    if int(chosen.type) == int(pb.DRAW_STOCK):
        if 54 in legal_actions and 53 not in legal_actions:
            return 54
        if 53 in legal_actions:
            return 53
        if 54 in legal_actions:
            return 54
    if int(chosen.type) == int(pb.DRAW_DISCARD):
        return 52
    if int(chosen.type) == int(pb.DISCARD):
        return int(chosen.card_id)
    if int(chosen.type) in (int(pb.KNOCK), int(pb.GIN)):
        return 55
    return random.choice(list(legal_actions))
