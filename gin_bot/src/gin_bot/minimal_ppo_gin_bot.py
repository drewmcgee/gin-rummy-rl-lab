"""
minimal_ppo_gin_bot.py

A minimal, clean PPO training script for your Gin-Rummy gRPC API using:
  - FIXED action space
  - Action masking (only legal actions get probability mass)
  - Terminal reward (either server score or fixed win/loss with gin bonus)

This file is designed to be easy to read first, fast second.

Dependencies:
  pip install torch numpy

Project deps:
  - your generated protobuf modules, typically something like:
      import gin_pb2 as pb
      import gin_pb2_grpc as pb_grpc
    (names depend on how you generated them)

IMPORTANT (reward semantics):
  Your StepResponse.reward docstring says reward is for "player_to_act BEFORE step".
  Your server currently returns terminal hand score only.
  This script supports BOTH conventions via RewardConfig below:
    - reward_from_p0_perspective: reward is always from P0 view
    - reward_from_actor_perspective: reward is for the actor who just acted

You must set that correctly once you verify a single terminal step.

Training usage (example):
  python -m gin_bot.minimal_ppo_gin_bot --grpc_target localhost:9090 --episodes 10000 \
    --experiment_name my_run \
    --out_dir gin_bot/checkpoints/experiments \
    --init_checkpoint gin_bot/checkpoints/some_prior/ppo_latest.pt

Eval (example):
  python -m gin_bot.minimal_ppo_gin_bot --grpc_target localhost:9090 --eval --eval_games 500 --eval_opponent heur
"""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from gin_bot.heuristic_bot import pick_action_heuristic

# -----------------------------
# Import your protobuf modules
# -----------------------------
try:
    import ginrl_pb2 as pb  # type: ignore
    import ginrl_pb2_grpc as pb_grpc  # type: ignore
except Exception as e:
    raise ImportError(
        f"""Failed to import protobuf modules. Edit the imports at the top of this file.
You likely want something like:
  import gin_pb2 as pb
  import gin_pb2_grpc as pb_grpc
Original error: {e}"""
    ) from e


# -----------------------------
# Fixed action space definition
# -----------------------------
# Mapping:
#   0: DRAW_STOCK
#   1: DRAW_DISCARD
#   2..53:   DISCARD(card_id=0..51)
#   54..105: KNOCK(card_id=0..51)
#   106..157: GIN(card_id=0..51)
#
# Total actions = 158
N_CARDS = 52
ACTION_DRAW_STOCK = 0
ACTION_DRAW_DISCARD = 1
ACTION_DISCARD_BASE = 2
ACTION_KNOCK_BASE = ACTION_DISCARD_BASE + N_CARDS  # 54
ACTION_GIN_BASE = ACTION_KNOCK_BASE + N_CARDS      # 106
N_ACTIONS = ACTION_GIN_BASE + N_CARDS              # 158


def action_to_index(a: pb.Action) -> int:
    """Convert pb.Action -> fixed action index."""
    t = int(a.type)
    cid = int(a.card_id)
    if t == int(pb.DRAW_STOCK):
        return ACTION_DRAW_STOCK
    if t == int(pb.DRAW_DISCARD):
        return ACTION_DRAW_DISCARD
    if t == int(pb.DISCARD):
        if not (0 <= cid < N_CARDS):
            raise ValueError(f"DISCARD with invalid card_id={cid}")
        return ACTION_DISCARD_BASE + cid
    if t == int(pb.KNOCK):
        if not (0 <= cid < N_CARDS):
            raise ValueError(f"KNOCK with invalid card_id={cid}")
        return ACTION_KNOCK_BASE + cid
    if t == int(pb.GIN):
        if not (0 <= cid < N_CARDS):
            raise ValueError(f"GIN with invalid card_id={cid}")
        return ACTION_GIN_BASE + cid
    raise ValueError(f"Unknown action type: {t}")


def index_to_action(idx: int) -> pb.Action:
    """Convert fixed action index -> pb.Action."""
    if idx == ACTION_DRAW_STOCK:
        return pb.Action(type=pb.DRAW_STOCK, card_id=-1)
    if idx == ACTION_DRAW_DISCARD:
        return pb.Action(type=pb.DRAW_DISCARD, card_id=-1)
    if ACTION_DISCARD_BASE <= idx < ACTION_DISCARD_BASE + N_CARDS:
        cid = idx - ACTION_DISCARD_BASE
        return pb.Action(type=pb.DISCARD, card_id=cid)
    if ACTION_KNOCK_BASE <= idx < ACTION_KNOCK_BASE + N_CARDS:
        cid = idx - ACTION_KNOCK_BASE
        return pb.Action(type=pb.KNOCK, card_id=cid)
    if ACTION_GIN_BASE <= idx < ACTION_GIN_BASE + N_CARDS:
        cid = idx - ACTION_GIN_BASE
        return pb.Action(type=pb.GIN, card_id=cid)
    raise ValueError(f"Invalid action index: {idx}")


def legal_mask_from_actions(
        legal: List[pb.Action],
        *,
        gin_only_episode: bool = False,
) -> np.ndarray:
    """Boolean mask over N_ACTIONS where True indicates legal.

    Behavior:
      1) If GIN is legal, only allow GIN (always).
      2) If gin_only_episode=True, disallow KNOCK for P0 (but keep everything else).
    """
    mask = np.zeros(N_ACTIONS, dtype=np.bool_)
    gin_idx: Optional[int] = None

    for a in legal:
        if gin_only_episode and int(a.type) == int(pb.KNOCK):
            continue

        idx = action_to_index(a)
        mask[idx] = True

        if int(a.type) == int(pb.GIN):
            gin_idx = idx
            break

    if gin_idx is not None:
        mask[:] = False
        mask[gin_idx] = True

    return mask


# -----------------------------
# Observation encoding
# -----------------------------
OBS_HAND_DIM = 52
OBS_DISCARD_TOP_DIM = 52
OBS_DISCARD_PILE_DIM = 52
OBS_OPP_DISCARD_DIM = 52
OBS_OPP_PICKUP_DIM = 52
OBS_SCALAR_DIM = 5
OBS_DEADWOOD_DIM = 1
OBS_DIM = (
    OBS_HAND_DIM
    + OBS_DISCARD_TOP_DIM
    + OBS_DISCARD_PILE_DIM
    + OBS_OPP_DISCARD_DIM
    + OBS_OPP_PICKUP_DIM
    + OBS_SCALAR_DIM
    + OBS_DEADWOOD_DIM
)


def _mask_from_obs_field(values) -> np.ndarray:
    mask = np.zeros(N_CARDS, dtype=np.float32)
    if len(values) == N_CARDS:
        for idx, v in enumerate(values):
            if int(v) != 0:
                mask[idx] = 1.0
    else:
        for cid in list(values):
            if 0 <= int(cid) < N_CARDS:
                mask[int(cid)] = 1.0
    return mask


def encode_obs_for_actor(obs: pb.Observation) -> np.ndarray:
    """Encode an observation for the player to act."""
    hand_ids = list(obs.hand_p0) if int(obs.to_act) == 0 else list(obs.hand_p1)
    hand = np.zeros(N_CARDS, dtype=np.float32)
    for cid in hand_ids:
        if 0 <= int(cid) < N_CARDS:
            hand[int(cid)] = 1.0

    discard_top = np.zeros(N_CARDS, dtype=np.float32)
    if int(obs.discard_top) != -1 and 0 <= int(obs.discard_top) < N_CARDS:
        discard_top[int(obs.discard_top)] = 1.0

    discard_pile = _mask_from_obs_field(list(obs.discard_pile))
    opp_discards = _mask_from_obs_field(list(obs.opp_discards))
    opp_pickups = _mask_from_obs_field(list(obs.opp_discard_pickups))

    scalars = np.array(
        [
            float(obs.phase) / 2.0,
            float(obs.stock_count) / 31.0,
            float(obs.discard_count) / 31.0,
            float(obs.turn_count) / 31.0,
            float(obs.draw_count) / 31.0,
            ],
        dtype=np.float32,
    )

    deadwood_val = float(obs.deadwood_p0) if int(obs.to_act) == 0 else float(obs.deadwood_p1)
    deadwood = np.array([deadwood_val / 100.0], dtype=np.float32)
    return np.concatenate(
        [hand, discard_top, discard_pile, opp_discards, opp_pickups, scalars, deadwood],
        axis=0,
    )


# -----------------------------
# Hand evaluation (client-side)
# -----------------------------
# We compute structural features (melds, near-melds, flexibility) for potential-based shaping.

CARD_RANKS = [i % 13 for i in range(N_CARDS)]
CARD_SUITS = [i // 13 for i in range(N_CARDS)]


def _rank_value(rank: int) -> int:
    # A=1, 2..10, J/Q/K=10
    if rank == 0:
        return 1
    if 1 <= rank <= 9:
        return rank + 1
    return 10


def _hand_mask_from_obs(obs: pb.Observation) -> int:
    m = 0
    for cid in list(obs.hand_p0):
        c = int(cid)
        if 0 <= c < N_CARDS:
            m |= (1 << c)
    return m


def _precompute_meld_masks() -> List[int]:
    melds: List[int] = []

    # Sets (3 or 4 of same rank)
    for r in range(13):
        cards = [c for c in range(N_CARDS) if CARD_RANKS[c] == r]
        if len(cards) != 4:
            continue
        base = 0
        for c in cards:
            base |= (1 << c)
        # all 3-of-a-kind subsets
        for i in range(4):
            m3 = base & ~(1 << cards[i])
            melds.append(m3)
        # 4-of-a-kind
        melds.append(base)

    # Runs (same suit, length >= 3)
    for suit in range(4):
        suit_cards = [c for c in range(N_CARDS) if CARD_SUITS[c] == suit]
        by_rank = {CARD_RANKS[c]: c for c in suit_cards}
        for start in range(13):
            for end in range(start + 2, 13):
                ok = True
                m = 0
                for r in range(start, end + 1):
                    if r not in by_rank:
                        ok = False
                        break
                    m |= (1 << by_rank[r])
                if ok:
                    melds.append(m)

    return list(sorted(set(melds)))


_MELD_MASKS: List[int] = _precompute_meld_masks()
_MELD_CACHE: Dict[int, Tuple[int, int]] = {}
_STRUCT_CACHE: Dict[int, StructureStats] = {}
_CACHE_MAX = 200_000


def evaluate_meld_structure(hand_mask: int) -> Tuple[int, int]:
    """Return (melded_count, num_melds) maximizing melded_count then num_melds."""
    cached = _MELD_CACHE.get(hand_mask)
    if cached is not None:
        return cached
    memo: Dict[int, Tuple[int, int]] = {}

    def dp(mask: int) -> Tuple[int, int]:
        if mask == 0:
            return 0, 0
        if mask in memo:
            return memo[mask]

        best_melded = 0
        best_num_melds = 0

        for meld in _MELD_MASKS:
            if (meld & mask) == meld:
                rem = mask ^ meld
                melded_rem, num_melds_rem = dp(rem)
                melded = melded_rem + int(meld.bit_count())
                num_melds = num_melds_rem + 1

                if melded > best_melded or (melded == best_melded and num_melds > best_num_melds):
                    best_melded = melded
                    best_num_melds = num_melds

        memo[mask] = (best_melded, best_num_melds)
        return memo[mask]

    out = dp(hand_mask)
    if len(_MELD_CACHE) >= _CACHE_MAX:
        _MELD_CACHE.clear()
    _MELD_CACHE[hand_mask] = out
    return out


@dataclass(frozen=True)
class StructureStats:
    melded_count: int
    num_melds: int
    pair_count: int
    run2_count: int
    flex_cards: int
    singleton_penalty: float
    phi: float


def evaluate_structure(hand_mask: int) -> StructureStats:
    cached = _STRUCT_CACHE.get(hand_mask)
    if cached is not None:
        return cached
    cards: List[int] = []
    m = hand_mask
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        cards.append(idx)
        m ^= lsb

    if not cards:
        return StructureStats(0, 0, 0, 0, 0, 0.0, 0.0)

    rank_counts = [0] * 13
    suit_rank = [[False] * 13 for _ in range(4)]
    for cid in cards:
        r = CARD_RANKS[cid]
        s = CARD_SUITS[cid]
        rank_counts[r] += 1
        suit_rank[s][r] = True

    pair_count = sum(1 for c in rank_counts if c == 2)

    run2_count = 0
    for s in range(4):
        for r in range(12):
            if suit_rank[s][r] and suit_rank[s][r + 1]:
                run2_count += 1

    melded_count, num_melds = evaluate_meld_structure(hand_mask)

    flex_cards = 0
    singleton_penalty = 0.0
    for cid in cards:
        r = CARD_RANKS[cid]
        s = CARD_SUITS[cid]
        run2_neighbors = 0
        if r > 0 and suit_rank[s][r - 1]:
            run2_neighbors += 1
        if r < 12 and suit_rank[s][r + 1]:
            run2_neighbors += 1

        has_pair = rank_counts[r] >= 2
        in_meld = False
        if rank_counts[r] >= 3:
            in_meld = True
        if not in_meld:
            left2 = r >= 2 and suit_rank[s][r - 1] and suit_rank[s][r - 2]
            middle = r >= 1 and r < 12 and suit_rank[s][r - 1] and suit_rank[s][r + 1]
            right2 = r < 11 and suit_rank[s][r + 1] and suit_rank[s][r + 2]
            in_meld = left2 or middle or right2

        potential_count = (1 if has_pair else 0) + run2_neighbors
        if potential_count >= 2:
            flex_cards += 1

        if not in_meld and not has_pair and run2_neighbors == 0:
            singleton_penalty += float(_rank_value(r)) / 10.0

    phi = (
        1.0 * melded_count
        + 0.5 * num_melds
        + 0.3 * pair_count
        + 0.3 * run2_count
        + 0.4 * flex_cards
        - 0.4 * singleton_penalty
    )
    out = StructureStats(
        melded_count=melded_count,
        num_melds=num_melds,
        pair_count=pair_count,
        run2_count=run2_count,
        flex_cards=flex_cards,
        singleton_penalty=singleton_penalty,
        phi=phi,
    )
    if len(_STRUCT_CACHE) >= _CACHE_MAX:
        _STRUCT_CACHE.clear()
    _STRUCT_CACHE[hand_mask] = out
    return out


# -----------------------------
# Reward handling configuration
# -----------------------------
@dataclass(frozen=True)
class RewardConfig:
    # Perspective semantics (existing)
    reward_from_p0_perspective: bool = True
    reward_from_actor_perspective: bool = False

    # Terminal reward shaping
    # - "score": use server's terminal score reward
    # - "fixed": low-variance fixed terminal rewards (recommended)
    terminal_mode: str = "fixed"  # "fixed" | "score"

    # Fixed terminal reward magnitudes (terminal should dominate dense shaping)
    fixed_win_knock: float = 5.0
    fixed_win_gin: float = 30.0
    fixed_loss_knock: float = -5.0
    fixed_loss_gin: float = -30.0

    # Safety: clip terminal reward
    terminal_clip_abs: float = 30.0

    # Potential-based shaping
    shaping_clip_abs: float = 1.0
    draw_stock_dominated_penalty: float = -0.5
    shape_scale: float = 1.0
    terminal_scale: float = 1.0
    draw_penalty_scale: float = 1.0


def p0_reward_from_step(
        reward_cfg: RewardConfig,
        reward_from_server: float,
        actor_to_act_before_step: int,
) -> float:
    """Convert server reward into P0-perspective reward under the selected semantics."""
    if reward_cfg.reward_from_p0_perspective and not reward_cfg.reward_from_actor_perspective:
        return float(reward_from_server)

    if reward_cfg.reward_from_actor_perspective and not reward_cfg.reward_from_p0_perspective:
        return float(reward_from_server) if actor_to_act_before_step == 0 else -float(reward_from_server)

    raise ValueError("RewardConfig invalid: choose exactly one perspective.")


def _infer_terminal_type_from_info(info: str) -> str:
    """Best-effort terminal type inference from server info string.

    Returns: "gin" | "knock" | "unknown"
    """
    s = (info or "").lower()
    if "gin" in s:
        return "gin"
    if "knock" in s:
        return "knock"
    return "unknown"


def terminal_reward_from_outcome(
        reward_cfg: RewardConfig,
        reward_from_server: float,
        actor_to_act_before_step: int,
        info: str,
) -> float:
    """Terminal reward used to finish a hand."""
    base = p0_reward_from_step(reward_cfg, reward_from_server, actor_to_act_before_step)

    if reward_cfg.terminal_mode == "score":
        return float(np.clip(base, -reward_cfg.terminal_clip_abs, reward_cfg.terminal_clip_abs))

    if reward_cfg.terminal_mode == "fixed":
        if base > 0:
            outcome = "win"
        elif base < 0:
            outcome = "loss"
        else:
            return 0.0

        t = _infer_terminal_type_from_info(info)
        if outcome == "win":
            r = reward_cfg.fixed_win_gin if t == "gin" else reward_cfg.fixed_win_knock
        else:
            r = reward_cfg.fixed_loss_gin if t == "gin" else reward_cfg.fixed_loss_knock

        return float(np.clip(r, -reward_cfg.terminal_clip_abs, reward_cfg.terminal_clip_abs))

    raise ValueError("terminal_mode must be 'fixed' or 'score'")


# -----------------------------
# PPO model
# -----------------------------
class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.shared(obs)
        logits = self.actor(z)
        values = self.critic(z).squeeze(-1)
        return logits, values


def masked_categorical(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.distributions.Categorical:
    neg_inf = torch.finfo(logits.dtype).min
    masked_logits = torch.where(
        legal_mask,
        logits,
        torch.tensor(neg_inf, device=logits.device, dtype=logits.dtype),
    )
    return torch.distributions.Categorical(logits=masked_logits)


# -----------------------------
# PPO buffer + advantage calc
# -----------------------------
@dataclass
class Transition:
    obs: np.ndarray
    act: int
    logp: float
    value: float
    reward: float
    done: bool
    legal_mask: np.ndarray


def compute_gae(
        transitions: List[Transition],
        gamma: float,
        lam: float,
        *,
        last_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(transitions)
    adv = np.zeros(n, dtype=np.float32)

    lastgaelam = 0.0
    next_value = float(last_value)

    for t in reversed(range(n)):
        done = transitions[t].done
        reward = transitions[t].reward
        value = transitions[t].value

        next_nonterminal = 0.0 if done else 1.0
        delta = reward + gamma * next_value * next_nonterminal - value
        lastgaelam = delta + gamma * lam * next_nonterminal * lastgaelam

        adv[t] = lastgaelam
        next_value = value

    rets = adv + np.array([tr.value for tr in transitions], dtype=np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv, rets


# -----------------------------
# Opponent policy (baseline)
# -----------------------------
def _filter_legal_actions_for_opponent(
        legal: List[pb.Action],
        *,
        gin_only_episode: bool,
) -> List[pb.Action]:
    """Apply curriculum constraints to opponent legal action list."""
    if not legal:
        return []

    for a in legal:
        if int(a.type) == int(pb.GIN):
            return [a]

    if gin_only_episode:
        legal = [a for a in legal if int(a.type) != int(pb.KNOCK)]

    return list(legal)


def opponent_policy_dumb(obs: pb.Observation, legal: List[pb.Action]) -> pb.Action:
    for a in legal:
        if int(a.type) == int(pb.GIN):
            return a
    for a in legal:
        if int(a.type) == int(pb.KNOCK):
            return a
    return random.choice(list(legal))


# -----------------------------
# gRPC environment wrapper
# -----------------------------
class GinClient:
    def __init__(self, grpc_target: str):
        import grpc
        self.channel = grpc.insecure_channel(grpc_target)
        self.stub = pb_grpc.GinEnvStub(self.channel)

    def reset(
            self,
            seed: int,
            include_private: bool = False,
            ruleset: str = "standard",
    ) -> Tuple[str, pb.Observation, List[pb.Action]]:
        req = pb.ResetRequest(seed=seed, ruleset=ruleset, include_private=include_private)
        resp: pb.ResetResponse = self.stub.Reset(req)
        return resp.session_id, resp.obs, list(resp.legal_actions)

    def step(
            self,
            session_id: str,
            action: pb.Action,
            include_private: bool = False,
    ) -> Tuple[pb.Observation, float, bool, str, List[pb.Action]]:
        req = pb.StepRequest(session_id=session_id, action=action, include_private=include_private)
        resp: pb.StepResponse = self.stub.Step(req)
        return resp.obs, float(resp.reward), bool(resp.done), str(resp.info), list(resp.legal_actions)


# -----------------------------
# PPO training loop
# -----------------------------
@dataclass(frozen=True)
class PPOConfig:
    rollout_steps: int = 4096
    ppo_epochs: int = 4
    minibatch_size: int = 256

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    lr: float = 3e-4

    device: str = "cpu"
    seed: int = 0


def ppo_update(
        model: ActorCritic,
        optimizer: optim.Optimizer,
        transitions: List[Transition],
        adv: np.ndarray,
        rets: np.ndarray,
        cfg: PPOConfig,
) -> Dict[str, float]:
    device = cfg.device

    obs_t = torch.tensor(np.stack([tr.obs for tr in transitions]), dtype=torch.float32, device=device)
    act_t = torch.tensor([tr.act for tr in transitions], dtype=torch.int64, device=device)
    old_logp_t = torch.tensor([tr.logp for tr in transitions], dtype=torch.float32, device=device)
    adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
    ret_t = torch.tensor(rets, dtype=torch.float32, device=device)
    mask_t = torch.tensor(np.stack([tr.legal_mask for tr in transitions]), dtype=torch.bool, device=device)

    n = len(transitions)
    idxs = np.arange(n)

    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_entropy = 0.0
    total_kl = 0.0
    steps = 0

    for _ in range(cfg.ppo_epochs):
        np.random.shuffle(idxs)
        for start in range(0, n, cfg.minibatch_size):
            mb = idxs[start:start + cfg.minibatch_size]

            logits, values = model(obs_t[mb])
            neg_inf = torch.finfo(logits.dtype).min
            masked_logits = torch.where(
                mask_t[mb],
                logits,
                torch.tensor(neg_inf, device=device, dtype=logits.dtype),
            )

            dist = torch.distributions.Categorical(logits=masked_logits)
            logp = dist.log_prob(act_t[mb])
            entropy = dist.entropy().mean()

            ratio = torch.exp(logp - old_logp_t[mb])
            unclipped = ratio * adv_t[mb]
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[mb]
            policy_loss = -torch.min(unclipped, clipped).mean()

            value_loss = 0.5 * (ret_t[mb] - values).pow(2).mean()
            approx_kl = (old_logp_t[mb] - logp).mean()

            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_policy_loss += float(policy_loss.item())
            total_value_loss += float(value_loss.item())
            total_entropy += float(entropy.item())
            total_kl += float(approx_kl.item())
            steps += 1

    return {
        "policy_loss": total_policy_loss / max(steps, 1),
        "value_loss": total_value_loss / max(steps, 1),
        "entropy": total_entropy / max(steps, 1),
        "approx_kl": total_kl / max(steps, 1),
    }


def _avg_last(xs) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _mean(xs) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _trend_delta(xs: deque, window: int) -> float:
    if len(xs) < window * 2:
        return 0.0
    recent = list(xs)[-window:]
    prev = list(xs)[-2 * window:-window]
    return float(np.mean(recent) - np.mean(prev))


def _mean_last(xs: deque, window: int) -> float:
    if not xs:
        return 0.0
    if len(xs) <= window:
        return float(np.mean(xs))
    return float(np.mean(list(xs)[-window:]))


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den != 0 else 0.0


def _is_action_type(a: pb.Action, action_type: int) -> bool:
    return int(a.type) == int(action_type)


def _ema_update(prev: Optional[float], value: float, alpha: float) -> float:
    return value if prev is None else (alpha * value + (1.0 - alpha) * prev)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _save_checkpoint(path: str, model: ActorCritic, optimizer, episode: int) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "episode": int(episode),
        },
        path,
    )


def _load_best_metric(path: str) -> Tuple[Optional[float], Optional[int], Optional[int]]:
    if not os.path.exists(path):
        return None, None, None
    try:
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        val = data.get("best_metric")
        best_ep = data.get("best_episode")
        upd = data.get("update_counter")
        best_metric = float(val) if val is not None else None
        update_counter = int(upd) if upd is not None else None
        best_episode = int(best_ep) if best_ep is not None else None
        return best_metric, best_episode, update_counter
    except Exception:
        return None, None, None


def _save_best_metric(path: str, metric: float, episode: int, update_counter: int) -> None:
    import json
    payload = {
        "best_metric": float(metric),
        "best_episode": int(episode),
        "update_counter": int(update_counter),
    }
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _save_training_metrics(path: str, best_metric: float, best_episode: int, update_counter: int) -> None:
    import json
    payload = {
        "best_metric": float(best_metric),
        "best_episode": int(best_episode),
        "update_counter": int(update_counter),
    }
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def load_latest_model_allow_obs_expansion(path: str, model: ActorCritic, optimizer, device: str) -> int:
    if not path or not os.path.exists(path):
        print(f"[init] No checkpoint found at '{path}'. Starting training from scratch.")
        return 0

    ckpt = torch.load(path, map_location=device)
    sd = ckpt.get("model_state_dict", {})

    # Expand first layer if needed: shared[0] is first Linear in nn.Sequential
    w_key = "shared.0.weight"
    expanded_obs = False
    if w_key in sd:
        old_w = sd[w_key]
        new_w = model.state_dict()[w_key]
        if old_w.shape[1] != new_w.shape[1]:
            if old_w.shape[0] != new_w.shape[0] or old_w.shape[1] > new_w.shape[1]:
                raise ValueError(f"Incompatible first layer: ckpt {old_w.shape} vs model {new_w.shape}")

            expanded = new_w.clone()
            expanded[:, : old_w.shape[1]] = old_w
            expanded[:, old_w.shape[1]:] = 0.0
            sd[w_key] = expanded
            expanded_obs = True

    model.load_state_dict(sd, strict=False)

    opt_sd = ckpt.get("optimizer_state_dict")
    if opt_sd is not None:
        if expanded_obs:
            optimizer.state.clear()
        else:
            try:
                optimizer.load_state_dict(opt_sd)
            except Exception:
                optimizer.state.clear()

    ep = int(ckpt.get("episode", 0))
    print(f"Resumed from checkpoint {path} at episode {ep} (obs-dim expansion supported)")
    return ep


def run_training(
        grpc_target: str,
        episodes_to_run: int,
        ppo_cfg: PPOConfig,
        reward_cfg: RewardConfig,
        opponent_fn,
        *,
        init_checkpoint: Optional[str],
        out_dir: str,
        experiment_name: str,
        save_episode_checkpoints: bool = False,
        include_private: bool = False,
        enable_tensorboard: bool = True,
        phi_use_private: bool = True,
        self_play_mix: float = 0.0,
) -> None:
    """Train for `episodes_to_run` more episodes.

    - `init_checkpoint` (optional): file to load at start.
    - outputs saved under: `{out_dir}/{experiment_name}/`.
    """
    exp_dir = os.path.join(out_dir, experiment_name)
    ep_dir = os.path.join(exp_dir, "episodes")
    _ensure_dir(exp_dir)
    if save_episode_checkpoints:
        _ensure_dir(ep_dir)

    ckpt_latest = os.path.join(exp_dir, f"{experiment_name}_latest.pt")
    ckpt_best = os.path.join(exp_dir, f"{experiment_name}_best.pt")
    best_metric_path = os.path.join(exp_dir, f"{experiment_name}_best_state.json")
    tb_writer = None
    if enable_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_writer = SummaryWriter(log_dir=os.path.join(exp_dir, "tb"))
        except Exception:
            tb_writer = None
            print("[warn] TensorBoard not available; continuing without TB logs.")

    torch.manual_seed(ppo_cfg.seed)
    np.random.seed(ppo_cfg.seed)
    random.seed(ppo_cfg.seed)

    client = GinClient(grpc_target)
    obs_include_private = include_private or phi_use_private

    model = ActorCritic(obs_dim=OBS_DIM, n_actions=N_ACTIONS).to(ppo_cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=ppo_cfg.lr)

    # Load starting point (priority: explicit init_checkpoint, else resume from latest)
    if init_checkpoint:
        episode_counter = load_latest_model_allow_obs_expansion(init_checkpoint, model, optimizer, ppo_cfg.device)
    else:
        episode_counter = load_latest_model_allow_obs_expansion(ckpt_latest, model, optimizer, ppo_cfg.device)

    best_self_play_model: Optional[ActorCritic] = None
    self_play_source = ckpt_best if os.path.exists(ckpt_best) else (init_checkpoint or "")

    def load_self_play_model(path: str) -> Optional[ActorCritic]:
        if not path or not os.path.exists(path):
            return None
        try:
            sp_model = ActorCritic(obs_dim=OBS_DIM, n_actions=N_ACTIONS).to(ppo_cfg.device)
            ckpt = torch.load(path, map_location=ppo_cfg.device)
            sp_model.load_state_dict(ckpt.get("model_state_dict", {}), strict=False)
            return sp_model
        except Exception:
            return None

    best_self_play_model = load_self_play_model(self_play_source)
    self_play_refresh_every = 5000

    target_episode = episode_counter + int(episodes_to_run)
    run_start_episode = episode_counter
    run_start_time = time.time()

    rollout: List[Transition] = []

    # rolling stats (last 50)
    ret_all = deque(maxlen=50)
    ret_dumb = deque(maxlen=50)
    ret_heur = deque(maxlen=50)
    ret_meld = deque(maxlen=50)
    ret_dw = deque(maxlen=50)
    ret_terminal = deque(maxlen=50)
    ep_lens = deque(maxlen=50)
    win_rates = deque(maxlen=200)
    p0_win_rates = deque(maxlen=200)
    p0_gin_win_rates = deque(maxlen=200)
    p0_knock_win_rates = deque(maxlen=200)
    stock_rates = deque(maxlen=200)
    entropies = deque(maxlen=50)
    phi_avg = deque(maxlen=50)
    phi_melded = deque(maxlen=50)
    phi_num_melds = deque(maxlen=50)
    phi_pairs = deque(maxlen=50)
    phi_run2 = deque(maxlen=50)
    phi_flex = deque(maxlen=50)
    phi_singleton = deque(maxlen=50)
    phi_avg_long = deque(maxlen=500)
    score_returns = deque(maxlen=500)
    phi_ema = None
    phi_melded_ema = None
    phi_num_melds_ema = None
    phi_pairs_ema = None
    phi_run2_ema = None
    phi_flex_ema = None
    phi_singleton_ema = None
    phi_ema_alpha = 0.1

    # ---- curriculum knobs ----
    P_GIN_ONLY = 0.0  # set >0 to re-enable gin-only curriculum

    def p_dumb_for_episode(t: int) -> float:
        return max(0.0, 0.5 - (0.5 * (t / 50000.0)))

    def sample_action(
            obs_vec: np.ndarray,
            legal: List[pb.Action],
            *,
            gin_only_episode: bool,
    ) -> Tuple[int, float, float, float, np.ndarray]:
        model.eval()
        with torch.no_grad():
            obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=ppo_cfg.device).unsqueeze(0)
            logits, value = model(obs_t)
            logits = logits.squeeze(0)

            mask_np = legal_mask_from_actions(legal, gin_only_episode=gin_only_episode)
            mask_t = torch.tensor(mask_np, dtype=torch.bool, device=ppo_cfg.device)

            dist = masked_categorical(logits, mask_t)
            act = dist.sample()
            logp = dist.log_prob(act)
            entropy = dist.entropy().mean()
            return int(act.item()), float(logp.item()), float(value.item()), float(entropy.item()), mask_np

    def greedy_action_from_model(
            actor_model: ActorCritic,
            obs_msg: pb.Observation,
            legal_actions: List[pb.Action],
    ) -> pb.Action:
        obs_vec = encode_obs_for_actor(obs_msg)
        obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=ppo_cfg.device).unsqueeze(0)
        actor_model.eval()
        with torch.no_grad():
            logits, _ = actor_model(obs_t)
            logits = logits.squeeze(0)
            mask_np = legal_mask_from_actions(legal_actions, gin_only_episode=False)
            mask_t = torch.tensor(mask_np, dtype=torch.bool, device=ppo_cfg.device)
            neg_inf = torch.finfo(logits.dtype).min
            masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=logits.device, dtype=logits.dtype))
            idx = int(torch.argmax(masked_logits).item())
        return index_to_action(idx)

    best_metric, best_episode, update_counter = _load_best_metric(best_metric_path)
    if best_metric is None:
        best_metric = -float("inf")
    if best_episode is None:
        best_episode = 0
    if update_counter is None:
        update_counter = 0
    update_counter = int(update_counter)

    while episode_counter < target_episode:
        episode_seed = ppo_cfg.seed + episode_counter + 1
        session_id, obs, legal = client.reset(seed=episode_seed, include_private=obs_include_private)

        # Opponent fixed per episode
        p_dumb = p_dumb_for_episode(episode_counter)
        use_dumb = random.random() < p_dumb
        episode_opponent = "dumb" if use_dumb else "heur"
        run_progress = episode_counter - run_start_episode
        self_play_ramp = 50_000
        mix_target = max(0.0, min(self_play_mix, 1.0))
        mix_start = min(0.1, mix_target)
        if self_play_ramp <= 0 or mix_target <= mix_start:
            mix_now = mix_target
        else:
            ramp_frac = min(1.0, run_progress / self_play_ramp)
            mix_now = mix_start + (mix_target - mix_start) * ramp_frac
        use_self_play = random.random() < mix_now
        if use_self_play:
            episode_opponent = "self"

        # Gin-only curriculum flag (fixed per episode)
        gin_only_episode = random.random() < P_GIN_ONLY

        def episode_opponent_policy(o: pb.Observation, la: List[pb.Action]) -> pb.Action:
            if use_self_play:
                actor_model = best_self_play_model or model
                return greedy_action_from_model(actor_model, o, la)
            la2 = _filter_legal_actions_for_opponent(la, gin_only_episode=gin_only_episode)
            if not la2:
                la2 = list(la)
            return opponent_policy_dumb(o, la2) if use_dumb else opponent_fn(o, la2)

        last_p0_transition_index: Optional[int] = None
        ep_return_p0 = 0.0
        ep_meld = 0.0
        ep_dw = 0.0
        ep_terminal = 0.0
        ep_entropy_sum = 0.0
        ep_entropy_count = 0
        ep_steps = 0
        p0_steps = 0
        ep_phi_sum = 0.0
        ep_melded_sum = 0.0
        ep_num_melds_sum = 0.0
        ep_pairs_sum = 0.0
        ep_run2_sum = 0.0
        ep_flex_sum = 0.0
        ep_singleton_sum = 0.0
        last_info = ""
        terminal_reward_raw = 0.0
        terminal_actor = 0

        done = False
        while not done:
            to_act_before = int(obs.to_act)
            ep_steps += 1

            if to_act_before == 0:
                obs_vec = encode_obs_for_actor(obs)
                act_idx, logp, value, entropy, mask_np = sample_action(
                    obs_vec,
                    legal,
                    gin_only_episode=gin_only_episode,
                )
                chosen_action = index_to_action(act_idx)

                hand_mask_before = _hand_mask_from_obs(obs)
                stats_before = evaluate_structure(hand_mask_before)
                ep_phi_sum += stats_before.phi
                ep_melded_sum += stats_before.melded_count
                ep_num_melds_sum += stats_before.num_melds
                ep_pairs_sum += stats_before.pair_count
                ep_run2_sum += stats_before.run2_count
                ep_flex_sum += stats_before.flex_cards
                ep_singleton_sum += stats_before.singleton_penalty

                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=chosen_action,
                    include_private=obs_include_private,
                )
                last_info = info
                terminal_reward_raw = reward_raw
                terminal_actor = to_act_before
                ep_entropy_sum += entropy
                ep_entropy_count += 1
                p0_steps += 1

                # Potential-based shaping (P0 turn)
                hand_mask_after = _hand_mask_from_obs(next_obs)
                if not phi_use_private and int(next_obs.to_act) != 0:
                    # P0's hand is hidden after turn passes; reconstruct from action.
                    if (
                            _is_action_type(chosen_action, pb.DISCARD)
                            or _is_action_type(chosen_action, pb.KNOCK)
                            or _is_action_type(chosen_action, pb.GIN)
                    ):
                        cid = int(chosen_action.card_id)
                        if 0 <= cid < N_CARDS:
                            hand_mask_after = hand_mask_before & ~(1 << cid)
                stats_after = evaluate_structure(hand_mask_after)
                delta_phi = stats_after.phi - stats_before.phi
                shape_reward = float(np.clip(delta_phi, -reward_cfg.shaping_clip_abs, reward_cfg.shaping_clip_abs))

                draw_penalty = 0.0
                if _is_action_type(chosen_action, pb.DRAW_STOCK):
                    can_draw_discard = any(_is_action_type(a, pb.DRAW_DISCARD) for a in legal)
                    discard_top = int(obs.discard_top)
                    if can_draw_discard and 0 <= discard_top < N_CARDS:
                        hypot_mask = hand_mask_before | (1 << discard_top)
                        stats_with_discard = evaluate_structure(hypot_mask)
                        if (
                                stats_with_discard.melded_count > stats_before.melded_count
                                or stats_with_discard.num_melds > stats_before.num_melds
                                or (stats_with_discard.pair_count + stats_with_discard.run2_count)
                                > (stats_before.pair_count + stats_before.run2_count)
                                or stats_with_discard.flex_cards > stats_before.flex_cards
                        ):
                            draw_penalty = reward_cfg.draw_stock_dominated_penalty

                terminal_component = 0.0
                if done:
                    terminal_component = terminal_reward_from_outcome(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                        info=info,
                    )

                reward_p0 = (
                    (reward_cfg.shape_scale * shape_reward)
                    + (reward_cfg.draw_penalty_scale * draw_penalty)
                    + (reward_cfg.terminal_scale * terminal_component)
                )
                ep_return_p0 += reward_p0
                ep_meld += reward_cfg.shape_scale * shape_reward
                ep_dw += reward_cfg.draw_penalty_scale * draw_penalty
                ep_terminal += reward_cfg.terminal_scale * terminal_component

                rollout.append(
                    Transition(
                        obs=obs_vec,
                        act=act_idx,
                        logp=logp,
                        value=value,
                        reward=reward_p0,
                        done=done,
                        legal_mask=mask_np,
                    )
                )
                last_p0_transition_index = len(rollout) - 1

                obs, legal = next_obs, next_legal

            else:
                opp_action = episode_opponent_policy(obs, legal)
                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=opp_action,
                    include_private=obs_include_private,
                )
                last_info = info

                if done and last_p0_transition_index is not None:
                    reward_p0 = terminal_reward_from_outcome(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                        info=info,
                    )
                    scaled_terminal = reward_cfg.terminal_scale * reward_p0
                    rollout[last_p0_transition_index].reward += scaled_terminal
                    rollout[last_p0_transition_index].done = True
                    ep_return_p0 += scaled_terminal
                    ep_terminal += scaled_terminal
                    terminal_reward_raw = reward_raw
                    terminal_actor = to_act_before

                obs, legal = next_obs, next_legal

            if len(rollout) >= ppo_cfg.rollout_steps:
                model.train()
                batch = rollout[: ppo_cfg.rollout_steps]
                bootstrap_value = 0.0
                if not batch[-1].done and len(rollout) > ppo_cfg.rollout_steps:
                    bootstrap_value = float(rollout[ppo_cfg.rollout_steps].value)
                adv, rets = compute_gae(
                    batch,
                    gamma=ppo_cfg.gamma,
                    lam=ppo_cfg.gae_lambda,
                    last_value=bootstrap_value,
                )
                stats = ppo_update(model, optimizer, batch, adv, rets, ppo_cfg)

                rollout = rollout[ppo_cfg.rollout_steps:]

                if last_p0_transition_index is not None:
                    last_p0_transition_index -= ppo_cfg.rollout_steps
                    if last_p0_transition_index < 0:
                        last_p0_transition_index = None

                _save_checkpoint(ckpt_latest, model, optimizer, episode_counter)

                metric = _mean_last(score_returns, 200) if reward_cfg.terminal_mode == "score" else _mean_last(ret_all, 200)
                if metric > best_metric:
                    best_metric = metric
                    best_episode = episode_counter
                    _save_checkpoint(ckpt_best, model, optimizer, episode_counter)
                    _save_best_metric(best_metric_path, best_metric, episode_counter, update_counter)
                _save_training_metrics(best_metric_path, best_metric, best_episode, update_counter)

                update_counter += 1
                ret_trend = _trend_delta(ret_all, 25)
                win_rate = _mean(win_rates)
                print(
                    f"[update] u={update_counter} ep={episode_counter}/{target_episode} "
                    f"ret50={_avg_last(ret_all):.2f} trend50={ret_trend:+.2f} "
                    f"win200={win_rate:.2f} gin_win200={_ratio(sum(p0_gin_win_rates), sum(p0_win_rates)):.2f} "
                    f"knock_win200={_ratio(sum(p0_knock_win_rates), sum(p0_win_rates)):.2f} "
                    f"len50={_mean(ep_lens):.1f} phi50={_mean(phi_avg):.2f} phi200={_mean_last(phi_avg_long, 200):.2f} "
                    f"phi_trend={_trend_delta(phi_avg, 25):+.2f} "
                    f"ploss={stats['policy_loss']:.3f} vloss={stats['value_loss']:.3f} "
                    f"ent={stats['entropy']:.3f} kl={stats['approx_kl']:.4f} "
                    f"best={best_metric:.2f}"
                )
                if tb_writer is not None:
                    tb_writer.add_scalar("train/policy_loss", stats["policy_loss"], update_counter)
                    tb_writer.add_scalar("train/value_loss", stats["value_loss"], update_counter)
                    tb_writer.add_scalar("train/entropy", stats["entropy"], update_counter)
                    tb_writer.add_scalar("train/approx_kl", stats["approx_kl"], update_counter)

                if save_episode_checkpoints:
                    _save_checkpoint(
                        os.path.join(ep_dir, f"ppo_ep_{episode_counter}.pt"),
                        model,
                        optimizer,
                        episode_counter,
                    )

        # end episode bookkeeping
        ret_all.append(ep_return_p0)
        if episode_opponent == "dumb":
            ret_dumb.append(ep_return_p0)
        else:
            ret_heur.append(ep_return_p0)
        ret_meld.append(ep_meld)
        ret_dw.append(ep_dw)
        ret_terminal.append(ep_terminal)
        ep_lens.append(ep_steps)
        entropies.append(ep_entropy_sum / max(ep_entropy_count, 1))
        phi_avg.append(ep_phi_sum / max(p0_steps, 1))
        phi_melded.append(ep_melded_sum / max(p0_steps, 1))
        phi_num_melds.append(ep_num_melds_sum / max(p0_steps, 1))
        phi_pairs.append(ep_pairs_sum / max(p0_steps, 1))
        phi_run2.append(ep_run2_sum / max(p0_steps, 1))
        phi_flex.append(ep_flex_sum / max(p0_steps, 1))
        phi_singleton.append(ep_singleton_sum / max(p0_steps, 1))
        phi_avg_long.append(phi_avg[-1])
        phi_ema = _ema_update(phi_ema, phi_avg[-1], phi_ema_alpha)
        phi_melded_ema = _ema_update(phi_melded_ema, phi_melded[-1], phi_ema_alpha)
        phi_num_melds_ema = _ema_update(phi_num_melds_ema, phi_num_melds[-1], phi_ema_alpha)
        phi_pairs_ema = _ema_update(phi_pairs_ema, phi_pairs[-1], phi_ema_alpha)
        phi_run2_ema = _ema_update(phi_run2_ema, phi_run2[-1], phi_ema_alpha)
        phi_flex_ema = _ema_update(phi_flex_ema, phi_flex[-1], phi_ema_alpha)
        phi_singleton_ema = _ema_update(phi_singleton_ema, phi_singleton[-1], phi_ema_alpha)

        base_terminal = p0_reward_from_step(reward_cfg, terminal_reward_raw, terminal_actor)
        score_returns.append(base_terminal)
        won = 1.0 if base_terminal > 0 else 0.0
        lost = 1.0 if base_terminal < 0 else 0.0
        win_rates.append(won)
        p0_win_rates.append(won)
        term_type = _infer_terminal_type_from_info(last_info)
        p0_gin_win_rates.append(1.0 if (won == 1.0 and term_type == "gin") else 0.0)
        p0_knock_win_rates.append(1.0 if (won == 1.0 and term_type == "knock") else 0.0)
        stock_rates.append(1.0 if "stock" in (last_info or "").lower() else 0.0)

        if tb_writer is not None:
            tb_writer.add_scalar("rolling/return50", _avg_last(ret_all), episode_counter)
            tb_writer.add_scalar("rolling/return200", _mean_last(ret_all, 200), episode_counter)
            tb_writer.add_scalar("rolling/return500", _mean_last(ret_all, 500), episode_counter)
            tb_writer.add_scalar("rolling/score200", _mean_last(score_returns, 200), episode_counter)
            tb_writer.add_scalar("rolling/score500", _mean_last(score_returns, 500), episode_counter)
            tb_writer.add_scalar("rolling/phi50", _mean(phi_avg), episode_counter)
            tb_writer.add_scalar("rolling/phi200", _mean_last(phi_avg_long, 200), episode_counter)
            tb_writer.add_scalar("rolling/phi500", _mean_last(phi_avg_long, 500), episode_counter)
            tb_writer.add_scalar("rolling/win200", _mean(win_rates), episode_counter)
            tb_writer.add_scalar("rolling/p0_gin_win200", _ratio(sum(p0_gin_win_rates), sum(p0_win_rates)), episode_counter)
            tb_writer.add_scalar("rolling/p0_knock_win200", _ratio(sum(p0_knock_win_rates), sum(p0_win_rates)), episode_counter)
            tb_writer.add_scalar("rolling/len50", _mean(ep_lens), episode_counter)
            tb_writer.add_scalar("rolling/entropy50", _mean(entropies), episode_counter)
            tb_writer.add_scalar("rolling/entropy200", _mean_last(entropies, 200), episode_counter)

        episode_counter += 1
        if self_play_mix > 0 and self_play_refresh_every > 0:
            if (episode_counter - run_start_episode) % self_play_refresh_every == 0:
                refreshed = load_self_play_model(ckpt_best)
                if refreshed is not None:
                    best_self_play_model = refreshed
        run_elapsed = time.time() - run_start_time
        run_progress = episode_counter - run_start_episode
        eta_seconds = 0.0
        if run_progress > 0:
            eta_seconds = (run_elapsed / run_progress) * (target_episode - episode_counter)

        if episode_counter % 50 == 0:
            print(
                f"[episode] {episode_counter}/{target_episode} "
                f"ret50={_avg_last(ret_all):.2f} phi50={_mean(phi_avg):.2f} "
                f"phi200={_mean_last(phi_avg_long, 200):.2f} phi500={_mean_last(phi_avg_long, 500):.2f} "
                f"m50={_mean(phi_melded):.2f} n50={_mean(phi_num_melds):.2f} "
                f"p50={_mean(phi_pairs):.2f} r50={_mean(phi_run2):.2f} "
                f"f50={_mean(phi_flex):.2f} s50={_mean(phi_singleton):.2f} "
                f"phi_ema={phi_ema:.2f} "
                    f"shape50={_mean(ret_meld):.2f} pen50={_mean(ret_dw):.2f} term50={_mean(ret_terminal):.2f} "
                f"win200={_mean(win_rates):.2f} gin_win200={_ratio(sum(p0_gin_win_rates), sum(p0_win_rates)):.2f} "
                f"knock_win200={_ratio(sum(p0_knock_win_rates), sum(p0_win_rates)):.2f} "
                f"len50={_mean(ep_lens):.1f} ent50={_mean(entropies):.3f} "
                f"last_end={last_info}"
            )
            if tb_writer is not None:
                tb_writer.add_scalar("run/episode", episode_counter, episode_counter)
                tb_writer.add_scalar("run/target_episode", target_episode, episode_counter)
                tb_writer.add_scalar("run/elapsed_seconds", run_elapsed, episode_counter)
                tb_writer.add_scalar("run/eta_seconds", eta_seconds, episode_counter)
                tb_writer.add_scalar(
                    "run/progress_frac",
                    0.0 if target_episode == 0 else (episode_counter / target_episode),
                    episode_counter,
                )
                tb_writer.add_scalar("run/self_play_mix", mix_now, episode_counter)

    if rollout:
        model.train()
        adv, rets = compute_gae(rollout, gamma=ppo_cfg.gamma, lam=ppo_cfg.gae_lambda)
        stats = ppo_update(model, optimizer, rollout, adv, rets, ppo_cfg)
        _save_checkpoint(ckpt_latest, model, optimizer, episode_counter)

        metric = _mean_last(score_returns, 200) if reward_cfg.terminal_mode == "score" else _mean_last(ret_all, 200)
        if metric > best_metric:
            best_metric = metric
            best_episode = episode_counter
            _save_checkpoint(ckpt_best, model, optimizer, episode_counter)
            _save_best_metric(best_metric_path, best_metric, episode_counter, update_counter)

        print(f"[final update] {stats} best_metric={best_metric:.2f}")
    if tb_writer is not None:
        tb_writer.close()


# -----------------------------
# Eval
# -----------------------------
def greedy_action(model: ActorCritic, obs_vec: np.ndarray, legal: List[pb.Action], device: str) -> int:
    """Deterministic eval: argmax over masked logits."""
    model.eval()
    with torch.no_grad():
        obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
        logits, _ = model(obs_t)
        logits = logits.squeeze(0)

        mask_np = legal_mask_from_actions(legal, gin_only_episode=False)
        mask_t = torch.tensor(mask_np, dtype=torch.bool, device=device)

        neg_inf = torch.finfo(logits.dtype).min
        masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=device, dtype=logits.dtype))
        return int(torch.argmax(masked_logits).item())


def run_eval(
        grpc_target: str,
        games: int,
        ppo_cfg: PPOConfig,
        reward_cfg: RewardConfig,
        checkpoint_path: str,
        opponent_name: str,
        include_private: bool = False,
) -> None:
    client = GinClient(grpc_target)
    model = ActorCritic(obs_dim=OBS_DIM, n_actions=N_ACTIONS).to(ppo_cfg.device)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=ppo_cfg.device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)

    opp_name = opponent_name.lower()
    if opp_name == "dumb":
        opp_fn = opponent_policy_dumb
        opp_name = "dumb"
    elif opp_name in ("heur", "heuristic"):
        opp_fn = pick_action_heuristic
        opp_name = "heur"
    else:
        raise ValueError("eval_opponent must be 'dumb' or 'heur'")

    scores: List[float] = []
    endings: Dict[str, int] = {}
    p0_wins = 0
    p1_wins = 0
    ties = 0
    gin_p0 = 0
    knock_p0 = 0
    gin_p1 = 0
    knock_p1 = 0
    stock_empty = 0
    unknown_end = 0

    for i in range(games):
        seed = ppo_cfg.seed + 1_000_000 + i
        session_id, obs, legal = client.reset(seed=seed, include_private=include_private)

        done = False
        ep_return_p0 = 0.0
        last_info = ""

        while not done:
            to_act_before = int(obs.to_act)

            if to_act_before == 0:
                obs_vec = encode_obs_for_actor(obs)
                act_idx = greedy_action(model, obs_vec, legal, ppo_cfg.device)
                chosen_action = index_to_action(act_idx)

                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=chosen_action,
                    include_private=include_private,
                )
                last_info = info
                if done:
                    ep_return_p0 += p0_reward_from_step(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                    )
                obs, legal = next_obs, next_legal
            else:
                opp_action = opp_fn(obs, legal)
                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=opp_action,
                    include_private=include_private,
                )
                last_info = info
                if done:
                    ep_return_p0 += p0_reward_from_step(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                    )
                obs, legal = next_obs, next_legal

        scores.append(ep_return_p0)
        endings[last_info] = endings.get(last_info, 0) + 1
        if ep_return_p0 > 0:
            p0_wins += 1
        elif ep_return_p0 < 0:
            p1_wins += 1
        else:
            ties += 1

        term = (last_info or "").lower()
        if "gin" in term:
            if ep_return_p0 > 0:
                gin_p0 += 1
            elif ep_return_p0 < 0:
                gin_p1 += 1
            else:
                unknown_end += 1
        elif "knock" in term:
            if ep_return_p0 > 0:
                knock_p0 += 1
            elif ep_return_p0 < 0:
                knock_p1 += 1
            else:
                unknown_end += 1
        elif "stock" in term:
            stock_empty += 1
        else:
            unknown_end += 1

        print(f"[eval] game={i+1}/{games} opp={opp_name} score={ep_return_p0:.2f} info={last_info}")

    total = max(games, 1)
    p0_win_rate = p0_wins / total
    p1_win_rate = p1_wins / total
    p0_win_total = max(p0_wins, 1)
    p1_win_total = max(p1_wins, 1)

    print(
        f"[eval summary] opp={opp_name} games={games} "
        f"mean={float(np.mean(scores)):.2f} std={float(np.std(scores)):.2f} "
        f"p0_win%={p0_win_rate*100:.1f} p1_win%={p1_win_rate*100:.1f} ties={ties}"
    )
    print(
        f"[eval p0 wins] total={p0_wins} gin={gin_p0} ({(gin_p0 / p0_win_total)*100:.1f}%) "
        f"knock={knock_p0} ({(knock_p0 / p0_win_total)*100:.1f}%)"
    )
    print(
        f"[eval p1 wins] total={p1_wins} gin={gin_p1} ({(gin_p1 / p1_win_total)*100:.1f}%) "
        f"knock={knock_p1} ({(knock_p1 / p1_win_total)*100:.1f}%)"
    )
    print(
        f"[eval ends] stock_empty={stock_empty} unknown={unknown_end}"
    )
    for k, v in sorted(endings.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        print(f"[eval ending] count={v} info={k}")


# -----------------------------
# Phi baseline eval
# -----------------------------
def run_phi_baseline(
        grpc_target: str,
        games: int,
        ppo_cfg: PPOConfig,
        opponent_name: str,
        *,
        p0_policy_name: str,
        include_private: bool = False,
) -> None:
    client = GinClient(grpc_target)

    opp_name = opponent_name.lower()
    if opp_name == "dumb":
        opp_fn = opponent_policy_dumb
        opp_name = "dumb"
    elif opp_name in ("heur", "heuristic"):
        opp_fn = pick_action_heuristic
        opp_name = "heur"
    else:
        raise ValueError("eval_opponent must be 'dumb' or 'heur'")

    p0_name = p0_policy_name.lower()
    if p0_name == "dumb":
        p0_fn = opponent_policy_dumb
        p0_name = "dumb"
    elif p0_name in ("heur", "heuristic"):
        p0_fn = pick_action_heuristic
        p0_name = "heur"
    else:
        raise ValueError("p0_policy_name must be 'dumb' or 'heur'")

    phi_means: List[float] = []
    phi_steps: List[int] = []

    for i in range(games):
        seed = ppo_cfg.seed + 2_000_000 + i
        session_id, obs, legal = client.reset(seed=seed, include_private=include_private)

        done = False
        phi_sum = 0.0
        p0_turns = 0

        while not done:
            to_act_before = int(obs.to_act)
            if to_act_before == 0:
                hand_mask = _hand_mask_from_obs(obs)
                stats = evaluate_structure(hand_mask)
                phi_sum += stats.phi
                p0_turns += 1

                chosen_action = p0_fn(obs, legal)
                next_obs, _, done, _, next_legal = client.step(
                    session_id=session_id,
                    action=chosen_action,
                    include_private=include_private,
                )
                obs, legal = next_obs, next_legal
            else:
                opp_action = opp_fn(obs, legal)
                next_obs, _, done, _, next_legal = client.step(
                    session_id=session_id,
                    action=opp_action,
                    include_private=include_private,
                )
                obs, legal = next_obs, next_legal

        phi_means.append(phi_sum / max(p0_turns, 1))
        phi_steps.append(p0_turns)

    print(
        f"[phi baseline] p0={p0_name} vs={opp_name} games={games} "
        f"phi_mean={float(np.mean(phi_means)):.3f} phi_std={float(np.std(phi_means)):.3f} "
        f"p0_steps_mean={float(np.mean(phi_steps)):.1f}"
    )


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grpc_target", type=str, required=True, help="gRPC target like localhost:50051")

    # In training mode, --episodes means "additional episodes to run"
    parser.add_argument("--episodes", type=int, default=2000, help="Number of additional episodes to run (delta).")

    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--include_private", action="store_true", help="If set, server includes both hands (NOT fair).")
    parser.add_argument("--no_phi_private", action="store_true", help="Do not request private hands for Phi shaping.")
    parser.add_argument("--no_tensorboard", action="store_true", help="Disable TensorBoard logging.")
    parser.add_argument("--self_play_mix", type=float, default=0.0, help="Probability of self-play opponent per episode.")

    # checkpoint/output controls (training)
    parser.add_argument("--init_checkpoint", type=str, default=None, help="Optional checkpoint file to start training from.")
    parser.add_argument("--out_dir", type=str, default="gin_bot/checkpoints/experiments", help="Base output directory for experiment artifacts.")
    parser.add_argument("--experiment_name", type=str, default="default", help="Experiment name (used to name output files).")
    parser.add_argument(
        "--save_episode_checkpoints",
        action="store_true",
        help="If set, also save per-episode checkpoints under <out_dir>/<experiment_name>/episodes/.",
    )

    # reward semantics toggle
    parser.add_argument("--reward_p0_perspective", action="store_true", help="Reward is always from P0 perspective.")
    parser.add_argument("--reward_actor_perspective", action="store_true", help="Reward is for actor before step.")

    # terminal reward mode
    parser.add_argument(
        "--terminal_mode",
        type=str,
        default="fixed",
        choices=["fixed", "score"],
        help="Terminal reward mode: 'fixed' (low-variance win/loss with gin bonus) or 'score' (server score).",
    )
    parser.add_argument("--terminal_scale", type=float, default=1.0, help="Scale factor for terminal reward.")
    parser.add_argument("--shape_scale", type=float, default=1.0, help="Scale factor for Phi shaping reward.")
    parser.add_argument("--draw_penalty_scale", type=float, default=1.0, help="Scale factor for draw penalty.")

    # eval mode
    parser.add_argument("--eval", action="store_true", help="Run evaluation instead of training.")
    parser.add_argument("--eval_games", type=int, default=200)
    parser.add_argument("--eval_opponent", type=str, default="heur", help="dumb|heur")
    parser.add_argument("--phi_baseline_games", type=int, default=0, help="Run phi baselines for dumb/heur P0.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Checkpoint path to load for eval (defaults to <out_dir>/<experiment_name>/<experiment_name>_latest.pt)",
    )

    args = parser.parse_args()

    reward_cfg = RewardConfig(
        reward_from_p0_perspective=bool(args.reward_p0_perspective or not args.reward_actor_perspective),
        reward_from_actor_perspective=bool(args.reward_actor_perspective),
        terminal_mode=str(args.terminal_mode),
        terminal_scale=float(args.terminal_scale),
        shape_scale=float(args.shape_scale),
        draw_penalty_scale=float(args.draw_penalty_scale),
    )

    ppo_cfg = PPOConfig(device=args.device)

    if args.eval:
        ckpt = args.checkpoint
        if not ckpt:
            ckpt = os.path.join(args.out_dir, args.experiment_name, f"{args.experiment_name}_latest.pt")
        run_eval(
            grpc_target=args.grpc_target,
            games=args.eval_games,
            ppo_cfg=ppo_cfg,
            reward_cfg=reward_cfg,
            checkpoint_path=ckpt,
            opponent_name=args.eval_opponent,
            include_private=args.include_private,
        )
        if int(args.phi_baseline_games) > 0:
            run_phi_baseline(
                grpc_target=args.grpc_target,
                games=int(args.phi_baseline_games),
                ppo_cfg=ppo_cfg,
                opponent_name=args.eval_opponent,
                p0_policy_name="dumb",
                include_private=args.include_private,
            )
            run_phi_baseline(
                grpc_target=args.grpc_target,
                games=int(args.phi_baseline_games),
                ppo_cfg=ppo_cfg,
                opponent_name=args.eval_opponent,
                p0_policy_name="heur",
                include_private=args.include_private,
            )
        return

    run_training(
        grpc_target=args.grpc_target,
        episodes_to_run=args.episodes,
        ppo_cfg=ppo_cfg,
        reward_cfg=reward_cfg,
        opponent_fn=pick_action_heuristic,
        init_checkpoint=args.init_checkpoint,
        out_dir=args.out_dir,
        experiment_name=args.experiment_name,
        save_episode_checkpoints=bool(args.save_episode_checkpoints),
        include_private=args.include_private,
        enable_tensorboard=not bool(args.no_tensorboard),
        phi_use_private=not bool(args.no_phi_private),
        self_play_mix=float(args.self_play_mix),
    )


if __name__ == "__main__":
    main()
