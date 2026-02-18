"""
minimal_ppo_gin_bot.py

A minimal, clean PPO training script for your Gin-Rummy gRPC API using:
  - FIXED action space
  - Action masking (only legal actions get probability mass)
  - Terminal reward (either server score or fixed win/loss with gin bonus)

This file is designed to be easy to read first, fast second.

Dependencies:
  pip install torch numpy tensorboard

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
from gin_bot.meld_hunter_bot import pick_action_meld_hunter

# -----------------------------
# Import your protobuf modules
# -----------------------------
try:
    from gin_bot import ginrl_pb2 as pb  # type: ignore
    from gin_bot import ginrl_pb2_grpc as pb_grpc  # type: ignore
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


def greedy_action_from_model(
        actor_model: ActorCritic,
        obs_msg: pb.Observation,
        legal_actions: List[pb.Action],
        device: str,
) -> pb.Action:
    obs_vec = encode_obs_for_actor(obs_msg)
    obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
    actor_model.eval()
    with torch.no_grad():
        logits, _ = actor_model(obs_t)
        logits = logits.squeeze(0)
        mask_np = legal_mask_from_actions(legal_actions, gin_only_episode=False)
        mask_t = torch.tensor(mask_np, dtype=torch.bool, device=device)
        neg_inf = torch.finfo(logits.dtype).min
        masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=logits.device, dtype=logits.dtype))
        idx = int(torch.argmax(masked_logits).item())
    return index_to_action(idx)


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
OBS_IN_MELD_DIM = 52
OBS_IN_PAIR_DIM = 52
OBS_IN_RUN2_DIM = 52
OBS_DIM = (
    OBS_HAND_DIM
    + OBS_DISCARD_TOP_DIM
    + OBS_DISCARD_PILE_DIM
    + OBS_OPP_DISCARD_DIM
    + OBS_OPP_PICKUP_DIM
    + OBS_SCALAR_DIM
    + OBS_DEADWOOD_DIM
    + OBS_IN_MELD_DIM
    + OBS_IN_PAIR_DIM
    + OBS_IN_RUN2_DIM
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
    hand_mask = 0
    for cid in hand_ids:
        c = int(cid)
        if 0 <= c < N_CARDS:
            hand_mask |= (1 << c)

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
        c = int(cid)
        if 0 <= c < N_CARDS:
            rank_counts[CARD_RANKS[c]] += 1
    for cid in hand_ids:
        c = int(cid)
        if 0 <= c < N_CARDS and rank_counts[CARD_RANKS[c]] >= 2:
            in_pair[c] = 1.0

    in_run2 = np.zeros(N_CARDS, dtype=np.float32)
    if hand_ids:
        suit_rank = [[False] * 13 for _ in range(4)]
        for cid in hand_ids:
            c = int(cid)
            if 0 <= c < N_CARDS:
                suit_rank[CARD_SUITS[c]][CARD_RANKS[c]] = True
        for cid in hand_ids:
            c = int(cid)
            if 0 <= c < N_CARDS:
                r = CARD_RANKS[c]
                s = CARD_SUITS[c]
                has_neighbor = (r > 0 and suit_rank[s][r - 1]) or (r < 12 and suit_rank[s][r + 1])
                if has_neighbor:
                    in_run2[c] = 1.0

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
_PHI_MELD_CACHE: Dict[int, float] = {}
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


def phi_meld(hand_mask: int) -> float:
    cached = _PHI_MELD_CACHE.get(hand_mask)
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
        return 0.0

    rank_counts = [0] * 13
    suit_rank = [[False] * 13 for _ in range(4)]
    for cid in cards:
        r = CARD_RANKS[cid]
        s = CARD_SUITS[cid]
        rank_counts[r] += 1
        suit_rank[s][r] = True

    pair_count = sum(1 for c in rank_counts if c == 2)
    set3_count = sum(1 for c in rank_counts if c >= 3)
    pair_cards = sum(1 for cid in cards if rank_counts[CARD_RANKS[cid]] >= 2)

    run2_count = 0
    run3_count = 0
    gap_run_count = 0
    run2_cards = 0
    for s in range(4):
        for r in range(12):
            if suit_rank[s][r] and suit_rank[s][r + 1]:
                run2_count += 1
        for r in range(11):
            if suit_rank[s][r] and suit_rank[s][r + 1] and suit_rank[s][r + 2]:
                run3_count += 1
        for r in range(11):
            if suit_rank[s][r] and suit_rank[s][r + 2] and not suit_rank[s][r + 1]:
                gap_run_count += 1

    for cid in cards:
        r = CARD_RANKS[cid]
        s = CARD_SUITS[cid]
        if (r > 0 and suit_rank[s][r - 1]) or (r < 12 and suit_rank[s][r + 1]):
            run2_cards += 1

    melded_count, num_melds = evaluate_meld_structure(hand_mask)

    phi = (
        2.5 * melded_count
        + 1.2 * num_melds
        + 0.9 * run3_count
        + 0.6 * run2_count
        + 0.5 * pair_count
        + 0.3 * set3_count
        + 0.3 * gap_run_count
        + 0.2 * pair_cards
        + 0.2 * run2_cards
    )

    if len(_PHI_MELD_CACHE) >= _CACHE_MAX:
        _PHI_MELD_CACHE.clear()
    _PHI_MELD_CACHE[hand_mask] = phi
    return phi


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
    terminal_mode: str = "fixed"  # "fixed" | "score" | "diff"

    # Fixed terminal reward magnitudes (terminal should dominate dense shaping)
    fixed_win_knock: float = 5.0
    fixed_win_gin: float = 30.0
    fixed_loss_knock: float = -5.0
    fixed_loss_gin: float = -30.0

    # Safety: clip terminal reward
    terminal_clip_abs: float = 100.0

    # Potential-based shaping
    shape_mode: str = "phi"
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
    def __init__(
            self,
            obs_dim: int,
            n_actions: int,
            hidden: int = 256,
            layers: int = 2,
            value_head_layers: int = 1,
            value_head_hidden: Optional[int] = None,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        blocks = [nn.Linear(obs_dim, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            blocks.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        self.shared = nn.Sequential(*blocks)
        self.actor = nn.Linear(hidden, n_actions)
        if value_head_layers < 1:
            raise ValueError("value_head_layers must be >= 1")
        if value_head_hidden is None:
            value_head_hidden = hidden
        if value_head_layers == 1:
            self.critic = nn.Linear(hidden, 1)
        else:
            vblocks = [nn.Linear(hidden, value_head_hidden), nn.Tanh()]
            for _ in range(value_head_layers - 2):
                vblocks.extend([nn.Linear(value_head_hidden, value_head_hidden), nn.Tanh()])
            vblocks.append(nn.Linear(value_head_hidden, 1))
            self.critic = nn.Sequential(*vblocks)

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


def masked_cross_entropy(logits: torch.Tensor, legal_mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    neg_inf = torch.finfo(logits.dtype).min
    masked_logits = torch.where(
        legal_mask,
        logits,
        torch.tensor(neg_inf, device=logits.device, dtype=logits.dtype),
    )
    return nn.functional.cross_entropy(masked_logits, target)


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
    bc_act: int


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

    def snapshot(self, session_id: str) -> pb.SnapshotResponse:
        req = pb.SnapshotRequest(session_id=session_id)
        return self.stub.Snapshot(req)

    def restore(self, session_id: str, snapshot_id: bytes) -> pb.RestoreResponse:
        req = pb.RestoreRequest(session_id=session_id, snapshot_id=snapshot_id)
        return self.stub.Restore(req)

    def set_determinization(
            self,
            session_id: str,
            opponent_player: int,
            opp_hand: List[int],
            stock_order: List[int],
    ) -> pb.SetDeterminizationResponse:
        req = pb.SetDeterminizationRequest(
            session_id=session_id,
            opponent_player=opponent_player,
            opp_hand=opp_hand,
            stock_order=stock_order,
        )
        return self.stub.SetDeterminization(req)


# -----------------------------
# PPO training loop
# -----------------------------
@dataclass(frozen=True)
class PPOConfig:
    rollout_steps: int = 8192
    ppo_epochs: int = 2
    minibatch_size: int = 256

    gamma: float = 0.99
    gae_lambda: float = 0.97
    clip_eps: float = 0.1
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    lr: float = 1e-4

    device: str = "cpu"
    seed: int = 0
    model_hidden: int = 256
    model_layers: int = 2
    value_head_layers: int = 1
    value_head_hidden: int = 0


def ppo_update(
        model: ActorCritic,
        optimizer: optim.Optimizer,
        transitions: List[Transition],
        adv: np.ndarray,
        rets: np.ndarray,
        cfg: PPOConfig,
        bc_coef: float = 0.0,
        ref_model: Optional[ActorCritic] = None,
        kl_bc_coef: float = 0.0,
        bc_gate_eps: float = 0.0,
        bc_gate_temp: float = 1.0,
) -> Dict[str, float]:
    device = cfg.device

    obs_t = torch.tensor(np.stack([tr.obs for tr in transitions]), dtype=torch.float32, device=device)
    act_t = torch.tensor([tr.act for tr in transitions], dtype=torch.int64, device=device)
    bc_act_t = torch.tensor([tr.bc_act for tr in transitions], dtype=torch.int64, device=device)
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
    total_bc_loss = 0.0
    total_bc_ce = 0.0
    total_gate = 0.0
    total_clip_frac = 0.0
    steps = 0
    kl_bc_mean_logged = 0.0

    logp_ref = None
    if ref_model is not None and kl_bc_coef > 0.0:
        ref_model.eval()
        with torch.no_grad():
            ref_logits, _ = ref_model(obs_t)
            neg_inf = torch.finfo(ref_logits.dtype).min
            ref_masked = torch.where(
                mask_t,
                ref_logits,
                torch.tensor(neg_inf, device=device, dtype=ref_logits.dtype),
            )
            logp_ref = torch.log_softmax(ref_masked, dim=-1)

    model.eval()
    with torch.no_grad():
        logits_full, values_full = model(obs_t)
        neg_inf = torch.finfo(logits_full.dtype).min
        masked_full = torch.where(
            mask_t,
            logits_full,
            torch.tensor(neg_inf, device=device, dtype=logits_full.dtype),
        )
        logp_full = torch.log_softmax(masked_full, dim=-1)
        p_full = torch.exp(logp_full)
        if logp_ref is not None:
            kl_bc = (p_full * (logp_full - logp_ref)).sum(dim=-1)
            kl_bc_mean_logged = float(kl_bc.mean().item())
        ret_var = torch.var(ret_t)
        if float(ret_var.item()) > 1e-8:
            explained_var = 1.0 - float(torch.var(ret_t - values_full).item()) / float(ret_var.item())
        else:
            explained_var = 0.0
    model.train()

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
            logp_pi = torch.log_softmax(masked_logits, dim=-1)
            p_pi = torch.exp(logp_pi)

            ratio = torch.exp(logp - old_logp_t[mb])
            unclipped = ratio * adv_t[mb]
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[mb]
            policy_loss = -torch.min(unclipped, clipped).mean()

            value_loss = 0.5 * (ret_t[mb] - values).pow(2).mean()
            approx_kl = (old_logp_t[mb] - logp).mean()

            loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy
            bc_loss = None
            if bc_coef > 0.0:
                bc_idx = bc_act_t[mb] >= 0
                if torch.any(bc_idx):
                    bc_ce = masked_cross_entropy(
                        logits[bc_idx],
                        mask_t[mb][bc_idx],
                        bc_act_t[mb][bc_idx],
                    )
                    adv_bc = adv_t[mb][bc_idx]
                    gate = torch.clamp((adv_bc - bc_gate_eps) / bc_gate_temp, 0.0, 1.0)
                    bc_loss = (gate * bc_ce).mean()
                    loss = loss + (bc_coef * bc_loss)
                    total_bc_ce += float(bc_ce.mean().item())
                    total_gate += float(gate.mean().item())

            if kl_bc_coef > 0.0 and logp_ref is not None:
                kl_bc_batch = (p_pi * (logp_pi - logp_ref[mb])).sum(dim=-1)
                loss = loss + (kl_bc_coef * kl_bc_batch.mean())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_policy_loss += float(policy_loss.item())
            total_value_loss += float(value_loss.item())
            total_entropy += float(entropy.item())
            total_kl += float(approx_kl.item())
            if bc_loss is not None:
                total_bc_loss += float(bc_loss.item())
            clip_frac = torch.mean((torch.abs(ratio - 1.0) > cfg.clip_eps).float()).item()
            total_clip_frac += float(clip_frac)
            steps += 1

    return {
        "policy_loss": total_policy_loss / max(steps, 1),
        "value_loss": total_value_loss / max(steps, 1),
        "entropy": total_entropy / max(steps, 1),
        "approx_kl": total_kl / max(steps, 1),
        "bc_loss": total_bc_loss / max(steps, 1),
        "bc_ce": total_bc_ce / max(steps, 1),
        "gate_mean": total_gate / max(steps, 1),
        "kl_bc_mean": float(kl_bc_mean_logged),
        "explained_var": float(explained_var),
        "clip_frac": total_clip_frac / max(steps, 1),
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


def _save_self_play_snapshot(
        snapshot_dir: str,
        model: ActorCritic,
        episode: int,
        *,
        keep: int,
) -> List[str]:
    _ensure_dir(snapshot_dir)
    path = os.path.join(snapshot_dir, f"sp_ep_{episode}.pt")
    torch.save({"model_state_dict": model.state_dict(), "episode": int(episode)}, path)
    snapshots = sorted(
        (os.path.join(snapshot_dir, name) for name in os.listdir(snapshot_dir) if name.endswith(".pt")),
        key=lambda p: os.path.getmtime(p),
    )
    while len(snapshots) > keep:
        old = snapshots.pop(0)
        try:
            os.remove(old)
        except Exception:
            break
    return snapshots




def _filter_state_dict_for_model(
        sd: Dict[str, torch.Tensor],
        model: ActorCritic,
) -> Tuple[Dict[str, torch.Tensor], bool]:
    model_sd = model.state_dict()
    filtered: Dict[str, torch.Tensor] = {}
    expanded_obs = False

    for key, tensor in sd.items():
        if key not in model_sd:
            continue
        target = model_sd[key]
        if key == "shared.0.weight":
            if tensor.shape[0] == target.shape[0] and tensor.shape[1] <= target.shape[1]:
                if tensor.shape[1] != target.shape[1]:
                    expanded = target.clone()
                    expanded[:, : tensor.shape[1]] = tensor
                    expanded[:, tensor.shape[1]:] = 0.0
                    filtered[key] = expanded
                    expanded_obs = True
                else:
                    filtered[key] = tensor
                continue
            continue
        if tensor.shape == target.shape:
            filtered[key] = tensor
    return filtered, expanded_obs


def _summarize_state_dict_filter(
        sd: Dict[str, torch.Tensor],
        model: ActorCritic,
        filtered: Dict[str, torch.Tensor],
        *,
        expanded_obs: bool,
) -> str:
    model_sd = model.state_dict()
    total = len(sd)
    kept = len(filtered)
    missing = len([k for k in model_sd if k not in sd])
    mismatched = len([k for k, v in sd.items() if k in model_sd and v.shape != model_sd[k].shape])
    note = []
    if expanded_obs:
        note.append("obs-expanded")
    if mismatched:
        note.append(f"mismatched={mismatched}")
    if missing:
        note.append(f"missing={missing}")
    suffix = f" ({', '.join(note)})" if note else ""
    return f"loaded {kept}/{total} tensors{suffix}"


def load_latest_model_allow_obs_expansion(path: str, model: ActorCritic, optimizer, device: str) -> int:
    if not path or not os.path.exists(path):
        print(f"[init] No checkpoint found at '{path}'. Starting training from scratch.")
        return 0

    ckpt = torch.load(path, map_location=device)
    sd = ckpt.get("model_state_dict", {})

    filtered, expanded_obs = _filter_state_dict_for_model(sd, model)
    if not filtered:
        print(f"[init] Checkpoint {path} incompatible with current model. Starting from scratch.")
        return 0

    model.load_state_dict(filtered, strict=False)
    print(f"[init] {path}: {_summarize_state_dict_filter(sd, model, filtered, expanded_obs=expanded_obs)}")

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


def _play_hand_score(
        client: GinClient,
        seed: int,
        reward_cfg: RewardConfig,
        p0_policy: Callable[[pb.Observation, List[pb.Action]], pb.Action],
        p1_policy: Callable[[pb.Observation, List[pb.Action]], pb.Action],
        *,
        include_private: bool,
) -> float:
    session_id, obs, legal = client.reset(seed=seed, include_private=include_private)
    done = False
    terminal_reward_raw = 0.0
    terminal_actor = 0
    while not done:
        to_act_before = int(obs.to_act)
        if to_act_before == 0:
            action = p0_policy(obs, legal)
        else:
            action = p1_policy(obs, legal)
        obs, reward_raw, done, info, legal = client.step(
            session_id=session_id,
            action=action,
            include_private=include_private,
        )
        if done:
            terminal_reward_raw = reward_raw
            terminal_actor = to_act_before
    return p0_reward_from_step(reward_cfg, terminal_reward_raw, terminal_actor)


def _save_bc_shard(
        out_dir: str,
        shard_idx: int,
        obs_buf: List[np.ndarray],
        act_buf: List[int],
        mask_buf: List[np.ndarray],
        ret_buf: Optional[List[float]] = None,
) -> str:
    _ensure_dir(out_dir)
    obs_arr = np.stack(obs_buf).astype(np.float32, copy=False)
    act_arr = np.array(act_buf, dtype=np.int64)
    mask_arr = np.stack(mask_buf).astype(np.bool_, copy=False)
    path = os.path.join(out_dir, f"bc_shard_{shard_idx:05d}.npz")
    if ret_buf is not None:
        ret_arr = np.array(ret_buf, dtype=np.float32)
        np.savez_compressed(path, obs=obs_arr, act=act_arr, mask=mask_arr, ret=ret_arr)
    else:
        np.savez_compressed(path, obs=obs_arr, act=act_arr, mask=mask_arr)
    return path


def _save_pimc_shard(
        out_dir: str,
        shard_idx: int,
        obs_buf: List[np.ndarray],
        act_buf: List[int],
        mask_buf: List[np.ndarray],
        ret_score_buf: List[float],
        ret_fixed_buf: List[float],
        obs_644_buf: Optional[List[np.ndarray]] = None,
        opp_hand_buf: Optional[List[np.ndarray]] = None,
        q_actions_buf: Optional[List[np.ndarray]] = None,
        q_values_buf: Optional[List[np.ndarray]] = None,
        q_counts_buf: Optional[List[int]] = None,
) -> str:
    _ensure_dir(out_dir)
    obs_arr = np.stack(obs_buf).astype(np.float32, copy=False)
    act_arr = np.array(act_buf, dtype=np.int64)
    mask_arr = np.stack(mask_buf).astype(np.bool_, copy=False)
    ret_score_arr = np.array(ret_score_buf, dtype=np.float32)
    ret_fixed_arr = np.array(ret_fixed_buf, dtype=np.float32)
    path = os.path.join(out_dir, f"pimc_shard_{shard_idx:05d}.npz")
    payload = {
        "obs": obs_arr,
        "act": act_arr,
        "mask": mask_arr,
        "ret_score": ret_score_arr,
        "ret_fixed": ret_fixed_arr,
    }
    if obs_644_buf is not None:
        payload["obs_644"] = np.stack(obs_644_buf).astype(np.float32, copy=False)
    if opp_hand_buf is not None:
        payload["opp_hand"] = np.stack(opp_hand_buf).astype(np.float32, copy=False)
    if q_actions_buf is not None and q_values_buf is not None and q_counts_buf is not None:
        payload["q_actions"] = np.stack(q_actions_buf).astype(np.int64, copy=False)
        payload["q_values"] = np.stack(q_values_buf).astype(np.float32, copy=False)
        payload["q_counts"] = np.array(q_counts_buf, dtype=np.int64)
    np.savez_compressed(path, **payload)
    return path


def generate_bc_dataset(
        grpc_target: str,
        episodes: int,
        out_dir: str,
        *,
        max_steps: int = 100,
        shard_size: int = 100_000,
        seed: int = 0,
        reward_cfg: Optional["RewardConfig"] = None,
        include_returns: bool = False,
) -> List[str]:
    client = GinClient(grpc_target)
    paths: List[str] = []
    obs_buf: List[np.ndarray] = []
    act_buf: List[int] = []
    mask_buf: List[np.ndarray] = []
    ret_buf: List[float] = []
    shard_idx = 0

    for ep in range(episodes):
        episode_seed = seed + 2_000_000 + ep
        session_id, obs, legal = client.reset(seed=episode_seed, include_private=True)

        done = False
        steps = 0
        ep_obs: List[np.ndarray] = []
        ep_act: List[int] = []
        ep_mask: List[np.ndarray] = []
        ep_q_actions: List[np.ndarray] = []
        ep_q_values: List[np.ndarray] = []
        ep_q_counts: List[int] = []
        while not done and steps < max_steps:
            to_act_before = int(obs.to_act)
            if to_act_before == 0:
                action = pick_action_meld_hunter(obs, legal)
                obs_vec = encode_obs_for_actor(obs)
                mask_np = legal_mask_from_actions(legal, gin_only_episode=False)
                act_idx = action_to_index(action)
                ep_obs.append(obs_vec)
                ep_act.append(act_idx)
                ep_mask.append(mask_np)
            else:
                action = pick_action_meld_hunter(obs, legal)

            next_obs, reward_raw, done, info, next_legal = client.step(
                session_id=session_id,
                action=action,
                include_private=True,
            )
            obs, legal = next_obs, next_legal
            steps += 1

        if include_returns:
            if reward_cfg is None:
                raise ValueError("reward_cfg required when include_returns=True")
            terminal_component = terminal_reward_from_outcome(
                reward_cfg,
                reward_from_server=reward_raw,
                actor_to_act_before_step=to_act_before,
                info=info,
            )
            ret_val = float(reward_cfg.terminal_scale * terminal_component)
            ret_buf.extend([ret_val] * len(ep_obs))

        obs_buf.extend(ep_obs)
        act_buf.extend(ep_act)
        mask_buf.extend(ep_mask)

        while len(obs_buf) >= shard_size:
            path = _save_bc_shard(
                out_dir,
                shard_idx,
                obs_buf[:shard_size],
                act_buf[:shard_size],
                mask_buf[:shard_size],
                ret_buf[:shard_size] if include_returns else None,
            )
            paths.append(path)
            obs_buf = obs_buf[shard_size:]
            act_buf = act_buf[shard_size:]
            mask_buf = mask_buf[shard_size:]
            if include_returns:
                ret_buf = ret_buf[shard_size:]
            shard_idx += 1

    if obs_buf:
        path = _save_bc_shard(out_dir, shard_idx, obs_buf, act_buf, mask_buf, ret_buf if include_returns else None)
        paths.append(path)
    return paths


def behavior_clone(
        model: ActorCritic,
        dataset_paths: List[str],
        *,
        device: str,
        epochs: int = 3,
        batch_size: int = 512,
        lr: float = 3e-4,
) -> None:
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for ep in range(epochs):
        random.shuffle(dataset_paths)
        total_loss = 0.0
        total_steps = 0
        for path in dataset_paths:
            data = np.load(path)
            obs = data["obs"]
            act = data["act"]
            mask = data["mask"]

            idxs = np.arange(len(obs))
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), batch_size):
                batch_idx = idxs[start:start + batch_size]
                obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=device)
                act_t = torch.tensor(act[batch_idx], dtype=torch.long, device=device)
                mask_t = torch.tensor(mask[batch_idx], dtype=torch.bool, device=device)

                logits, _values = model(obs_t)
                loss = masked_cross_entropy(logits, mask_t, act_t)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += float(loss.item())
                total_steps += 1

        avg_loss = total_loss / max(total_steps, 1)
        print(f"[bc] epoch={ep+1}/{epochs} loss={avg_loss:.4f}")


def pretrain_value_head(
        model: ActorCritic,
        dataset_paths: List[str],
        *,
        device: str,
        epochs: int = 1,
        batch_size: int = 512,
        lr: float = 1e-4,
        freeze_shared: bool = True,
) -> None:
    model.train()
    if freeze_shared:
        for p in model.shared.parameters():
            p.requires_grad = False
        params = list(model.critic.parameters())
    else:
        params = list(model.shared.parameters()) + list(model.critic.parameters())
    optimizer = optim.Adam(params, lr=lr)

    for ep in range(epochs):
        random.shuffle(dataset_paths)
        total_loss = 0.0
        total_steps = 0
        for path in dataset_paths:
            data = np.load(path)
            if "ret" not in data:
                continue
            obs = data["obs"]
            ret = data["ret"]

            idxs = np.arange(len(obs))
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), batch_size):
                batch_idx = idxs[start:start + batch_size]
                obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=device)
                ret_t = torch.tensor(ret[batch_idx], dtype=torch.float32, device=device)

                _logits, values = model(obs_t)
                loss = nn.functional.mse_loss(values, ret_t)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()

                total_loss += float(loss.item())
                total_steps += 1

        avg_loss = total_loss / max(total_steps, 1)
        print(f"[bc_value] epoch={ep+1}/{epochs} loss={avg_loss:.4f}")

    if freeze_shared:
        for p in model.shared.parameters():
            p.requires_grad = True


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
        meld_mix: float = 0.0,
        meld_ramp: int = 50_000,
        dumb_start: float = 0.0,
        dumb_ramp: int = 0,
        eval_every_episodes: int = 10_000,
        eval_games_per_opponent: int = 1_000,
        gin_only_mix: float = 0.0,
        gin_only_ramp: int = 0,
        shape_scale_start: float = 1.0,
        shape_scale_end: float = 1.0,
        shape_scale_ramp: int = 0,
        gin_only_shape_boost: float = 1.0,
        bc_aux_coef_start: float = 0.0,
        bc_aux_coef_end: float = 0.0,
        bc_aux_coef_ramp: int = 0,
        kl_bc_coef_start: float = 0.0,
        kl_bc_coef_end: float = 0.0,
        kl_bc_coef_ramp: int = 0,
        kl_bc_target: float = 0.015,
        kl_bc_adaptive: bool = True,
        bc_gate_eps: float = 0.0,
        bc_gate_temp: float = 1.0,
        kl_bc_ref_ckpt: Optional[str] = None,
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

    model = ActorCritic(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden=ppo_cfg.model_hidden,
        layers=ppo_cfg.model_layers,
        value_head_layers=ppo_cfg.value_head_layers,
        value_head_hidden=ppo_cfg.value_head_hidden,
    ).to(ppo_cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=ppo_cfg.lr)

    # Load starting point (priority: explicit init_checkpoint, else resume from latest)
    if init_checkpoint:
        episode_counter = load_latest_model_allow_obs_expansion(init_checkpoint, model, optimizer, ppo_cfg.device)
    else:
        episode_counter = load_latest_model_allow_obs_expansion(ckpt_latest, model, optimizer, ppo_cfg.device)

    def load_self_play_model(path: str) -> Optional[ActorCritic]:
        if not path or not os.path.exists(path):
            return None
        try:
            sp_model = ActorCritic(
                obs_dim=OBS_DIM,
                n_actions=N_ACTIONS,
                hidden=ppo_cfg.model_hidden,
                layers=ppo_cfg.model_layers,
                value_head_layers=ppo_cfg.value_head_layers,
                value_head_hidden=ppo_cfg.value_head_hidden,
            ).to(ppo_cfg.device)
            ckpt = torch.load(path, map_location=ppo_cfg.device)
            filtered, _expanded = _filter_state_dict_for_model(ckpt.get("model_state_dict", {}), sp_model)
            if not filtered:
                return None
            sp_model.load_state_dict(filtered, strict=False)
            return sp_model
        except Exception:
            return None

    def load_self_play_pool(paths: List[str]) -> List[ActorCritic]:
        return [m for m in (load_self_play_model(p) for p in paths) if m is not None]


    snapshot_short_dir = ""
    snapshot_long_dir = os.path.join(exp_dir, "self_play_snapshots_long")
    snapshot_short_every = 1000
    snapshot_short_keep = 5
    snapshot_long_every = 50_000
    snapshot_long_keep = 5
    best_eval_path = os.path.join(exp_dir, f"{experiment_name}_best_eval.pt")
    best_eval_state_path = os.path.join(exp_dir, f"{experiment_name}_best_eval_state.json")
    self_play_refresh_every = 5000
    short_self_play_models: List[ActorCritic] = []
    long_self_play_models: List[ActorCritic] = []
    short_self_play_paths: List[str] = []
    long_self_play_paths: List[str] = []
    if init_checkpoint and os.path.exists(init_checkpoint):
        seeded = load_self_play_model(init_checkpoint)
        if seeded is not None:
            short_self_play_models = [seeded]

    best_eval_model = load_self_play_model(best_eval_path)
    best_eval_metric = None
    if best_eval_model is not None:
        try:
            import json
            with open(best_eval_state_path, "r", encoding="utf-8") as f:
                best_eval_metric = float(json.load(f).get("best_eval_metric"))
        except Exception:
            best_eval_metric = None

    def load_long_snapshot_pool() -> Tuple[List[str], List[ActorCritic]]:
        if not os.path.exists(snapshot_long_dir):
            return [], []
        paths = sorted(
            (os.path.join(snapshot_long_dir, name) for name in os.listdir(snapshot_long_dir) if name.endswith(".pt")),
            key=lambda p: os.path.getmtime(p),
        )
        return paths, load_self_play_pool(paths)

    def eval_model_against_snapshots(
            agent_model: ActorCritic,
            opponent_models: List[ActorCritic],
            *,
            games_per_opponent: int,
    ) -> float:
        if not opponent_models:
            return float("-inf")
        agent_model.eval()
        for om in opponent_models:
            om.eval()
        scores: List[float] = []
        seed_base = ppo_cfg.seed + 3_000_000 + episode_counter
        for i, opp_model in enumerate(opponent_models):
            print(f"[eval] vs snapshot {i + 1}/{len(opponent_models)} games={games_per_opponent}", flush=True)
            for g in range(games_per_opponent):
                seed = seed_base + (i * games_per_opponent) + g
                session_id, obs, legal = client.reset(seed=seed, include_private=obs_include_private)
                done = False
                ep_return_p0 = 0.0
                while not done:
                    to_act_before = int(obs.to_act)
                    if to_act_before == 0:
                        action = greedy_action_from_model(agent_model, obs, legal, ppo_cfg.device)
                    else:
                        action = greedy_action_from_model(opp_model, obs, legal, ppo_cfg.device)
                    next_obs, reward_raw, done, _, next_legal = client.step(
                        session_id=session_id,
                        action=action,
                        include_private=obs_include_private,
                    )
                    if done:
                        ep_return_p0 += p0_reward_from_step(
                            reward_cfg,
                            reward_from_server=reward_raw,
                            actor_to_act_before_step=to_act_before,
                        )
                    obs, legal = next_obs, next_legal
                scores.append(ep_return_p0)
        return float(np.mean(scores)) if scores else float("-inf")

    def eval_head_to_head(
            left_model: ActorCritic,
            right_model: ActorCritic,
            *,
            games: int,
    ) -> float:
        left_model.eval()
        right_model.eval()
        print(f"[eval] head-to-head games={games}", flush=True)
        scores: List[float] = []
        seed_base = ppo_cfg.seed + 4_000_000 + episode_counter
        for g in range(games):
            seed = seed_base + g
            session_id, obs, legal = client.reset(seed=seed, include_private=obs_include_private)
            done = False
            ep_return_p0 = 0.0
            while not done:
                to_act_before = int(obs.to_act)
                if to_act_before == 0:
                    action = greedy_action_from_model(left_model, obs, legal, ppo_cfg.device)
                else:
                    action = greedy_action_from_model(right_model, obs, legal, ppo_cfg.device)
                next_obs, reward_raw, done, _, next_legal = client.step(
                    session_id=session_id,
                    action=action,
                    include_private=obs_include_private,
                )
                if done:
                    ep_return_p0 += p0_reward_from_step(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                    )
                obs, legal = next_obs, next_legal
            scores.append(ep_return_p0)
        return float(np.mean(scores)) if scores else float("-inf")

    def eval_model_against_policy(
            agent_model: ActorCritic,
            opponent_policy,
            *,
            games: int,
    ) -> float:
        agent_model.eval()
        scores: List[float] = []
        seed_base = ppo_cfg.seed + 5_000_000 + episode_counter
        for g in range(games):
            seed = seed_base + g
            session_id, obs, legal = client.reset(seed=seed, include_private=obs_include_private)
            done = False
            ep_return_p0 = 0.0
            while not done:
                to_act_before = int(obs.to_act)
                if to_act_before == 0:
                    action = greedy_action_from_model(agent_model, obs, legal, ppo_cfg.device)
                else:
                    action = opponent_policy(obs, legal)
                next_obs, reward_raw, done, _, next_legal = client.step(
                    session_id=session_id,
                    action=action,
                    include_private=obs_include_private,
                )
                if done:
                    ep_return_p0 += p0_reward_from_step(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                    )
                obs, legal = next_obs, next_legal
            scores.append(ep_return_p0)
        return float(np.mean(scores)) if scores else float("-inf")

    target_episode = episode_counter + int(episodes_to_run)
    run_start_episode = episode_counter
    run_start_time = time.time()

    rollout: List[Transition] = []

    # rolling stats (last 50)
    ret_all = deque(maxlen=50)
    ret_dumb = deque(maxlen=50)
    ret_heur = deque(maxlen=50)
    ret_meld = deque(maxlen=50)
    ret_meld_shape = deque(maxlen=50)
    meld_win_rates = deque(maxlen=200)
    meld_gin_win_rates = deque(maxlen=200)
    meld_knock_win_rates = deque(maxlen=200)
    meld_score_p0 = deque(maxlen=200)
    meld_knock_attempts = deque(maxlen=200)
    meld_knock_undercuts = deque(maxlen=200)
    ret_dw = deque(maxlen=50)
    ret_terminal = deque(maxlen=50)
    ep_lens = deque(maxlen=50)
    win_rates = deque(maxlen=200)
    p0_win_rates = deque(maxlen=200)
    p0_gin_win_rates = deque(maxlen=200)
    p0_knock_win_rates = deque(maxlen=200)
    p0_knock_attempts = deque(maxlen=200)
    p0_knock_undercuts = deque(maxlen=200)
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
    diff_returns = deque(maxlen=500)
    phi_ema = None
    phi_melded_ema = None
    phi_num_melds_ema = None
    phi_pairs_ema = None
    phi_run2_ema = None
    phi_flex_ema = None
    phi_singleton_ema = None
    phi_ema_alpha = 0.1

    # ---- curriculum knobs ----
    P_GIN_ONLY = 0.0  # legacy placeholder

    def p_dumb_for_episode(t: int) -> float:
        start = max(0.0, min(dumb_start, 1.0))
        if dumb_ramp <= 0:
            return start
        return max(0.0, start * (1.0 - (t / float(dumb_ramp))))

    def p_meld_for_episode(t: int) -> float:
        target = max(0.0, min(meld_mix, 1.0))
        if meld_ramp <= 0:
            return target
        return target * min(1.0, t / float(meld_ramp))

    def p_gin_only_for_episode(t: int) -> float:
        start = max(0.0, min(gin_only_mix, 1.0))
        if gin_only_ramp <= 0:
            return start
        return max(0.0, start * (1.0 - (t / float(gin_only_ramp))))

    def shape_scale_for_episode(t: int) -> float:
        if shape_scale_ramp <= 0:
            return float(shape_scale_end)
        ramp_frac = min(1.0, t / float(shape_scale_ramp))
        return float(shape_scale_start + (shape_scale_end - shape_scale_start) * ramp_frac)

    def bc_aux_coef_for_episode(t: int) -> float:
        if bc_aux_coef_ramp <= 0:
            return float(bc_aux_coef_end)
        ramp_frac = min(1.0, t / float(bc_aux_coef_ramp))
        return float(bc_aux_coef_start + (bc_aux_coef_end - bc_aux_coef_start) * ramp_frac)

    def kl_bc_coef_for_episode(t: int) -> float:
        if kl_bc_coef_ramp <= 0:
            return float(kl_bc_coef_end)
        ramp_frac = min(1.0, t / float(kl_bc_coef_ramp))
        return float(kl_bc_coef_start + (kl_bc_coef_end - kl_bc_coef_start) * ramp_frac)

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


    best_metric, best_episode, update_counter = _load_best_metric(best_metric_path)
    if best_metric is None:
        best_metric = -float("inf")
    if best_episode is None:
        best_episode = 0
    if update_counter is None:
        update_counter = 0
    update_counter = int(update_counter)

    kl_ref_model = load_self_play_model(kl_bc_ref_ckpt) if kl_bc_ref_ckpt else None
    kl_bc_coef_now = kl_bc_coef_for_episode(episode_counter)

    while episode_counter < target_episode:
        episode_seed = ppo_cfg.seed + episode_counter + 1
        session_id, obs, legal = client.reset(seed=episode_seed, include_private=obs_include_private)

        # Opponent fixed per episode
        p_dumb = p_dumb_for_episode(episode_counter)
        use_dumb = random.random() < p_dumb
        p_meld = p_meld_for_episode(episode_counter)
        use_meld = (not use_dumb) and (random.random() < p_meld)
        if use_dumb:
            episode_opponent = "dumb"
        elif use_meld:
            episode_opponent = "meld"
        else:
            episode_opponent = "heur"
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
        p_gin_only = p_gin_only_for_episode(episode_counter)
        gin_only_episode = random.random() < p_gin_only
        shape_scale_now = shape_scale_for_episode(episode_counter)
        if gin_only_episode:
            shape_scale_now *= gin_only_shape_boost
        bc_aux_coef_now = bc_aux_coef_for_episode(episode_counter)
        if not kl_bc_adaptive:
            kl_bc_coef_now = kl_bc_coef_for_episode(episode_counter)

        def episode_opponent_policy(o: pb.Observation, la: List[pb.Action]) -> pb.Action:
            if use_self_play:
                if short_self_play_models or long_self_play_models:
                    use_short = True
                    if short_self_play_models and long_self_play_models:
                        use_short = random.random() < 0.8
                    pool = short_self_play_models if use_short else long_self_play_models
                    actor_model = random.choice(pool)
                    return greedy_action_from_model(actor_model, o, la, ppo_cfg.device)
            la2 = list(la)
            if use_dumb:
                return opponent_policy_dumb(o, la2)
            if use_meld:
                return pick_action_meld_hunter(o, la2)
            return opponent_fn(o, la2)

        last_p0_transition_index: Optional[int] = None
        ep_return_p0 = 0.0
        ep_meld = 0.0
        ep_dw = 0.0
        ep_terminal = 0.0
        ep_score_raw = None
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
        ep_p0_knock_attempts = 0
        ep_p0_knock_undercuts = 0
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
                bc_legal = _filter_legal_actions_for_opponent(legal, gin_only_episode=gin_only_episode)
                if not bc_legal:
                    bc_act_idx = -1
                else:
                    bc_action = pick_action_meld_hunter(obs, bc_legal)
                    bc_act_idx = action_to_index(bc_action)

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
                if reward_cfg.shape_mode == "meld":
                    delta_phi = phi_meld(hand_mask_after) - phi_meld(hand_mask_before)
                else:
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
                if done and reward_cfg.terminal_mode != "diff":
                    terminal_component = terminal_reward_from_outcome(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                        info=info,
                    )
                    terminal_reward_raw = reward_raw
                    terminal_actor = to_act_before
                    ep_score_raw = reward_raw
                    if _is_action_type(chosen_action, pb.KNOCK):
                        ep_p0_knock_attempts += 1
                        base_terminal = p0_reward_from_step(
                            reward_cfg,
                            reward_from_server=reward_raw,
                            actor_to_act_before_step=to_act_before,
                        )
                        if base_terminal < 0:
                            ep_p0_knock_undercuts += 1

                reward_p0 = (
                    (shape_scale_now * shape_reward)
                    + (reward_cfg.draw_penalty_scale * draw_penalty)
                    + (reward_cfg.terminal_scale * terminal_component)
                )
                ep_return_p0 += reward_p0
                ep_meld += shape_scale_now * shape_reward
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
                        bc_act=bc_act_idx,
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
                    if reward_cfg.terminal_mode != "diff":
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
                    ep_score_raw = reward_raw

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
                stats = ppo_update(
                    model,
                    optimizer,
                    batch,
                    adv,
                    rets,
                    ppo_cfg,
                    bc_coef=bc_aux_coef_now,
                    ref_model=kl_ref_model,
                    kl_bc_coef=kl_bc_coef_now,
                    bc_gate_eps=bc_gate_eps,
                    bc_gate_temp=bc_gate_temp,
                )
                if kl_bc_adaptive and kl_bc_coef_now > 0.0:
                    if stats["kl_bc_mean"] > 1.5 * kl_bc_target:
                        kl_bc_coef_now *= 1.5
                    elif stats["kl_bc_mean"] < 0.5 * kl_bc_target:
                        kl_bc_coef_now /= 1.5
                    kl_bc_coef_now = float(min(5.0, max(0.01, kl_bc_coef_now)))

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
                avg_terminal_score = _mean_last(score_returns, 200)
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
                    tb_writer.add_scalar("train/bc_loss", stats["bc_loss"], update_counter)
                    tb_writer.add_scalar("train/bc_ce", stats["bc_ce"], update_counter)
                    tb_writer.add_scalar("train/gate_mean", stats["gate_mean"], update_counter)
                    tb_writer.add_scalar("train/kl_bc_mean", stats["kl_bc_mean"], update_counter)
                    tb_writer.add_scalar("train/kl_bc_coef", kl_bc_coef_now, update_counter)
                    tb_writer.add_scalar("train/bc_aux_coef", bc_aux_coef_now, update_counter)
                    tb_writer.add_scalar("train/explained_var", stats["explained_var"], update_counter)
                    tb_writer.add_scalar("train/clip_frac", stats["clip_frac"], update_counter)
                    tb_writer.add_scalar("train/win_rate", win_rate, update_counter)
                    tb_writer.add_scalar("train/avg_terminal_score", avg_terminal_score, update_counter)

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
        elif episode_opponent == "meld":
            ret_meld.append(ep_return_p0)
        else:
            ret_heur.append(ep_return_p0)
        ret_meld_shape.append(ep_meld)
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
        p0_knock_attempts.append(ep_p0_knock_attempts)
        p0_knock_undercuts.append(ep_p0_knock_undercuts)
        phi_avg_long.append(phi_avg[-1])
        phi_ema = _ema_update(phi_ema, phi_avg[-1], phi_ema_alpha)
        phi_melded_ema = _ema_update(phi_melded_ema, phi_melded[-1], phi_ema_alpha)
        phi_num_melds_ema = _ema_update(phi_num_melds_ema, phi_num_melds[-1], phi_ema_alpha)
        phi_pairs_ema = _ema_update(phi_pairs_ema, phi_pairs[-1], phi_ema_alpha)
        phi_run2_ema = _ema_update(phi_run2_ema, phi_run2[-1], phi_ema_alpha)
        phi_flex_ema = _ema_update(phi_flex_ema, phi_flex[-1], phi_ema_alpha)
        phi_singleton_ema = _ema_update(phi_singleton_ema, phi_singleton[-1], phi_ema_alpha)

        base_terminal = p0_reward_from_step(reward_cfg, terminal_reward_raw, terminal_actor)
        terminal_metric = base_terminal
        if reward_cfg.terminal_mode == "diff":
            meld_score = _play_hand_score(
                client,
                seed=episode_seed,
                reward_cfg=reward_cfg,
                p0_policy=pick_action_meld_hunter,
                p1_policy=pick_action_meld_hunter,
                include_private=obs_include_private,
            )
            terminal_metric = float(
                np.clip(
                    base_terminal - meld_score,
                    -reward_cfg.terminal_clip_abs,
                    reward_cfg.terminal_clip_abs,
                )
            )
            if last_p0_transition_index is not None:
                scaled_terminal = reward_cfg.terminal_scale * terminal_metric
                rollout[last_p0_transition_index].reward += scaled_terminal
                rollout[last_p0_transition_index].done = True
                ep_return_p0 += scaled_terminal
                ep_terminal += scaled_terminal
        if ep_score_raw is None:
            ep_score_raw = terminal_reward_raw
        score_returns.append(terminal_metric)
        if reward_cfg.terminal_mode == "diff":
            diff_returns.append(terminal_metric)
        won = 1.0 if base_terminal > 0 else 0.0
        lost = 1.0 if base_terminal < 0 else 0.0
        win_rates.append(won)
        p0_win_rates.append(won)
        term_type = _infer_terminal_type_from_info(last_info)
        p0_gin_win_rates.append(1.0 if (won == 1.0 and term_type == "gin") else 0.0)
        p0_knock_win_rates.append(1.0 if (won == 1.0 and term_type == "knock") else 0.0)
        stock_rates.append(1.0 if "stock" in (last_info or "").lower() else 0.0)
        if episode_opponent == "meld":
            meld_win_rates.append(won)
            meld_gin_win_rates.append(1.0 if (won == 1.0 and term_type == "gin") else 0.0)
            meld_knock_win_rates.append(1.0 if (won == 1.0 and term_type == "knock") else 0.0)
            meld_score_p0.append(float(base_terminal))
            meld_knock_attempts.append(ep_p0_knock_attempts)
            meld_knock_undercuts.append(ep_p0_knock_undercuts)

        if tb_writer is not None:
            tb_writer.add_scalar("rolling/return50", _avg_last(ret_all), episode_counter)
            tb_writer.add_scalar("rolling/return200", _mean_last(ret_all, 200), episode_counter)
            tb_writer.add_scalar("rolling/return500", _mean_last(ret_all, 500), episode_counter)
            tb_writer.add_scalar("rolling/return50_vs_meld_hunter", _avg_last(ret_meld), episode_counter)
            tb_writer.add_scalar("rolling/return200_vs_meld_hunter", _mean_last(ret_meld, 200), episode_counter)
            tb_writer.add_scalar("rolling/score50_vs_meld_hunter", _mean_last(meld_score_p0, 50), episode_counter)
            tb_writer.add_scalar("rolling/score200_vs_meld_hunter", _mean_last(meld_score_p0, 200), episode_counter)
            tb_writer.add_scalar("rolling/shape50_phi_meld", _mean(ret_meld_shape), episode_counter)
            tb_writer.add_scalar("rolling/shape200_phi_meld", _mean_last(ret_meld_shape, 200), episode_counter)
            tb_writer.add_scalar("rolling/win200_vs_meld_hunter", _mean(meld_win_rates), episode_counter)
            tb_writer.add_scalar(
                "rolling/gin_win200_vs_meld_hunter",
                _ratio(sum(meld_gin_win_rates), sum(meld_win_rates)),
                episode_counter,
            )
            tb_writer.add_scalar(
                "rolling/knock_win200_vs_meld_hunter",
                _ratio(sum(meld_knock_win_rates), sum(meld_win_rates)),
                episode_counter,
            )
            tb_writer.add_scalar(
                "rolling/knock_undercut_rate200_vs_meld_hunter",
                _ratio(sum(meld_knock_undercuts), sum(meld_knock_attempts)),
                episode_counter,
            )
            tb_writer.add_scalar("rolling/score200", _mean_last(score_returns, 200), episode_counter)
            tb_writer.add_scalar("rolling/score500", _mean_last(score_returns, 500), episode_counter)
            if reward_cfg.terminal_mode == "diff":
                tb_writer.add_scalar("rolling/diff200_vs_meld_hunter", _mean_last(diff_returns, 200), episode_counter)
            tb_writer.add_scalar("rolling/phi50", _mean(phi_avg), episode_counter)
            tb_writer.add_scalar("rolling/phi200", _mean_last(phi_avg_long, 200), episode_counter)
            tb_writer.add_scalar("rolling/phi500", _mean_last(phi_avg_long, 500), episode_counter)
            tb_writer.add_scalar("rolling/win200", _mean(win_rates), episode_counter)
            tb_writer.add_scalar("rolling/p0_gin_win200", _ratio(sum(p0_gin_win_rates), sum(p0_win_rates)), episode_counter)
            tb_writer.add_scalar("rolling/p0_knock_win200", _ratio(sum(p0_knock_win_rates), sum(p0_win_rates)), episode_counter)
            tb_writer.add_scalar("rolling/len50", _mean(ep_lens), episode_counter)
            tb_writer.add_scalar("rolling/entropy50", _mean(entropies), episode_counter)
            tb_writer.add_scalar("rolling/entropy200", _mean_last(entropies, 200), episode_counter)
            tb_writer.add_scalar(
                "rolling/p0_knock_undercut_rate200",
                _ratio(sum(p0_knock_undercuts), sum(p0_knock_attempts)),
                episode_counter,
            )

        episode_counter += 1
        if self_play_mix > 0 and self_play_refresh_every > 0:
            if (episode_counter - run_start_episode) % self_play_refresh_every == 0:
                if os.path.exists(snapshot_long_dir):
                    long_self_play_paths = [
                        os.path.join(snapshot_long_dir, name)
                        for name in os.listdir(snapshot_long_dir)
                        if name.endswith(".pt")
                    ]
                    long_self_play_models = load_self_play_pool(long_self_play_paths)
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
                f"shape50={_mean(ret_meld_shape):.2f} pen50={_mean(ret_dw):.2f} term50={_mean(ret_terminal):.2f} "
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

        if self_play_mix > 0:
            if snapshot_short_every > 0 and (episode_counter - run_start_episode) % snapshot_short_every == 0:
                sp_model = ActorCritic(
                    obs_dim=OBS_DIM,
                    n_actions=N_ACTIONS,
                    hidden=ppo_cfg.model_hidden,
                    layers=ppo_cfg.model_layers,
                    value_head_layers=ppo_cfg.value_head_layers,
                    value_head_hidden=ppo_cfg.value_head_hidden,
                ).to(ppo_cfg.device)
                sp_model.load_state_dict(model.state_dict(), strict=False)
                short_self_play_models.append(sp_model)
                if len(short_self_play_models) > snapshot_short_keep:
                    short_self_play_models = short_self_play_models[-snapshot_short_keep:]
            if snapshot_long_every > 0 and (episode_counter - run_start_episode) % snapshot_long_every == 0:
                long_self_play_paths = _save_self_play_snapshot(
                    snapshot_long_dir,
                    model,
                    episode_counter,
                    keep=snapshot_long_keep,
                )
                long_self_play_models = load_self_play_pool(long_self_play_paths)

        if eval_every_episodes > 0 and (episode_counter - run_start_episode) % eval_every_episodes == 0:
            long_paths, long_models = load_long_snapshot_pool()
            if long_models:
                games = eval_games_per_opponent if eval_every_episodes >= 10_000 else 500
                curr_score = eval_model_against_snapshots(model, long_models, games_per_opponent=games)
                best_score = (
                    eval_model_against_snapshots(best_eval_model, long_models, games_per_opponent=games)
                    if best_eval_model is not None
                    else float("-inf")
                )
                curr_score_meld = None
                best_score_meld = None
                if meld_mix > 0:
                    curr_score_meld = eval_model_against_policy(model, pick_action_meld_hunter, games=games)
                    best_score_meld = (
                        eval_model_against_policy(best_eval_model, pick_action_meld_hunter, games=games)
                        if best_eval_model is not None
                        else float("-inf")
                    )
                if curr_score_meld is not None:
                    curr_score = ((1.0 - meld_mix) * curr_score) + (meld_mix * curr_score_meld)
                if best_score_meld is not None:
                    best_score = ((1.0 - meld_mix) * best_score) + (meld_mix * best_score_meld)
                h2h_score = (
                    eval_head_to_head(model, best_eval_model, games=games)
                    if best_eval_model is not None
                    else 0.0
                )
                if best_eval_metric is None:
                    best_eval_metric = best_score
                if curr_score > best_score and h2h_score >= 0.0:
                    best_eval_model = ActorCritic(
                        obs_dim=OBS_DIM,
                        n_actions=N_ACTIONS,
                        hidden=ppo_cfg.model_hidden,
                        layers=ppo_cfg.model_layers,
                        value_head_layers=ppo_cfg.value_head_layers,
                        value_head_hidden=ppo_cfg.value_head_hidden,
                    ).to(ppo_cfg.device)
                    best_eval_model.load_state_dict(model.state_dict(), strict=False)
                    torch.save({"model_state_dict": model.state_dict(), "episode": int(episode_counter)}, best_eval_path)
                    best_eval_metric = curr_score
                    try:
                        import json
                        with open(best_eval_state_path, "w", encoding="utf-8") as f:
                            json.dump(
                                {
                                    "best_eval_metric": float(best_eval_metric),
                                    "best_eval_episode": int(episode_counter),
                                    "eval_games_per_opponent": int(games),
                                    "eval_opponents": len(long_paths),
                                    "head_to_head_score": float(h2h_score),
                                    "meld_mix": float(meld_mix),
                                    "meld_eval_score": float(curr_score_meld) if curr_score_meld is not None else None,
                                },
                                f,
                                indent=2,
                                sort_keys=True,
                            )
                    except Exception:
                        pass

    if rollout:
        model.train()
        adv, rets = compute_gae(rollout, gamma=ppo_cfg.gamma, lam=ppo_cfg.gae_lambda)
        stats = ppo_update(
            model,
            optimizer,
            rollout,
            adv,
            rets,
            ppo_cfg,
            bc_coef=bc_aux_coef_now,
            ref_model=kl_ref_model,
            kl_bc_coef=kl_bc_coef_now,
            bc_gate_eps=bc_gate_eps,
            bc_gate_temp=bc_gate_temp,
        )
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
        self_play_pool_dir: Optional[str] = None,
        eval_debug: bool = False,
        agent_type: str = "ppo",
        pimc_top_n: int = 8,
        pimc_determinization_m: int = 16,
        pimc_rollout_policy: str = "meld_hunter",
        pimc_force_include_meld_hunter_action: bool = True,
        pimc_include_random_action: bool = False,
        pimc_reward_mode: str = "fixed_outcome",
        pimc_max_rollout_steps: int = 200,
        pimc_seed: int = 0,
        pimc_force_include_knock: bool = False,
        pimc_force_include_gin: bool = False,
        pimc_knock_max_deadwood: int = -1,
        pimc_save_dataset: bool = False,
        pimc_dataset_dir: Optional[str] = None,
        pimc_shard_size: int = 100_000,
        eval_interim_every: int = 25,
        compile_model: bool = False,
) -> None:
    client = GinClient(grpc_target)
    model = ActorCritic(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
        hidden=ppo_cfg.model_hidden,
        layers=ppo_cfg.model_layers,
        value_head_layers=ppo_cfg.value_head_layers,
        value_head_hidden=ppo_cfg.value_head_hidden,
    ).to(ppo_cfg.device)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=ppo_cfg.device)
    filtered, expanded_obs = _filter_state_dict_for_model(ckpt.get("model_state_dict", {}), model)
    if not filtered:
        raise RuntimeError(f"Checkpoint incompatible with current model: {checkpoint_path}")
    model.load_state_dict(filtered, strict=False)
    if compile_model:
        try:
            model = torch.compile(model)
            print("[eval] compiled model")
        except Exception as exc:  # pragma: no cover - compile is optional
            print(f"[eval] torch.compile unavailable, continuing uncompiled: {exc}")
    print(
        f"[eval] {checkpoint_path}: "
        f"{_summarize_state_dict_filter(ckpt.get('model_state_dict', {}), model, filtered, expanded_obs=expanded_obs)}"
    )

    opp_name = opponent_name.lower()
    opp_fn = None
    opp_models: List[ActorCritic] = []
    if self_play_pool_dir:
        if not os.path.exists(self_play_pool_dir):
            raise FileNotFoundError(f"Self-play pool dir not found: {self_play_pool_dir}")
        pool_paths = sorted(
            (
                os.path.join(self_play_pool_dir, name)
                for name in os.listdir(self_play_pool_dir)
                if name.endswith(".pt")
            ),
            key=lambda p: os.path.getmtime(p),
        )
        if not pool_paths:
            raise ValueError(f"No snapshot .pt files found in {self_play_pool_dir}")
        for path in pool_paths:
            sp_model = ActorCritic(
                obs_dim=OBS_DIM,
                n_actions=N_ACTIONS,
                hidden=ppo_cfg.model_hidden,
                layers=ppo_cfg.model_layers,
                value_head_layers=ppo_cfg.value_head_layers,
                value_head_hidden=ppo_cfg.value_head_hidden,
            ).to(ppo_cfg.device)
            ckpt_sp = torch.load(path, map_location=ppo_cfg.device)
            sp_model.load_state_dict(ckpt_sp.get("model_state_dict", {}), strict=False)
            opp_models.append(sp_model)
        opp_name = "self_play_pool"
    elif opp_name == "dumb":
        opp_fn = opponent_policy_dumb
        opp_name = "dumb"
    elif opp_name in ("heur", "heuristic"):
        opp_fn = pick_action_heuristic
        opp_name = "heur"
    elif opp_name in ("meld", "meld_hunter", "trap"):
        opp_fn = pick_action_meld_hunter
        opp_name = "meld_hunter"
    else:
        raise ValueError("eval_opponent must be 'dumb' or 'heur', or use --eval_self_play_pool")

    scores: List[float] = []
    endings: Dict[str, int] = {}
    p0_wins = 0
    p1_wins = 0
    ties = 0
    gin_p0 = 0
    knock_p0 = 0
    gin_p1 = 0
    knock_p1 = 0
    p0_knock_attempts = 0
    p0_knock_undercuts = 0
    p1_knock_attempts = 0
    p1_knock_undercuts = 0
    undercut_reason_count = 0
    leak_deadwood_count = 0
    leak_hand_count = 0
    stock_empty = 0
    unknown_end = 0
    draw_stock_total = 0
    draw_discard_total = 0
    p0_draw_stock = 0
    p0_draw_discard = 0
    p1_draw_stock = 0
    p1_draw_discard = 0

    def fmt_action(a: pb.Action) -> str:
        t = int(a.type)
        if t == int(pb.DRAW_STOCK):
            return "DRAW_STOCK"
        if t == int(pb.DRAW_DISCARD):
            return "DRAW_DISCARD"
        if t == int(pb.DISCARD):
            return f"DISCARD({int(a.card_id)})"
        if t == int(pb.KNOCK):
            return f"KNOCK({int(a.card_id)})"
        if t == int(pb.GIN):
            return f"GIN({int(a.card_id)})"
        return f"UNKNOWN({t})"

    def card_id_to_str(card_id: int) -> str:
        if card_id is None or int(card_id) < 0:
            return "?"
        cid = int(card_id)
        rank_idx = cid % 13
        suit_idx = cid // 13
        ranks = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K"]
        suits = ["C", "D", "H", "S"]
        if suit_idx < 0 or suit_idx >= len(suits):
            return "?"
        return ranks[rank_idx] + suits[suit_idx]

    def fmt_action_with_card(a: pb.Action) -> str:
        t = int(a.type)
        if t == int(pb.DRAW_STOCK):
            return "DRAW_STOCK"
        if t == int(pb.DRAW_DISCARD):
            return "DRAW_DISCARD"
        if t == int(pb.DISCARD):
            return f"DISCARD({card_id_to_str(int(a.card_id))})"
        if t == int(pb.KNOCK):
            return f"KNOCK({card_id_to_str(int(a.card_id))})"
        if t == int(pb.GIN):
            return f"GIN({card_id_to_str(int(a.card_id))})"
        return f"UNKNOWN({t})"

    def fmt_hand(obs_msg: pb.Observation, actor: str) -> str:
        if actor == "P0":
            cards = list(obs_msg.hand_p0)
        else:
            cards = list(obs_msg.hand_p1)
        if not cards:
            return "[hidden]"
        return " ".join(card_id_to_str(cid) for cid in cards)

    if agent_type == "pimc" and not include_private:
        print("[pimc] enabling include_private for PIMC")
        include_private = True

    from gin_bot.agents.pimc_agent import GrpcGameInterface, PIMCAgent, fixed_outcome_reward

    pimc_agent = None
    if agent_type == "pimc":
        pimc_agent = PIMCAgent(
            ppo_model=model,
            device=ppo_cfg.device,
            player_id=0,
            top_n=pimc_top_n,
            determinization_m=pimc_determinization_m,
            rollout_policy=pimc_rollout_policy,
            force_include_mh=bool(pimc_force_include_meld_hunter_action),
            include_random_action=bool(pimc_include_random_action),
            reward_mode=pimc_reward_mode,
            max_rollout_steps=pimc_max_rollout_steps,
            seed=pimc_seed if pimc_seed != 0 else None,
            bc_model=model,
            debug=bool(eval_debug),
            force_include_knock=bool(pimc_force_include_knock),
            force_include_gin=bool(pimc_force_include_gin),
            knock_max_deadwood=int(pimc_knock_max_deadwood),
        )

    pimc_obs_buf: List[np.ndarray] = []
    pimc_act_buf: List[int] = []
    pimc_mask_buf: List[np.ndarray] = []
    pimc_score_buf: List[float] = []
    pimc_fixed_buf: List[float] = []
    pimc_q_actions_buf: List[np.ndarray] = []
    pimc_q_values_buf: List[np.ndarray] = []
    pimc_q_counts_buf: List[int] = []
    pimc_shard_idx = 0
    dataset_dir = pimc_dataset_dir
    if pimc_save_dataset:
        if not dataset_dir:
            raise ValueError("pimc_dataset_dir required when pimc_save_dataset is enabled.")
        _ensure_dir(dataset_dir)
        existing = [
            name for name in os.listdir(dataset_dir)
            if name.startswith("pimc_shard_") and name.endswith(".npz")
        ]
        if existing:
            existing_ids = []
            for name in existing:
                stem = name[len("pimc_shard_"):-len(".npz")]
                if stem.isdigit():
                    existing_ids.append(int(stem))
            if existing_ids:
                pimc_shard_idx = max(existing_ids) + 1

    for i in range(games):
        seed = ppo_cfg.seed + 1_000_000 + i
        session_id, obs, legal = client.reset(seed=seed, include_private=include_private)
        pimc_game = None
        if pimc_agent is not None:
            pimc_game = GrpcGameInterface(client, session_id, include_private=True)

        done = False
        ep_return_p0 = 0.0
        last_info = ""
        step_idx = 0
        terminal_reward_raw = 0.0
        terminal_actor = 0
        ep_obs: List[np.ndarray] = []
        ep_act: List[int] = []
        ep_mask: List[np.ndarray] = []
        ep_q_actions: List[np.ndarray] = []
        ep_q_values: List[np.ndarray] = []
        ep_q_counts: List[int] = []

        while not done:
            to_act_before = int(obs.to_act)
            if not include_private:
                if to_act_before == 0:
                    if int(getattr(obs, "deadwood_p1", -1)) != -1:
                        leak_deadwood_count += 1
                    if len(list(obs.hand_p1)) > 0:
                        leak_hand_count += 1
                else:
                    if int(getattr(obs, "deadwood_p0", -1)) != -1:
                        leak_deadwood_count += 1
                    if len(list(obs.hand_p0)) > 0:
                        leak_hand_count += 1

            if to_act_before == 0:
                if pimc_agent is not None and pimc_game is not None:
                    chosen_action = pimc_agent.select_action(obs, legal, pimc_game)
                else:
                    obs_vec = encode_obs_for_actor(obs)
                    act_idx = greedy_action(model, obs_vec, legal, ppo_cfg.device)
                    chosen_action = index_to_action(act_idx)
                if pimc_save_dataset and pimc_agent is not None:
                    obs_vec = encode_obs_for_actor(obs)
                    mask_np = legal_mask_from_actions(legal, gin_only_episode=False)
                    ep_obs.append(obs_vec)
                    ep_act.append(action_to_index(chosen_action))
                    ep_mask.append(mask_np)
                if int(chosen_action.type) == int(pb.DRAW_STOCK):
                    draw_stock_total += 1
                    p0_draw_stock += 1
                elif int(chosen_action.type) == int(pb.DRAW_DISCARD):
                    draw_discard_total += 1
                    p0_draw_discard += 1
                if eval_debug:
                    actor = "P0"
                    print(
                        f"[eval step] game={i+1} step={step_idx} actor={actor} "
                        f"phase={int(obs.phase)} action={fmt_action_with_card(chosen_action)} "
                        f"stock={int(obs.stock_count)} discard_top={card_id_to_str(int(obs.discard_top))} "
                        f"discard_count={int(obs.discard_count)} hand={fmt_hand(obs, actor)}"
                    )
                    if int(chosen_action.type) in (int(pb.KNOCK), int(pb.GIN)):
                        print(
                            f"[eval step] {actor} deadwood_p0={int(getattr(obs, 'deadwood_p0', -1))} "
                            f"deadwood_p1={int(getattr(obs, 'deadwood_p1', -1))}"
                        )

                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=chosen_action,
                    include_private=include_private,
                )
                if eval_debug and int(chosen_action.type) in (int(pb.KNOCK), int(pb.GIN)):
                    print(
                        f"[eval step] {actor} post_end deadwood_p0={int(getattr(next_obs, 'deadwood_p0', -1))} "
                        f"deadwood_p1={int(getattr(next_obs, 'deadwood_p1', -1))}"
                    )
                last_info = info
                if done:
                    step_reward = p0_reward_from_step(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                    )
                    ep_return_p0 += step_reward
                    terminal_reward_raw = reward_raw
                    terminal_actor = to_act_before
                    if int(chosen_action.type) == int(pb.KNOCK):
                        p0_knock_attempts += 1
                        if step_reward < 0:
                            p0_knock_undercuts += 1
                obs, legal = next_obs, next_legal
            else:
                if opp_models:
                    opp_model = random.choice(opp_models)
                    opp_action = greedy_action_from_model(opp_model, obs, legal, ppo_cfg.device)
                else:
                    opp_action = opp_fn(obs, legal)
                if int(opp_action.type) == int(pb.DRAW_STOCK):
                    draw_stock_total += 1
                    p1_draw_stock += 1
                elif int(opp_action.type) == int(pb.DRAW_DISCARD):
                    draw_discard_total += 1
                    p1_draw_discard += 1
                if eval_debug:
                    actor = "P1"
                    print(
                        f"[eval step] game={i+1} step={step_idx} actor={actor} "
                        f"phase={int(obs.phase)} action={fmt_action_with_card(opp_action)} "
                        f"stock={int(obs.stock_count)} discard_top={card_id_to_str(int(obs.discard_top))} "
                        f"discard_count={int(obs.discard_count)} hand={fmt_hand(obs, actor)}"
                    )
                    if int(opp_action.type) in (int(pb.KNOCK), int(pb.GIN)):
                        print(
                            f"[eval step] {actor} deadwood_p0={int(getattr(obs, 'deadwood_p0', -1))} "
                            f"deadwood_p1={int(getattr(obs, 'deadwood_p1', -1))}"
                        )
                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=opp_action,
                    include_private=include_private,
                )
                if eval_debug and int(opp_action.type) in (int(pb.KNOCK), int(pb.GIN)):
                    print(
                        f"[eval step] {actor} post_end deadwood_p0={int(getattr(next_obs, 'deadwood_p0', -1))} "
                        f"deadwood_p1={int(getattr(next_obs, 'deadwood_p1', -1))}"
                    )
                last_info = info
                if done:
                    step_reward = p0_reward_from_step(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                    )
                    ep_return_p0 += step_reward
                    terminal_reward_raw = reward_raw
                    terminal_actor = to_act_before
                    if int(opp_action.type) == int(pb.KNOCK):
                        p1_knock_attempts += 1
                        if step_reward > 0:
                            p1_knock_undercuts += 1
                obs, legal = next_obs, next_legal
            step_idx += 1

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
            if "undercut" in term:
                undercut_reason_count += 1
        elif "stock" in term:
            stock_empty += 1
        else:
            unknown_end += 1

        print(f"[eval] game={i+1}/{games} opp={opp_name} score={ep_return_p0:.2f} info={last_info}")
        if eval_interim_every > 0 and (i + 1) % eval_interim_every == 0:
            total = i + 1
            p0_win_rate = p0_wins / total
            p1_win_rate = p1_wins / total
            p0_win_total = max(p0_wins, 1)
            p0_gin_rate = (gin_p0 / p0_win_total) * 100.0
            p0_knock_rate = (knock_p0 / p0_win_total) * 100.0
            undercut_rate = (p0_knock_undercuts / max(p0_knock_attempts, 1)) * 100.0
            print(
                f"[eval interim] games={total} mean={float(np.mean(scores)):.2f} "
                f"p0_win%={p0_win_rate*100:.1f} p1_win%={p1_win_rate*100:.1f} ties={ties} "
                f"p0_gin%={p0_gin_rate:.1f} p0_knock%={p0_knock_rate:.1f} "
                f"p0_undercut%={undercut_rate:.1f}"
            )

        if pimc_save_dataset and pimc_agent is not None and ep_obs:
            score_val = p0_reward_from_step(reward_cfg, terminal_reward_raw, terminal_actor)
            fixed_val = fixed_outcome_reward(last_info, terminal_reward_raw, 0)
            pimc_obs_buf.extend(ep_obs)
            pimc_act_buf.extend(ep_act)
            pimc_mask_buf.extend(ep_mask)
            pimc_score_buf.extend([score_val] * len(ep_obs))
            pimc_fixed_buf.extend([fixed_val] * len(ep_obs))
            if len(pimc_obs_buf) >= pimc_shard_size:
                _save_pimc_shard(
                    dataset_dir,
                    pimc_shard_idx,
                    pimc_obs_buf,
                    pimc_act_buf,
                    pimc_mask_buf,
                    pimc_score_buf,
                    pimc_fixed_buf,
                    None,
                )
                pimc_obs_buf = []
                pimc_act_buf = []
                pimc_mask_buf = []
                pimc_score_buf = []
                pimc_fixed_buf = []
                pimc_shard_idx += 1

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
        f"[eval undercuts] p0={p0_knock_undercuts}/{p0_knock_attempts} "
        f"({(p0_knock_undercuts / max(p0_knock_attempts, 1))*100:.1f}%) "
        f"p1={p1_knock_undercuts}/{p1_knock_attempts} "
        f"({(p1_knock_undercuts / max(p1_knock_attempts, 1))*100:.1f}%)"
    )
    print(
        f"[eval undercuts] terminal_reason_count={undercut_reason_count}"
    )
    if not include_private:
        print(
            f"[eval leaks] deadwood_leaks={leak_deadwood_count} hand_leaks={leak_hand_count}"
        )
    print(
        f"[eval ends] stock_empty={stock_empty} unknown={unknown_end}"
    )
    print(
        f"[eval draws] total_stock={draw_stock_total} total_discard={draw_discard_total} "
        f"p0_draw_stock={p0_draw_stock} p0_draw_discard={p0_draw_discard} "
        f"p1_draw_stock={p1_draw_stock} p1_draw_discard={p1_draw_discard}"
    )
    for k, v in sorted(endings.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        print(f"[eval ending] count={v} info={k}")

    if pimc_save_dataset and pimc_obs_buf:
        _save_pimc_shard(
            dataset_dir,
            pimc_shard_idx,
            pimc_obs_buf,
            pimc_act_buf,
            pimc_mask_buf,
            pimc_score_buf,
            pimc_fixed_buf,
            None,
        )
        print(f"[pimc] saved dataset shards to {dataset_dir}")


def run_eval_openspiel(
        games: int,
        ppo_cfg: PPOConfig,
        checkpoint_path: str,
        opponent_name: str,
        agent_type: str,
        pimc_top_n: int,
        pimc_determinization_m: int,
        pimc_rollout_policy: str,
        pimc_rollout_policy_self: str,
        pimc_rollout_policy_opp: str,
        pimc_reward_mode: str,
        pimc_max_rollout_steps: int,
        pimc_seed: int,
        pimc_force_include_gin: bool,
        pimc_knock_max_deadwood: int,
        pimc_leaf_depth: int,
        pimc_leaf_value: str,
        pimc_leaf_rollout_prob: float,
        pimc_branch_depth: int,
        pimc_branch_top_n: int,
        eval_interim_every: int,
        pimc_save_dataset: bool,
        pimc_dataset_dir: Optional[str],
        pimc_shard_size: int,
        pimc_save_q_values: bool,
        pimc_save_obs_644: bool,
        pimc_save_opp_hand: bool,
        eval_obs_key: str,
        eval_action_space: str,
        openspiel_mcts_sims: int,
        openspiel_mcts_rollouts: int,
        openspiel_mcts_uct_c: float,
        openspiel_mcts_seed: int,
        openspiel_mcts_max_memory_mb: int,
        openspiel_ismcts_sims: int,
        openspiel_ismcts_rollouts: int,
        openspiel_ismcts_uct_c: float,
        openspiel_ismcts_seed: int,
        openspiel_ismcts_max_world_samples: int,
        pimc_belief_checkpoint: Optional[str],
        pimc_belief_model_hidden: int,
        pimc_belief_model_layers: int,
        pimc_belief_head_hidden: int,
        pimc_belief_head_layers: int,
        pimc_belief_resample_factor: int,
        pimc_belief_temperature: float,
        compile_model: bool,
        eval_debug: bool = False,
) -> None:
    from gin_bot.envs.openspiel_env import (
        OpenSpielGinRummyEnv,
        build_model_obs,
        meld_hunter_action_from_openspiel,
        legal_mask_from_openspiel,
        model_action_to_openspiel_with_pass,
    )
    from gin_bot.agents.openspiel_pimc_agent import OpenSpielPIMCAgent

    obs_dim = OBS_DIM if eval_obs_key == "obs" else 644
    n_actions = N_ACTIONS if eval_action_space == "ours" else 56
    model = ActorCritic(
        obs_dim=obs_dim,
        n_actions=n_actions,
        hidden=ppo_cfg.model_hidden,
        layers=ppo_cfg.model_layers,
        value_head_layers=ppo_cfg.value_head_layers,
        value_head_hidden=ppo_cfg.value_head_hidden,
    ).to(ppo_cfg.device)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=ppo_cfg.device)
    filtered, _ = _filter_state_dict_for_model(ckpt.get("model_state_dict", {}), model)
    if not filtered:
        raise RuntimeError(f"Checkpoint incompatible with current model: {checkpoint_path}")
    model.load_state_dict(filtered, strict=False)
    if compile_model:
        try:
            model = torch.compile(model)
            print("[eval] compiled model")
        except Exception as exc:  # pragma: no cover - compile is optional
            print(f"[eval] torch.compile unavailable, continuing uncompiled: {exc}")

    env = OpenSpielGinRummyEnv()
    belief_model = None
    if pimc_belief_checkpoint:
        from gin_bot.train_belief_head import BeliefHead, BeliefWithShared
        belief_base = ActorCritic(
            obs_dim=644,
            n_actions=56,
            hidden=pimc_belief_model_hidden,
            layers=pimc_belief_model_layers,
        ).to(ppo_cfg.device)
        belief_head = BeliefHead(
            in_dim=pimc_belief_model_hidden,
            hidden=pimc_belief_head_hidden,
            layers=pimc_belief_head_layers,
        ).to(ppo_cfg.device)
        belief_model = BeliefWithShared(belief_base.shared, belief_head).to(ppo_cfg.device)
        ckpt = torch.load(pimc_belief_checkpoint, map_location=ppo_cfg.device)
        belief_model.load_state_dict(ckpt.get("model_state_dict", {}), strict=False)
        belief_model.eval()
    mcts_bot = None
    ismcts_bot = None
    pimc_agent = None
    pimc_agent_opp = None
    if agent_type == "pimc":
        rollout_policy = pimc_rollout_policy
        pimc_agent = OpenSpielPIMCAgent(
            model,
            device=ppo_cfg.device,
            game=env.game,
            player_id=0,
            top_n=pimc_top_n,
            determinization_m=pimc_determinization_m,
            rollout_policy=rollout_policy,
            rollout_policy_self=pimc_rollout_policy_self or rollout_policy,
            rollout_policy_opp=pimc_rollout_policy_opp or rollout_policy,
            reward_mode=pimc_reward_mode,
            max_rollout_steps=pimc_max_rollout_steps,
            seed=pimc_seed if pimc_seed != 0 else None,
            bc_model=model,
            debug=False,
            force_include_gin=pimc_force_include_gin,
            knock_max_deadwood=pimc_knock_max_deadwood,
            obs_key=eval_obs_key,
            action_space=eval_action_space,
            mcts_sims=openspiel_mcts_sims,
            mcts_rollouts=openspiel_mcts_rollouts,
            mcts_uct_c=openspiel_mcts_uct_c,
            mcts_seed=openspiel_mcts_seed,
            mcts_max_memory_mb=openspiel_mcts_max_memory_mb,
            ismcts_sims=openspiel_ismcts_sims,
            ismcts_rollouts=openspiel_ismcts_rollouts,
            ismcts_uct_c=openspiel_ismcts_uct_c,
            ismcts_seed=openspiel_ismcts_seed,
            ismcts_max_world_samples=openspiel_ismcts_max_world_samples,
            leaf_depth=pimc_leaf_depth,
            leaf_value=pimc_leaf_value,
            leaf_rollout_prob=pimc_leaf_rollout_prob,
            branch_depth=pimc_branch_depth,
            branch_top_n=pimc_branch_top_n,
            belief_model=belief_model,
            belief_resample_factor=pimc_belief_resample_factor,
            belief_temperature=pimc_belief_temperature,
        )
        if str(opponent_name).lower() in ("self", "pimc"):
            pimc_agent_opp = OpenSpielPIMCAgent(
                model,
                device=ppo_cfg.device,
                game=env.game,
                player_id=1,
                top_n=pimc_top_n,
                determinization_m=pimc_determinization_m,
                rollout_policy=rollout_policy,
                rollout_policy_self=pimc_rollout_policy_self or rollout_policy,
                rollout_policy_opp=pimc_rollout_policy_opp or rollout_policy,
                reward_mode=pimc_reward_mode,
                max_rollout_steps=pimc_max_rollout_steps,
                seed=(pimc_seed + 17) if pimc_seed != 0 else None,
                bc_model=model,
                debug=False,
                force_include_gin=pimc_force_include_gin,
                knock_max_deadwood=pimc_knock_max_deadwood,
                obs_key=eval_obs_key,
                action_space=eval_action_space,
                mcts_sims=openspiel_mcts_sims,
                mcts_rollouts=openspiel_mcts_rollouts,
                mcts_uct_c=openspiel_mcts_uct_c,
                mcts_seed=openspiel_mcts_seed,
                mcts_max_memory_mb=openspiel_mcts_max_memory_mb,
                ismcts_sims=openspiel_ismcts_sims,
                ismcts_rollouts=openspiel_ismcts_rollouts,
                ismcts_uct_c=openspiel_ismcts_uct_c,
                ismcts_seed=openspiel_ismcts_seed,
                ismcts_max_world_samples=openspiel_ismcts_max_world_samples,
                leaf_depth=pimc_leaf_depth,
                leaf_value=pimc_leaf_value,
                leaf_rollout_prob=pimc_leaf_rollout_prob,
                branch_depth=pimc_branch_depth,
                branch_top_n=pimc_branch_top_n,
                belief_model=belief_model,
                belief_resample_factor=pimc_belief_resample_factor,
                belief_temperature=pimc_belief_temperature,
            )
    if str(opponent_name).lower() == "mcts":
        import pyspiel  # type: ignore
        evaluator = pyspiel.RandomRolloutEvaluator(int(openspiel_mcts_rollouts), int(openspiel_mcts_seed))
        mcts_bot = pyspiel.MCTSBot(
            env.game,
            evaluator,
            float(openspiel_mcts_uct_c),
            int(openspiel_mcts_sims),
            int(openspiel_mcts_max_memory_mb),
            False,
            int(openspiel_mcts_seed),
            False,
            pyspiel.ChildSelectionPolicy.UCT,
        )
    if str(opponent_name).lower() == "ismcts":
        import pyspiel  # type: ignore
        evaluator = pyspiel.RandomRolloutEvaluator(int(openspiel_ismcts_rollouts), int(openspiel_ismcts_seed))
        ismcts_bot = pyspiel.ISMCTSBot(
            int(openspiel_ismcts_seed),
            evaluator,
            float(openspiel_ismcts_uct_c),
            int(openspiel_ismcts_sims),
            int(openspiel_ismcts_max_world_samples),
            pyspiel.ISMCTSFinalPolicyType.NORMALIZED_VISIT_COUNT,
            False,
            False,
        )
    if pimc_save_q_values and not pimc_save_dataset:
        raise ValueError("pimc_save_q_values requires pimc_save_dataset.")
    if pimc_save_q_values and pimc_agent is None:
        raise ValueError("pimc_save_q_values requires agent_type=pimc.")
    if pimc_save_opp_hand and not pimc_save_dataset:
        raise ValueError("pimc_save_opp_hand requires pimc_save_dataset.")
    scores: List[float] = []
    pimc_obs_buf: List[np.ndarray] = []
    pimc_act_buf: List[int] = []
    pimc_mask_buf: List[np.ndarray] = []
    pimc_score_buf: List[float] = []
    pimc_fixed_buf: List[float] = []
    pimc_q_actions_buf: List[np.ndarray] = []
    pimc_q_values_buf: List[np.ndarray] = []
    pimc_q_counts_buf: List[int] = []
    pimc_obs_644_buf: List[np.ndarray] = []
    pimc_opp_hand_buf: List[np.ndarray] = []
    pimc_shard_idx = 0
    dataset_dir = pimc_dataset_dir
    if pimc_save_dataset:
        if not dataset_dir:
            raise ValueError("pimc_dataset_dir required when pimc_save_dataset is enabled.")
        os.makedirs(dataset_dir, exist_ok=True)
        existing = [
            name for name in os.listdir(dataset_dir)
            if name.startswith("pimc_shard_") and name.endswith(".npz")
        ]
        if existing:
            existing_ids = []
            for name in existing:
                stem = name[len("pimc_shard_"):-len(".npz")]
                if stem.isdigit():
                    existing_ids.append(int(stem))
            if existing_ids:
                pimc_shard_idx = max(existing_ids) + 1
    p0_wins = 0
    p1_wins = 0
    ties = 0

    for i in range(games):
        env.reset(seed=ppo_cfg.seed + 1_000_000 + i)
        ep_obs: List[np.ndarray] = []
        ep_act: List[int] = []
        ep_mask: List[np.ndarray] = []
        ep_q_actions: List[np.ndarray] = []
        ep_q_values: List[np.ndarray] = []
        ep_q_counts: List[int] = []
        ep_obs_644: List[np.ndarray] = []
        ep_opp_hand: List[np.ndarray] = []
        while not env.is_terminal():
            if env.state.current_player() != 0:
                legal = env.legal_actions()
                if pimc_agent_opp is not None:
                    action, _act_idx, _cand_idxs, _cand_vals = pimc_agent_opp.select_action(env, 1)
                    env.step(action)
                elif mcts_bot is not None:
                    action = int(mcts_bot.step(env.state.clone()))
                    env.step(action)
                elif ismcts_bot is not None:
                    action = int(ismcts_bot.step(env.state.clone()))
                    env.step(action)
                elif str(opponent_name).lower() in ("self", "pimc", "bc"):
                    if eval_obs_key == "obs_644":
                        obs_vec = np.array(env.state.observation_tensor(1), dtype=np.float32)
                    else:
                        obs_vec = build_model_obs(env, 1)
                    obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=ppo_cfg.device).unsqueeze(0)
                    with torch.no_grad():
                        logits, _ = model(obs_t.to(ppo_cfg.device))
                    logits = logits.squeeze(0)
                    if eval_action_space == "openspiel":
                        mask = np.zeros(56, dtype=np.bool_)
                        for a in legal:
                            if 0 <= a <= 55:
                                mask[a] = True
                    else:
                        mask = legal_mask_from_openspiel(legal)
                    if not mask.any():
                        env.step(random.choice(legal))
                    else:
                        mask_t = torch.tensor(mask, dtype=torch.bool, device=ppo_cfg.device)
                        neg_inf = torch.finfo(logits.dtype).min
                        masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=ppo_cfg.device, dtype=logits.dtype))
                        act_idx = int(torch.argmax(masked_logits).item())
                        if eval_action_space == "openspiel":
                            action = act_idx if act_idx in legal else random.choice(legal)
                        else:
                            action = model_action_to_openspiel_with_pass(act_idx, legal)
                        env.step(action)
                elif str(opponent_name).lower() in ("meld", "meld_hunter"):
                    if env.state.current_player() == 0:
                        opp_discards = env.discards_p1
                        opp_pickups = env.pickups_p1
                    else:
                        opp_discards = env.discards_p0
                        opp_pickups = env.pickups_p0
                    action = meld_hunter_action_from_openspiel(
                        env.state,
                        env.state.current_player(),
                        legal,
                        opp_discards,
                        opp_pickups,
                        env.turn_count,
                        env.draw_count,
                    )
                    env.step(action)
                else:
                    env.step(random.choice(legal))
                continue
            if pimc_agent is not None:
                obs_vec = build_model_obs(env, 0)
                legal = env.legal_actions()
                mask = legal_mask_from_openspiel(legal)
                obs_644 = None
                if pimc_save_obs_644:
                    obs_644 = np.array(env.state.observation_tensor(0), dtype=np.float32)
                opp_hand_vec = None
                if pimc_save_opp_hand:
                    hands = env.state.hands()
                    opp_ids = hands[1]
                    opp_hand_vec = np.zeros(52, dtype=np.float32)
                    for cid in opp_ids:
                        if 0 <= int(cid) < 52:
                            opp_hand_vec[int(cid)] = 1.0
                action, act_idx, cand_idxs, cand_vals = pimc_agent.select_action(env, 0)
                env.step(action)
                if pimc_save_dataset:
                    ep_obs.append(obs_vec)
                    ep_act.append(int(act_idx))
                    ep_mask.append(mask.astype(np.float32))
                    if pimc_save_obs_644 and obs_644 is not None:
                        ep_obs_644.append(obs_644)
                    if pimc_save_opp_hand and opp_hand_vec is not None:
                        ep_opp_hand.append(opp_hand_vec)
                    if pimc_save_q_values:
                        top_n = max(pimc_top_n, 1)
                        count = min(len(cand_idxs), top_n)
                        q_actions = np.full((top_n,), -1, dtype=np.int64)
                        q_values = np.full((top_n,), 0.0, dtype=np.float32)
                        for j in range(count):
                            q_actions[j] = int(cand_idxs[j])
                            q_values[j] = float(cand_vals[j])
                        ep_q_actions.append(q_actions)
                        ep_q_values.append(q_values)
                        ep_q_counts.append(count)
                continue

            if eval_obs_key == "obs_644":
                obs_vec = np.array(env.state.observation_tensor(0), dtype=np.float32)
            else:
                obs_vec = build_model_obs(env, 0)
            obs_644 = None
            if pimc_save_obs_644:
                obs_644 = np.array(env.state.observation_tensor(0), dtype=np.float32)
            if obs_vec.shape[0] != obs_dim:
                raise ValueError(f"OpenSpiel adapter produced {obs_vec.shape[0]} != obs_dim {obs_dim}.")
            obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=ppo_cfg.device).unsqueeze(0)
            with torch.no_grad():
                logits, _ = model(obs_t.to(ppo_cfg.device))
            logits = logits.squeeze(0)
            legal = env.legal_actions()
            if eval_action_space == "openspiel":
                mask = np.zeros(56, dtype=np.bool_)
                for a in legal:
                    if 0 <= a <= 55:
                        mask[a] = True
            else:
                mask = legal_mask_from_openspiel(legal)
            if not mask.any():
                env.step(random.choice(legal))
                continue
            mask_t = torch.tensor(mask, dtype=torch.bool, device=ppo_cfg.device)
            neg_inf = torch.finfo(logits.dtype).min
            masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=ppo_cfg.device, dtype=logits.dtype))
            act_idx = int(torch.argmax(masked_logits).item())
            if eval_action_space == "openspiel":
                action = act_idx if act_idx in legal else random.choice(legal)
            else:
                action = model_action_to_openspiel_with_pass(act_idx, legal)
            if eval_debug:
                print(f"[openspiel] act_idx={act_idx} action={action} legal={legal[:10]}...")
            env.step(action)
            if pimc_save_dataset:
                ep_obs.append(obs_vec)
                ep_act.append(int(act_idx))
                ep_mask.append(mask.astype(np.float32))
                if pimc_save_obs_644 and obs_644 is not None:
                    ep_obs_644.append(obs_644)
                if pimc_save_opp_hand:
                    hands = env.state.hands()
                    opp_ids = hands[1]
                    opp_hand_vec = np.zeros(52, dtype=np.float32)
                    for cid in opp_ids:
                        if 0 <= int(cid) < 52:
                            opp_hand_vec[int(cid)] = 1.0
                    ep_opp_hand.append(opp_hand_vec)

        returns = env.rewards()
        score = float(returns[0])
        scores.append(score)
        if score > 0:
            p0_wins += 1
        elif score < 0:
            p1_wins += 1
        else:
            ties += 1

        if eval_debug:
            print(f"[eval game] game={i + 1}/{games} score={score:.2f}")

        if eval_interim_every > 0 and (i + 1) % eval_interim_every == 0:
            total = i + 1
            print(
                f"[eval interim] opp={opponent_name} games={total} "
                f"mean={float(np.mean(scores)):.2f} std={float(np.std(scores)):.2f} "
                f"p0_win%={(p0_wins/total)*100:.1f} p1_win%={(p1_wins/total)*100:.1f} ties={ties}"
            )

        if pimc_save_dataset and ep_obs:
            fixed_val = 0.0
            if score > 0:
                fixed_val = 1.0
            elif score < 0:
                fixed_val = -1.0
            pimc_obs_buf.extend(ep_obs)
            pimc_act_buf.extend(ep_act)
            pimc_mask_buf.extend(ep_mask)
            pimc_score_buf.extend([score] * len(ep_obs))
            pimc_fixed_buf.extend([fixed_val] * len(ep_obs))
            if pimc_save_obs_644:
                pimc_obs_644_buf.extend(ep_obs_644)
            if pimc_save_opp_hand:
                pimc_opp_hand_buf.extend(ep_opp_hand)
            if pimc_save_q_values:
                pimc_q_actions_buf.extend(ep_q_actions)
                pimc_q_values_buf.extend(ep_q_values)
                pimc_q_counts_buf.extend(ep_q_counts)
            if len(pimc_obs_buf) >= pimc_shard_size:
                _save_pimc_shard(
                    dataset_dir,
                    pimc_shard_idx,
                    pimc_obs_buf,
                    pimc_act_buf,
                    pimc_mask_buf,
                    pimc_score_buf,
                    pimc_fixed_buf,
                    pimc_obs_644_buf if pimc_save_obs_644 else None,
                    pimc_opp_hand_buf if pimc_save_opp_hand else None,
                    pimc_q_actions_buf if pimc_save_q_values else None,
                    pimc_q_values_buf if pimc_save_q_values else None,
                    pimc_q_counts_buf if pimc_save_q_values else None,
                )
                print(f"[pimc] saved shard {pimc_shard_idx} ({len(pimc_obs_buf)} transitions)")
                pimc_obs_buf = []
                pimc_act_buf = []
                pimc_mask_buf = []
                pimc_score_buf = []
                pimc_fixed_buf = []
                pimc_q_actions_buf = []
                pimc_q_values_buf = []
                pimc_q_counts_buf = []
                pimc_obs_644_buf = []
                pimc_opp_hand_buf = []
                pimc_shard_idx += 1

    total = max(games, 1)
    print(
        f"[eval summary] opp={opponent_name} games={games} "
        f"mean={float(np.mean(scores)):.2f} std={float(np.std(scores)):.2f} "
        f"p0_win%={(p0_wins/total)*100:.1f} p1_win%={(p1_wins/total)*100:.1f} ties={ties}"
    )
    if pimc_save_dataset and pimc_obs_buf:
        _save_pimc_shard(
            dataset_dir,
            pimc_shard_idx,
            pimc_obs_buf,
            pimc_act_buf,
            pimc_mask_buf,
            pimc_score_buf,
            pimc_fixed_buf,
            pimc_obs_644_buf if pimc_save_obs_644 else None,
            pimc_opp_hand_buf if pimc_save_opp_hand else None,
            pimc_q_actions_buf if pimc_save_q_values else None,
            pimc_q_values_buf if pimc_save_q_values else None,
            pimc_q_counts_buf if pimc_save_q_values else None,
        )
        print(f"[pimc] saved dataset shards to {dataset_dir}")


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
    parser.add_argument("--meld_mix", type=float, default=0.0, help="Max probability of meld_hunter opponent (ramps up).")
    parser.add_argument("--meld_ramp", type=int, default=50000, help="Episodes to ramp meld_hunter to target mix.")
    parser.add_argument("--dumb_start", type=float, default=0.0, help="Initial probability of dumb opponent.")
    parser.add_argument("--dumb_ramp", type=int, default=0, help="Episodes to ramp dumb opponent to zero.")
    parser.add_argument("--best_eval_every", type=int, default=10000, help="Episodes between best_eval checks (0 to disable).")
    parser.add_argument("--best_eval_games", type=int, default=1000, help="Games per opponent for best_eval checks.")
    parser.add_argument("--model_hidden", type=int, default=256, help="Hidden size for policy/value MLP.")
    parser.add_argument("--model_layers", type=int, default=2, help="Number of hidden layers for policy/value MLP.")
    parser.add_argument("--value_head_layers", type=int, default=1, help="Number of layers in value head MLP.")
    parser.add_argument("--value_head_hidden", type=int, default=0, help="Hidden size for value head (0 = model_hidden).")
    parser.add_argument("--lr", type=float, default=1e-4, help="PPO learning rate.")
    parser.add_argument("--ent_coef", type=float, default=0.0, help="PPO entropy coefficient.")
    parser.add_argument("--bc_pipeline", action="store_true", help="Run BC dataset -> pretrain -> PPO fine-tune pipeline.")
    parser.add_argument(
        "--bc_value_pretrain_only",
        action="store_true",
        help="Reuse init_checkpoint policy, pretrain value head from BC returns, then PPO fine-tune.",
    )
    parser.add_argument("--bc_episodes", type=int, default=300000, help="Number of episodes to generate for BC.")
    parser.add_argument("--bc_max_steps", type=int, default=100, help="Max steps per BC episode.")
    parser.add_argument("--bc_shard_size", type=int, default=100000, help="Transitions per BC shard file.")
    parser.add_argument("--bc_epochs", type=int, default=3, help="BC training epochs.")
    parser.add_argument("--bc_batch_size", type=int, default=512, help="BC batch size.")
    parser.add_argument("--bc_lr", type=float, default=3e-4, help="BC learning rate.")
    parser.add_argument("--bc_with_returns", action="store_true", help="Store terminal returns in BC dataset.")
    parser.add_argument("--bc_value_epochs", type=int, default=1, help="Critic pretrain epochs.")
    parser.add_argument("--bc_value_batch_size", type=int, default=512, help="Critic pretrain batch size.")
    parser.add_argument("--bc_value_lr", type=float, default=1e-4, help="Critic pretrain learning rate.")
    parser.add_argument("--bc_value_freeze_shared", action="store_true", help="Freeze shared trunk during critic pretrain.")
    parser.add_argument("--bc_finetune_episodes", type=int, default=300000, help="PPO fine-tune episodes after BC.")
    parser.add_argument("--bc_aux_coef_start", type=float, default=0.0, help="Start BC auxiliary loss coefficient.")
    parser.add_argument("--bc_aux_coef_end", type=float, default=0.0, help="End BC auxiliary loss coefficient.")
    parser.add_argument("--bc_aux_coef_ramp", type=int, default=0, help="Episodes to ramp BC auxiliary loss.")
    parser.add_argument("--bc_gate_eps", type=float, default=0.0, help="Advantage gate epsilon for BC loss.")
    parser.add_argument("--bc_gate_temp", type=float, default=1.0, help="Advantage gate temperature for BC loss.")
    parser.add_argument("--kl_bc_ref_ckpt", type=str, default="", help="Checkpoint for KL-to-BC reference policy.")
    parser.add_argument("--kl_bc_coef_start", type=float, default=0.0, help="KL-to-BC start coefficient.")
    parser.add_argument("--kl_bc_coef_end", type=float, default=0.0, help="KL-to-BC end coefficient.")
    parser.add_argument("--kl_bc_coef_ramp", type=int, default=0, help="Episodes to ramp KL-to-BC coefficient.")
    parser.add_argument("--kl_bc_target", type=float, default=0.015, help="Target KL for adaptive KL-to-BC.")
    parser.add_argument("--kl_bc_adaptive", type=int, default=1, help="Enable adaptive KL-to-BC coefficient (1/0).")
    parser.add_argument("--clip_eps", type=float, default=0.1, help="PPO clip epsilon.")
    parser.add_argument("--ppo_epochs", type=int, default=2, help="PPO epochs per update.")
    parser.add_argument("--gae_lambda", type=float, default=0.97, help="GAE lambda.")
    parser.add_argument("--rollout_steps", type=int, default=8192, help="Rollout steps per PPO update.")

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
        choices=["fixed", "score", "diff"],
        help=(
            "Terminal reward mode: 'fixed' (low-variance win/loss with gin bonus), "
            "'score' (server score), or 'diff' (policy score minus meld_hunter score)."
        ),
    )
    parser.add_argument("--terminal_clip_abs", type=float, default=100.0, help="Absolute clip for terminal reward.")
    parser.add_argument("--fixed_win_knock", type=float, default=5.0, help="Fixed terminal reward for knock win.")
    parser.add_argument("--fixed_win_gin", type=float, default=30.0, help="Fixed terminal reward for gin win.")
    parser.add_argument("--fixed_loss_knock", type=float, default=-5.0, help="Fixed terminal reward for knock loss.")
    parser.add_argument("--fixed_loss_gin", type=float, default=-30.0, help="Fixed terminal reward for gin loss.")
    parser.add_argument("--terminal_scale", type=float, default=1.0, help="Scale factor for terminal reward.")
    parser.add_argument("--shape_scale", type=float, default=1.0, help="Scale factor for Phi shaping reward.")
    parser.add_argument("--draw_penalty_scale", type=float, default=1.0, help="Scale factor for draw penalty.")
    parser.add_argument("--shape_mode", type=str, default="phi", choices=["phi", "meld"], help="Shaping mode: phi or meld.")
    parser.add_argument("--shaping_clip_abs", type=float, default=1.0, help="Absolute clip for shaping delta.")
    parser.add_argument("--gin_only_mix", type=float, default=0.0, help="Probability of gin-only episodes (ramps down).")
    parser.add_argument("--gin_only_ramp", type=int, default=0, help="Episodes to ramp gin-only mix down to zero.")
    parser.add_argument("--shape_scale_start", type=float, default=1.0, help="Starting scale for shaping.")
    parser.add_argument("--shape_scale_end", type=float, default=1.0, help="Ending scale for shaping.")
    parser.add_argument("--shape_scale_ramp", type=int, default=0, help="Episodes to ramp shape_scale from start to end.")
    parser.add_argument("--gin_only_shape_boost", type=float, default=1.0, help="Multiplier for shaping during gin-only episodes.")

    # eval mode
    parser.add_argument("--eval", action="store_true", help="Run evaluation instead of training.")
    parser.add_argument("--eval_games", type=int, default=200)
    parser.add_argument("--eval_opponent", type=str, default="heur", help="dumb|heur|meld")
    parser.add_argument("--eval_self_play_pool", type=str, default="", help="Path to snapshot pool for eval.")
    parser.add_argument("--eval_debug", action="store_true", help="Print per-step eval actions.")
    parser.add_argument("--eval_interim_every", type=int, default=25, help="Print eval interim summary every N games.")
    parser.add_argument("--agent_type", type=str, default="ppo", choices=["ppo", "pimc"], help="Agent type for eval/play.")
    parser.add_argument("--env_backend", type=str, default="ginengine", choices=["ginengine", "openspiel"], help="Eval backend.")
    parser.add_argument("--eval_obs_key", type=str, default="obs", help="Observation key for OpenSpiel eval (obs or obs_644).")
    parser.add_argument("--eval_action_space", type=str, default="ours", choices=["ours", "openspiel"], help="Action space for OpenSpiel eval.")
    parser.add_argument("--compile_model", type=int, default=0, help="Use torch.compile for eval models.")
    parser.add_argument("--openspiel_mcts_sims", type=int, default=64, help="OpenSpiel MCTS simulations.")
    parser.add_argument("--openspiel_mcts_rollouts", type=int, default=8, help="OpenSpiel MCTS rollouts per leaf.")
    parser.add_argument("--openspiel_mcts_uct_c", type=float, default=1.4, help="OpenSpiel MCTS UCT constant.")
    parser.add_argument("--openspiel_mcts_seed", type=int, default=0, help="OpenSpiel MCTS seed.")
    parser.add_argument("--openspiel_mcts_max_memory_mb", type=int, default=2048, help="OpenSpiel MCTS max memory.")
    parser.add_argument("--openspiel_ismcts_sims", type=int, default=64, help="OpenSpiel ISMCTS simulations.")
    parser.add_argument("--openspiel_ismcts_rollouts", type=int, default=8, help="OpenSpiel ISMCTS rollouts per leaf.")
    parser.add_argument("--openspiel_ismcts_uct_c", type=float, default=1.4, help="OpenSpiel ISMCTS UCT constant.")
    parser.add_argument("--openspiel_ismcts_seed", type=int, default=0, help="OpenSpiel ISMCTS seed.")
    parser.add_argument("--openspiel_ismcts_max_world_samples", type=int, default=-1, help="OpenSpiel ISMCTS max world samples.")
    parser.add_argument("--pimc_top_n", type=int, default=8, help="PIMC top-N candidate actions.")
    parser.add_argument("--pimc_determinization_m", type=int, default=16, help="PIMC determinizations per action.")
    parser.add_argument("--pimc_belief_checkpoint", type=str, default="", help="Belief checkpoint for weighted determinizations.")
    parser.add_argument("--pimc_belief_model_hidden", type=int, default=512, help="Belief model hidden size.")
    parser.add_argument("--pimc_belief_model_layers", type=int, default=3, help="Belief model trunk layers.")
    parser.add_argument("--pimc_belief_head_hidden", type=int, default=256, help="Belief head hidden size.")
    parser.add_argument("--pimc_belief_head_layers", type=int, default=2, help="Belief head layers.")
    parser.add_argument("--pimc_belief_resample_factor", type=int, default=1, help="Belief resample oversampling factor.")
    parser.add_argument("--pimc_belief_temperature", type=float, default=1.0, help="Belief weight temperature.")
    parser.add_argument(
        "--pimc_rollout_policy",
        type=str,
        default="meld_hunter",
        choices=["meld_hunter", "bc", "ppo", "random"],
        help="Rollout policy used during PIMC simulations.",
    )
    parser.add_argument(
        "--pimc_rollout_policy_self",
        type=str,
        default="",
        choices=["", "meld_hunter", "bc", "ppo", "random"],
        help="Rollout policy for the acting player (defaults to pimc_rollout_policy).",
    )
    parser.add_argument(
        "--pimc_rollout_policy_opp",
        type=str,
        default="",
        choices=["", "meld_hunter", "bc", "ppo", "random"],
        help="Rollout policy for the opponent (defaults to pimc_rollout_policy).",
    )
    parser.add_argument("--pimc_force_include_meld_hunter_action", type=int, default=1, help="Force MH action in PIMC candidates.")
    parser.add_argument("--pimc_include_random_action", type=int, default=0, help="Include random legal action in PIMC candidates.")
    parser.add_argument("--pimc_force_include_knock", type=int, default=0, help="Force KNOCK into PIMC candidates when legal.")
    parser.add_argument("--pimc_force_include_gin", type=int, default=0, help="Force GIN into PIMC candidates when legal.")
    parser.add_argument("--pimc_knock_max_deadwood", type=int, default=-1, help="Only include KNOCK if deadwood <= this value.")
    parser.add_argument(
        "--pimc_reward_mode",
        type=str,
        default="fixed_outcome",
        choices=["score", "fixed_outcome"],
        help="PIMC rollout reward mode.",
    )
    parser.add_argument("--pimc_max_rollout_steps", type=int, default=200, help="Max steps per PIMC rollout.")
    parser.add_argument("--pimc_leaf_depth", type=int, default=0, help="Plies to simulate before leaf eval.")
    parser.add_argument("--pimc_leaf_value", type=str, default="value", choices=["value", "rollout"], help="Leaf evaluation mode.")
    parser.add_argument("--pimc_leaf_rollout_prob", type=float, default=0.0, help="Prob of full rollout at leaf.")
    parser.add_argument("--pimc_branch_depth", type=int, default=0, help="Branching depth (plies) before leaf eval.")
    parser.add_argument("--pimc_branch_top_n", type=int, default=2, help="Actions per node for branching plies.")
    parser.add_argument("--pimc_seed", type=int, default=0, help="Random seed for PIMC determinizations (0 = random).")
    parser.add_argument("--pimc_parallel_dets", type=int, default=0, help="PIMC parallel determinizations (not yet used).")
    parser.add_argument("--pimc_save_dataset", type=int, default=0, help="Save PIMC-selected actions to dataset shards.")
    parser.add_argument("--pimc_dataset_dir", type=str, default="", help="Output directory for PIMC dataset shards.")
    parser.add_argument("--pimc_shard_size", type=int, default=100000, help="PIMC dataset shard size.")
    parser.add_argument("--pimc_save_q_values", type=int, default=0, help="Save PIMC candidate Q-values in shards.")
    parser.add_argument("--pimc_save_obs_644", type=int, default=0, help="Save OpenSpiel obs_644 in PIMC shards.")
    parser.add_argument("--pimc_save_opp_hand", type=int, default=0, help="Save opponent hand (private) in PIMC shards.")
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
        terminal_clip_abs=float(args.terminal_clip_abs),
        fixed_win_knock=float(args.fixed_win_knock),
        fixed_win_gin=float(args.fixed_win_gin),
        fixed_loss_knock=float(args.fixed_loss_knock),
        fixed_loss_gin=float(args.fixed_loss_gin),
        shape_scale=float(args.shape_scale),
        draw_penalty_scale=float(args.draw_penalty_scale),
        shape_mode=str(args.shape_mode),
        shaping_clip_abs=float(args.shaping_clip_abs),
    )

    ppo_cfg = PPOConfig(
        device=args.device,
        model_hidden=int(args.model_hidden),
        model_layers=int(args.model_layers),
        value_head_layers=int(args.value_head_layers),
        value_head_hidden=(int(args.value_head_hidden) if int(args.value_head_hidden) > 0 else int(args.model_hidden)),
        lr=float(args.lr),
        ent_coef=float(args.ent_coef),
        clip_eps=float(args.clip_eps),
        ppo_epochs=int(args.ppo_epochs),
        gae_lambda=float(args.gae_lambda),
        rollout_steps=int(args.rollout_steps),
    )

    if args.eval:
        ckpt = args.checkpoint
        if not ckpt:
            ckpt = os.path.join(args.out_dir, args.experiment_name, f"{args.experiment_name}_latest.pt")
        if args.eval_debug and not args.include_private:
            print("[eval] enabling include_private for debug output")
            args.include_private = True
        pimc_dataset_dir = str(args.pimc_dataset_dir) if args.pimc_dataset_dir else ""
        if int(args.pimc_save_dataset) > 0 and not pimc_dataset_dir:
            pimc_dataset_dir = os.path.join(args.out_dir, args.experiment_name, "pimc_dataset")
        if str(args.env_backend) == "openspiel":
            run_eval_openspiel(
                games=args.eval_games,
                ppo_cfg=ppo_cfg,
                checkpoint_path=ckpt,
                opponent_name=args.eval_opponent,
                agent_type=str(args.agent_type),
                pimc_top_n=int(args.pimc_top_n),
                pimc_determinization_m=int(args.pimc_determinization_m),
                pimc_rollout_policy=str(args.pimc_rollout_policy),
                pimc_rollout_policy_self=str(args.pimc_rollout_policy_self),
                pimc_rollout_policy_opp=str(args.pimc_rollout_policy_opp),
                pimc_reward_mode=str(args.pimc_reward_mode),
                pimc_max_rollout_steps=int(args.pimc_max_rollout_steps),
                pimc_seed=int(args.pimc_seed),
                pimc_force_include_gin=bool(args.pimc_force_include_gin),
                pimc_knock_max_deadwood=int(args.pimc_knock_max_deadwood),
                pimc_leaf_depth=int(args.pimc_leaf_depth),
                pimc_leaf_value=str(args.pimc_leaf_value),
                pimc_leaf_rollout_prob=float(args.pimc_leaf_rollout_prob),
                pimc_branch_depth=int(args.pimc_branch_depth),
                pimc_branch_top_n=int(args.pimc_branch_top_n),
                pimc_belief_checkpoint=str(args.pimc_belief_checkpoint) or None,
                pimc_belief_model_hidden=int(args.pimc_belief_model_hidden),
                pimc_belief_model_layers=int(args.pimc_belief_model_layers),
                pimc_belief_head_hidden=int(args.pimc_belief_head_hidden),
                pimc_belief_head_layers=int(args.pimc_belief_head_layers),
                pimc_belief_resample_factor=int(args.pimc_belief_resample_factor),
                pimc_belief_temperature=float(args.pimc_belief_temperature),
                eval_interim_every=int(args.eval_interim_every),
                pimc_save_dataset=bool(args.pimc_save_dataset),
                pimc_dataset_dir=pimc_dataset_dir,
                pimc_shard_size=int(args.pimc_shard_size),
                pimc_save_q_values=bool(args.pimc_save_q_values),
                pimc_save_obs_644=bool(args.pimc_save_obs_644),
                pimc_save_opp_hand=bool(args.pimc_save_opp_hand),
                eval_obs_key=str(args.eval_obs_key),
                eval_action_space=str(args.eval_action_space),
                openspiel_mcts_sims=int(args.openspiel_mcts_sims),
                openspiel_mcts_rollouts=int(args.openspiel_mcts_rollouts),
                openspiel_mcts_uct_c=float(args.openspiel_mcts_uct_c),
                openspiel_mcts_seed=int(args.openspiel_mcts_seed),
                openspiel_mcts_max_memory_mb=int(args.openspiel_mcts_max_memory_mb),
                openspiel_ismcts_sims=int(args.openspiel_ismcts_sims),
                openspiel_ismcts_rollouts=int(args.openspiel_ismcts_rollouts),
                openspiel_ismcts_uct_c=float(args.openspiel_ismcts_uct_c),
                openspiel_ismcts_seed=int(args.openspiel_ismcts_seed),
                openspiel_ismcts_max_world_samples=int(args.openspiel_ismcts_max_world_samples),
                compile_model=bool(args.compile_model),
                eval_debug=args.eval_debug,
            )
        else:
            run_eval(
                grpc_target=args.grpc_target,
                games=args.eval_games,
                ppo_cfg=ppo_cfg,
                reward_cfg=reward_cfg,
                checkpoint_path=ckpt,
                opponent_name=args.eval_opponent,
                include_private=args.include_private,
                self_play_pool_dir=str(args.eval_self_play_pool) if args.eval_self_play_pool else None,
                eval_debug=args.eval_debug,
                agent_type=str(args.agent_type),
                pimc_top_n=int(args.pimc_top_n),
                pimc_determinization_m=int(args.pimc_determinization_m),
                pimc_rollout_policy=str(args.pimc_rollout_policy),
                pimc_force_include_meld_hunter_action=bool(args.pimc_force_include_meld_hunter_action),
                pimc_include_random_action=bool(args.pimc_include_random_action),
                pimc_reward_mode=str(args.pimc_reward_mode),
                pimc_max_rollout_steps=int(args.pimc_max_rollout_steps),
                pimc_seed=int(args.pimc_seed),
                pimc_force_include_knock=bool(args.pimc_force_include_knock),
                pimc_force_include_gin=bool(args.pimc_force_include_gin),
                pimc_knock_max_deadwood=int(args.pimc_knock_max_deadwood),
                pimc_save_dataset=bool(args.pimc_save_dataset),
                pimc_dataset_dir=pimc_dataset_dir,
                pimc_shard_size=int(args.pimc_shard_size),
                eval_interim_every=int(args.eval_interim_every),
                compile_model=bool(args.compile_model),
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

    if args.bc_pipeline:
        exp_dir = os.path.join(args.out_dir, args.experiment_name)
        _ensure_dir(exp_dir)
        dataset_dir = os.path.join(exp_dir, "bc_dataset")
        print(f"[bc] generating dataset episodes={args.bc_episodes} -> {dataset_dir}")
        dataset_paths = generate_bc_dataset(
            grpc_target=args.grpc_target,
            episodes=int(args.bc_episodes),
            out_dir=dataset_dir,
            max_steps=int(args.bc_max_steps),
            shard_size=int(args.bc_shard_size),
            seed=ppo_cfg.seed,
            reward_cfg=reward_cfg,
            include_returns=bool(args.bc_with_returns),
        )
        print(f"[bc] dataset shards={len(dataset_paths)}")

        model = ActorCritic(
            obs_dim=OBS_DIM,
            n_actions=N_ACTIONS,
            hidden=ppo_cfg.model_hidden,
            layers=ppo_cfg.model_layers,
            value_head_layers=ppo_cfg.value_head_layers,
            value_head_hidden=ppo_cfg.value_head_hidden,
        ).to(ppo_cfg.device)
        if args.bc_value_pretrain_only:
            if not args.init_checkpoint:
                raise ValueError("--bc_value_pretrain_only requires --init_checkpoint")
            load_latest_model_allow_obs_expansion(args.init_checkpoint, model, optimizer=optim.Adam(model.parameters(), lr=ppo_cfg.lr), device=ppo_cfg.device)
            print(f"[bc] loaded policy-only checkpoint {args.init_checkpoint}")
        else:
            print("[bc] training behavior clone")
            behavior_clone(
                model,
                dataset_paths,
                device=ppo_cfg.device,
                epochs=int(args.bc_epochs),
                batch_size=int(args.bc_batch_size),
                lr=float(args.bc_lr),
            )

        bc_value_ckpt = None
        if args.bc_with_returns and int(args.bc_value_epochs) > 0:
            print("[bc] pretraining value head")
            pretrain_value_head(
                model,
                dataset_paths,
                device=ppo_cfg.device,
                epochs=int(args.bc_value_epochs),
                batch_size=int(args.bc_value_batch_size),
                lr=float(args.bc_value_lr),
                freeze_shared=bool(args.bc_value_freeze_shared),
            )
            bc_value_ckpt = os.path.join(
                exp_dir,
                f"{args.experiment_name}_behavior_cloned_value_{int(args.bc_episodes)}_trajectories.pt",
            )
            torch.save({"model_state_dict": model.state_dict(), "episode": 0}, bc_value_ckpt)
            print(f"[bc] saved {bc_value_ckpt}")

        bc_ckpt = None
        if not args.bc_value_pretrain_only:
            bc_ckpt = os.path.join(
                exp_dir,
                f"{args.experiment_name}_behavior_cloned_{int(args.bc_episodes)}_trajectories.pt",
            )
            torch.save({"model_state_dict": model.state_dict(), "episode": 0}, bc_ckpt)
            print(f"[bc] saved {bc_ckpt}")

        run_training(
            grpc_target=args.grpc_target,
            episodes_to_run=int(args.bc_finetune_episodes),
            ppo_cfg=ppo_cfg,
            reward_cfg=reward_cfg,
            opponent_fn=pick_action_heuristic,
            init_checkpoint=bc_value_ckpt or bc_ckpt or args.init_checkpoint,
            out_dir=args.out_dir,
            experiment_name=args.experiment_name,
            save_episode_checkpoints=bool(args.save_episode_checkpoints),
            include_private=args.include_private,
            enable_tensorboard=not bool(args.no_tensorboard),
            phi_use_private=not bool(args.no_phi_private),
            self_play_mix=float(args.self_play_mix),
            meld_mix=float(args.meld_mix),
            meld_ramp=int(args.meld_ramp),
            dumb_start=float(args.dumb_start),
            dumb_ramp=int(args.dumb_ramp),
            eval_every_episodes=int(args.best_eval_every),
            eval_games_per_opponent=int(args.best_eval_games),
            gin_only_mix=float(args.gin_only_mix),
            gin_only_ramp=int(args.gin_only_ramp),
            shape_scale_start=float(args.shape_scale_start),
            shape_scale_end=float(args.shape_scale_end),
            shape_scale_ramp=int(args.shape_scale_ramp),
            gin_only_shape_boost=float(args.gin_only_shape_boost),
            bc_aux_coef_start=float(args.bc_aux_coef_start),
            bc_aux_coef_end=float(args.bc_aux_coef_end),
            bc_aux_coef_ramp=int(args.bc_aux_coef_ramp),
            bc_gate_eps=float(args.bc_gate_eps),
            bc_gate_temp=float(args.bc_gate_temp),
            kl_bc_ref_ckpt=str(args.kl_bc_ref_ckpt) if args.kl_bc_ref_ckpt else None,
            kl_bc_coef_start=float(args.kl_bc_coef_start),
            kl_bc_coef_end=float(args.kl_bc_coef_end),
            kl_bc_coef_ramp=int(args.kl_bc_coef_ramp),
            kl_bc_target=float(args.kl_bc_target),
            kl_bc_adaptive=bool(args.kl_bc_adaptive),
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
        meld_mix=float(args.meld_mix),
        meld_ramp=int(args.meld_ramp),
        dumb_start=float(args.dumb_start),
        dumb_ramp=int(args.dumb_ramp),
        eval_every_episodes=int(args.best_eval_every),
        eval_games_per_opponent=int(args.best_eval_games),
        gin_only_mix=float(args.gin_only_mix),
        gin_only_ramp=int(args.gin_only_ramp),
        shape_scale_start=float(args.shape_scale_start),
        shape_scale_end=float(args.shape_scale_end),
        shape_scale_ramp=int(args.shape_scale_ramp),
        gin_only_shape_boost=float(args.gin_only_shape_boost),
        bc_aux_coef_start=float(args.bc_aux_coef_start),
        bc_aux_coef_end=float(args.bc_aux_coef_end),
        bc_aux_coef_ramp=int(args.bc_aux_coef_ramp),
        bc_gate_eps=float(args.bc_gate_eps),
        bc_gate_temp=float(args.bc_gate_temp),
        kl_bc_ref_ckpt=str(args.kl_bc_ref_ckpt) if args.kl_bc_ref_ckpt else None,
        kl_bc_coef_start=float(args.kl_bc_coef_start),
        kl_bc_coef_end=float(args.kl_bc_coef_end),
        kl_bc_coef_ramp=int(args.kl_bc_coef_ramp),
        kl_bc_target=float(args.kl_bc_target),
        kl_bc_adaptive=bool(args.kl_bc_adaptive),
    )


if __name__ == "__main__":
    main()
