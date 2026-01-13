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


def encode_obs_p0(obs: pb.Observation) -> np.ndarray:
    """Encode an observation for P0."""
    hand = np.zeros(N_CARDS, dtype=np.float32)
    for cid in list(obs.hand_p0):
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

    deadwood = np.array([float(obs.deadwood_p0) / 100.0], dtype=np.float32)
    return np.concatenate(
        [hand, discard_top, discard_pile, opp_discards, opp_pickups, scalars, deadwood],
        axis=0,
    )


# -----------------------------
# Hand evaluation (client-side)
# -----------------------------
# We compute:
#   - min_deadwood: minimum possible deadwood given optimal meld grouping
#   - melded_count: number of cards covered by melds in that optimal grouping
#
# This enables dense shaping that correlates with pursuing gin.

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


def _sum_deadwood_from_mask(mask: int) -> int:
    s = 0
    m = mask
    while m:
        lsb = m & -m
        idx = lsb.bit_length() - 1
        s += _rank_value(CARD_RANKS[idx])
        m ^= lsb
    return s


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


def evaluate_hand_min_deadwood_and_melded_count(hand_mask: int) -> Tuple[int, int]:
    """Return (min_deadwood, melded_count) for a 52-bit hand mask."""
    memo: Dict[int, Tuple[int, int]] = {}

    def dp(mask: int) -> Tuple[int, int]:
        if mask == 0:
            return 0, 0
        if mask in memo:
            return memo[mask]

        best_deadwood = _sum_deadwood_from_mask(mask)
        best_melded = 0

        for meld in _MELD_MASKS:
            if (meld & mask) == meld:
                rem = mask ^ meld
                dw_rem, melded_rem = dp(rem)
                dw = dw_rem
                melded = melded_rem + int(meld.bit_count())

                if dw < best_deadwood or (dw == best_deadwood and melded > best_melded):
                    best_deadwood = dw
                    best_melded = melded

        memo[mask] = (best_deadwood, best_melded)
        return memo[mask]

    return dp(hand_mask)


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
    fixed_win_knock: float = 10.0
    fixed_win_gin: float = 20.0
    fixed_loss_knock: float = -10.0
    fixed_loss_gin: float = -20.0

    # Safety: clip terminal reward
    terminal_clip_abs: float = 30.0

    # Dense shaping (keep meaningful vs terminal rewards)
    meld_shaping_k: float = 0.2
    meld_shaping_clip: float = 1.0
    deadwood_shaping_k: float = 0.02
    deadwood_shaping_clip: float = 0.5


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


def compute_gae(transitions: List[Transition], gamma: float, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(transitions)
    adv = np.zeros(n, dtype=np.float32)

    lastgaelam = 0.0
    next_value = 0.0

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

    model = ActorCritic(obs_dim=OBS_DIM, n_actions=N_ACTIONS).to(ppo_cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=ppo_cfg.lr)

    # Load starting point (priority: explicit init_checkpoint, else resume from latest)
    if init_checkpoint:
        episode_counter = load_latest_model_allow_obs_expansion(init_checkpoint, model, optimizer, ppo_cfg.device)
    else:
        episode_counter = load_latest_model_allow_obs_expansion(ckpt_latest, model, optimizer, ppo_cfg.device)

    target_episode = episode_counter + int(episodes_to_run)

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
    gin_rates = deque(maxlen=200)
    knock_rates = deque(maxlen=200)
    stock_rates = deque(maxlen=200)
    entropies = deque(maxlen=50)

    # ---- curriculum knobs ----
    P_GIN_ONLY = 0.0  # set >0 to re-enable gin-only curriculum

    def p_dumb_for_episode(t: int) -> float:
        return max(0.1, 0.5 - (0.4 * (t / 50000.0)))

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

    best_metric = -float("inf")
    update_counter = 0

    while episode_counter < target_episode:
        episode_seed = ppo_cfg.seed + episode_counter + 1
        session_id, obs, legal = client.reset(seed=episode_seed, include_private=include_private)

        # Opponent fixed per episode
        p_dumb = p_dumb_for_episode(episode_counter)
        use_dumb = random.random() < p_dumb
        episode_opponent = "dumb" if use_dumb else "heur"

        # Gin-only curriculum flag (fixed per episode)
        gin_only_episode = random.random() < P_GIN_ONLY

        def episode_opponent_policy(o: pb.Observation, la: List[pb.Action]) -> pb.Action:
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
        last_info = ""
        terminal_reward_raw = 0.0
        terminal_actor = 0

        done = False
        while not done:
            to_act_before = int(obs.to_act)
            ep_steps += 1

            if to_act_before == 0:
                obs_vec = encode_obs_p0(obs)
                act_idx, logp, value, entropy, mask_np = sample_action(
                    obs_vec,
                    legal,
                    gin_only_episode=gin_only_episode,
                )
                chosen_action = index_to_action(act_idx)

                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=chosen_action,
                    include_private=include_private,
                )
                last_info = info
                terminal_reward_raw = reward_raw
                terminal_actor = to_act_before
                ep_entropy_sum += entropy
                ep_entropy_count += 1
                p0_steps += 1

                # Dense shaping (P0 turn):
                # - Always: melded_count delta (encourages gin structure)
                # - Non-gin-only episodes: also include deadwood-delta shaping
                hand_mask_before = _hand_mask_from_obs(obs)
                hand_mask_after = _hand_mask_from_obs(next_obs)

                dw_min_before, melded_before = evaluate_hand_min_deadwood_and_melded_count(hand_mask_before)
                dw_min_after, melded_after = evaluate_hand_min_deadwood_and_melded_count(hand_mask_after)

                # Keep dense shaping meaningful but below terminal rewards.
                meld_shape = reward_cfg.meld_shaping_k * float(melded_after - melded_before)
                meld_shape = float(np.clip(meld_shape, -reward_cfg.meld_shaping_clip, reward_cfg.meld_shaping_clip))

                dw_shape = 0.0
                if not gin_only_episode:
                    dw_shape = reward_cfg.deadwood_shaping_k * float(dw_min_before - dw_min_after)
                    dw_shape = float(np.clip(dw_shape, -reward_cfg.deadwood_shaping_clip, reward_cfg.deadwood_shaping_clip))

                terminal_component = 0.0
                if done:
                    terminal_component = terminal_reward_from_outcome(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                        info=info,
                    )

                reward_p0 = meld_shape + dw_shape + terminal_component
                ep_return_p0 += reward_p0
                ep_meld += meld_shape
                ep_dw += dw_shape
                ep_terminal += terminal_component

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
                    include_private=include_private,
                )
                last_info = info

                if done and last_p0_transition_index is not None:
                    reward_p0 = terminal_reward_from_outcome(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                        info=info,
                    )
                    rollout[last_p0_transition_index].reward += reward_p0
                    rollout[last_p0_transition_index].done = True
                    ep_return_p0 += reward_p0
                    ep_terminal += reward_p0
                    terminal_reward_raw = reward_raw
                    terminal_actor = to_act_before

                obs, legal = next_obs, next_legal

            if len(rollout) >= ppo_cfg.rollout_steps:
                model.train()
                batch = rollout[: ppo_cfg.rollout_steps]
                adv, rets = compute_gae(batch, gamma=ppo_cfg.gamma, lam=ppo_cfg.gae_lambda)
                stats = ppo_update(model, optimizer, batch, adv, rets, ppo_cfg)

                rollout = rollout[ppo_cfg.rollout_steps:]

                if last_p0_transition_index is not None:
                    last_p0_transition_index -= ppo_cfg.rollout_steps
                    if last_p0_transition_index < 0:
                        last_p0_transition_index = None

                _save_checkpoint(ckpt_latest, model, optimizer, episode_counter)

                metric = _avg_last(ret_all)
                if metric > best_metric:
                    best_metric = metric
                    _save_checkpoint(ckpt_best, model, optimizer, episode_counter)

                update_counter += 1
                ret_trend = _trend_delta(ret_all, 25)
                win_rate = _mean(win_rates)
                print(
                    f"[update] u={update_counter} ep={episode_counter}/{target_episode} "
                    f"ret50={_avg_last(ret_all):.2f} trend50={ret_trend:+.2f} "
                    f"win200={win_rate:.2f} gin200={_mean(gin_rates):.2f} knock200={_mean(knock_rates):.2f} "
                    f"len50={_mean(ep_lens):.1f} "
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

        base_terminal = p0_reward_from_step(reward_cfg, terminal_reward_raw, terminal_actor)
        won = 1.0 if base_terminal > 0 else 0.0
        lost = 1.0 if base_terminal < 0 else 0.0
        win_rates.append(won)
        term_type = _infer_terminal_type_from_info(last_info)
        gin_rates.append(1.0 if term_type == "gin" else 0.0)
        knock_rates.append(1.0 if term_type == "knock" else 0.0)
        stock_rates.append(1.0 if "stock" in (last_info or "").lower() else 0.0)

        if tb_writer is not None:
            tb_writer.add_scalar("episode/return_total", ep_return_p0, episode_counter)
            tb_writer.add_scalar("episode/return_meld", ep_meld, episode_counter)
            tb_writer.add_scalar("episode/return_deadwood", ep_dw, episode_counter)
            tb_writer.add_scalar("episode/return_terminal", ep_terminal, episode_counter)
            tb_writer.add_scalar("episode/length", ep_steps, episode_counter)
            tb_writer.add_scalar("episode/p0_steps", p0_steps, episode_counter)
            tb_writer.add_scalar("episode/avg_entropy", entropies[-1], episode_counter)
            tb_writer.add_scalar("episode/win", won, episode_counter)
            tb_writer.add_scalar("episode/loss", lost, episode_counter)
            tb_writer.add_scalar("episode/gin", gin_rates[-1], episode_counter)
            tb_writer.add_scalar("episode/knock", knock_rates[-1], episode_counter)
            tb_writer.add_scalar("episode/stock_empty", stock_rates[-1], episode_counter)
            tb_writer.add_scalar("episode/opponent_dumb", 1.0 if episode_opponent == "dumb" else 0.0, episode_counter)
            tb_writer.add_scalar("rolling/return50", _avg_last(ret_all), episode_counter)
            tb_writer.add_scalar("rolling/win200", _mean(win_rates), episode_counter)
            tb_writer.add_scalar("rolling/gin200", _mean(gin_rates), episode_counter)
            tb_writer.add_scalar("rolling/knock200", _mean(knock_rates), episode_counter)
            tb_writer.add_scalar("rolling/len50", _mean(ep_lens), episode_counter)
            tb_writer.add_scalar("rolling/entropy50", _mean(entropies), episode_counter)

        episode_counter += 1

        if episode_counter % 50 == 0:
            print(
                f"[episode] {episode_counter}/{target_episode} "
                f"ret50={_avg_last(ret_all):.2f} meld50={_mean(ret_meld):.2f} dw50={_mean(ret_dw):.2f} term50={_mean(ret_terminal):.2f} "
                f"win200={_mean(win_rates):.2f} gin200={_mean(gin_rates):.2f} knock200={_mean(knock_rates):.2f} "
                f"len50={_mean(ep_lens):.1f} ent50={_mean(entropies):.3f} "
                f"last_end={last_info}"
            )

    if rollout:
        model.train()
        adv, rets = compute_gae(rollout, gamma=ppo_cfg.gamma, lam=ppo_cfg.gae_lambda)
        stats = ppo_update(model, optimizer, rollout, adv, rets, ppo_cfg)
        _save_checkpoint(ckpt_latest, model, optimizer, episode_counter)

        metric = _avg_last(ret_all)
        if metric > best_metric:
            best_metric = metric
            _save_checkpoint(ckpt_best, model, optimizer, episode_counter)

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

    for i in range(games):
        seed = ppo_cfg.seed + 1_000_000 + i
        session_id, obs, legal = client.reset(seed=seed, include_private=include_private)

        done = False
        ep_return_p0 = 0.0
        last_info = ""

        while not done:
            to_act_before = int(obs.to_act)

            if to_act_before == 0:
                obs_vec = encode_obs_p0(obs)
                act_idx = greedy_action(model, obs_vec, legal, ppo_cfg.device)
                chosen_action = index_to_action(act_idx)

                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=chosen_action,
                    include_private=include_private,
                )
                last_info = info
                if done:
                    ep_return_p0 += terminal_reward_from_outcome(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                        info=info,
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
                    ep_return_p0 += terminal_reward_from_outcome(
                        reward_cfg,
                        reward_from_server=reward_raw,
                        actor_to_act_before_step=to_act_before,
                        info=info,
                    )
                obs, legal = next_obs, next_legal

        scores.append(ep_return_p0)
        endings[last_info] = endings.get(last_info, 0) + 1
        print(f"[eval] game={i+1}/{games} opp={opp_name} score={ep_return_p0:.2f} info={last_info}")

    print(
        f"[eval summary] opp={opp_name} games={games} mean={float(np.mean(scores)):.2f} std={float(np.std(scores)):.2f}"
    )
    for k, v in sorted(endings.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        print(f"[eval ending] count={v} info={k}")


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
    parser.add_argument("--no_tensorboard", action="store_true", help="Disable TensorBoard logging.")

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

    # eval mode
    parser.add_argument("--eval", action="store_true", help="Run evaluation instead of training.")
    parser.add_argument("--eval_games", type=int, default=200)
    parser.add_argument("--eval_opponent", type=str, default="heur", help="dumb|heur")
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
    )


if __name__ == "__main__":
    main()
