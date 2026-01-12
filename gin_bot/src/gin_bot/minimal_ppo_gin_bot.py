"""
minimal_ppo_gin_bot.py

A minimal, clean PPO training script for your Gin-Rummy gRPC API using:
  - FIXED action space
  - Action masking (only legal actions get probability mass)
  - Terminal-only reward (as your server currently provides)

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

Usage (example):
  python -m gin_bot.minimal_ppo_gin_bot --grpc_target localhost:9090 --episodes 2000

Eval (example):
  python -m gin_bot.minimal_ppo_gin_bot --grpc_target localhost:9090 --eval --eval_games 500 --eval_opponent heur
"""

from __future__ import annotations

from gin_bot.heuristic_bot import pick_action_heuristic
import os
import argparse
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# -----------------------------
# Import your protobuf modules
# -----------------------------
try:
    import ginrl_pb2 as pb  # type: ignore
    import ginrl_pb2_grpc as pb_grpc  # type: ignore
except Exception as e:
    raise ImportError(
        "Failed to import protobuf modules. Edit the imports at the top of this file.\n"
        "You likely want something like:\n"
        "  import gin_pb2 as pb\n"
        "  import gin_pb2_grpc as pb_grpc\n"
        f"Original error: {e}"
    )


# -----------------------------
# Fixed action space definition
# -----------------------------
# Mapping:
#   0: DRAW_STOCK
#   1: DRAW_DISCARD
#   2..53:  DISCARD(card_id=0..51)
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


def legal_mask_from_actions(legal: List[pb.Action]) -> np.ndarray:
    """Boolean mask over N_ACTIONS where True indicates legal. If GIN is legal, only allow GIN."""
    gin_idx: Optional[int] = None

    mask = np.zeros(N_ACTIONS, dtype=np.bool_)
    for a in legal:
        idx = action_to_index(a)
        mask[idx] = True
        if int(a.type) == int(pb.GIN):  # or: a.type == pb.ActionType.GIN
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
OBS_DISCARD_DIM = 52
OBS_SCALAR_DIM = 3
OBS_DEADWOOD_DIM = 1
OBS_DIM = OBS_HAND_DIM + OBS_DISCARD_DIM + OBS_SCALAR_DIM + OBS_DEADWOOD_DIM


def encode_obs_p0(obs: pb.Observation) -> np.ndarray:
    """Encode an observation for P0."""
    hand = np.zeros(N_CARDS, dtype=np.float32)
    for cid in list(obs.hand_p0):
        if 0 <= int(cid) < N_CARDS:
            hand[int(cid)] = 1.0

    discard = np.zeros(N_CARDS, dtype=np.float32)
    if int(obs.discard_top) != -1 and 0 <= int(obs.discard_top) < N_CARDS:
        discard[int(obs.discard_top)] = 1.0

    scalars = np.array(
        [
            float(obs.phase) / 2.0,
            float(obs.stock_count) / 31.0,
            float(obs.discard_count) / 31.0,
            ],
        dtype=np.float32,
    )
    deadwood = np.array([float(obs.deadwood_p0) / 100.0], dtype=np.float32)
    return np.concatenate([hand, discard, scalars, deadwood], axis=0)


# -----------------------------
# Reward handling configuration
# -----------------------------
@dataclass(frozen=True)
class RewardConfig:
    reward_from_p0_perspective: bool = True
    reward_from_actor_perspective: bool = False


def p0_reward_from_step(
        reward_cfg: RewardConfig,
        reward_from_server: float,
        actor_to_act_before_step: int,
) -> float:
    if reward_cfg.reward_from_p0_perspective and not reward_cfg.reward_from_actor_perspective:
        return float(reward_from_server)

    if reward_cfg.reward_from_actor_perspective and not reward_cfg.reward_from_p0_perspective:
        if actor_to_act_before_step == 0:
            return float(reward_from_server)
        return -float(reward_from_server)

    raise ValueError("RewardConfig invalid: choose exactly one perspective.")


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

    def reset(self, seed: int, include_private: bool = False, ruleset: str = "standard") -> Tuple[str, pb.Observation, List[pb.Action]]:
        req = pb.ResetRequest(seed=seed, ruleset=ruleset, include_private=include_private)
        resp: pb.ResetResponse = self.stub.Reset(req)
        return resp.session_id, resp.obs, list(resp.legal_actions)

    def step(self, session_id: str, action: pb.Action, include_private: bool = False) -> Tuple[pb.Observation, float, bool, str, List[pb.Action]]:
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


def run_training(
        grpc_target: str,
        episodes: int,
        ppo_cfg: PPOConfig,
        reward_cfg: RewardConfig,
        opponent_fn,
        include_private: bool = False,
) -> None:
    CKPT_DIR = "gin_bot/checkpoints"
    DUMB_LATEST = f"{CKPT_DIR}/opponent_policy_dumb/ppo_latest.pt"
    CKPT_EP_DIR = f"{CKPT_DIR}/opponent_pick_action_heuristic/episodes"
    CKPT_LATEST = f"{CKPT_DIR}/opponent_pick_action_heuristic/ppo_latest.pt"
    CKPT_NEXT = f"{CKPT_DIR}/opponent_pick_action_heuristic_with_deadwood_shaping/ppo_latest.pt"
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(CKPT_EP_DIR, exist_ok=True)
    os.makedirs(f"{CKPT_DIR}/opponent_pick_action_heuristic_with_deadwood_shaping", exist_ok=True)

    torch.manual_seed(ppo_cfg.seed)
    np.random.seed(ppo_cfg.seed)
    random.seed(ppo_cfg.seed)

    client = GinClient(grpc_target)

    model = ActorCritic(obs_dim=OBS_DIM, n_actions=N_ACTIONS).to(ppo_cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=ppo_cfg.lr)

    #episode_counter = load_latest_model_params(CKPT_LATEST, DUMB_LATEST, model, optimizer, ppo_cfg)
    episode_counter = load_latest_model_allow_obs_expansion(CKPT_NEXT, model, optimizer, ppo_cfg.device)

    rollout: List[Transition] = []

    # rolling stats (last 50)
    ret_all = deque(maxlen=50)
    ret_dumb = deque(maxlen=50)
    ret_heur = deque(maxlen=50)

    def p_dumb_for_episode(t: int) -> float:
        return max(0.1, 0.5 - (0.4 * (t / 50000.0)))

    def mixed_opponent(obs: pb.Observation, legal: List[pb.Action]) -> Tuple[pb.Action, str]:
        # p_dumb anneals 0.5 -> 0.1 over 50k episodes
        t = episode_counter
        p_dumb = max(0.1, 0.5 - (0.4 * (t / 50000.0)))
        if random.random() < p_dumb:
            return opponent_policy_dumb(obs, legal), "dumb"
        return opponent_fn(obs, legal), "heur"

    def sample_action(obs_vec: np.ndarray, legal: List[pb.Action]) -> Tuple[int, float, float, np.ndarray]:
        model.eval()
        with torch.no_grad():
            obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=ppo_cfg.device).unsqueeze(0)
            logits, value = model(obs_t)
            logits = logits.squeeze(0)

            mask_np = legal_mask_from_actions(legal)
            mask_t = torch.tensor(mask_np, dtype=torch.bool, device=ppo_cfg.device)

            dist = masked_categorical(logits, mask_t)
            act = dist.sample()
            logp = dist.log_prob(act)
            return int(act.item()), float(logp.item()), float(value.item()), mask_np

    while episode_counter < episodes:
        episode_seed = ppo_cfg.seed + episode_counter + 1
        session_id, obs, legal = client.reset(seed=episode_seed, include_private=include_private)

        p_dumb = p_dumb_for_episode(episode_counter)
        use_dumb = (random.random() < p_dumb)
        episode_opponent = "dumb" if use_dumb else "heur"

        def episode_opponent_policy(obs: pb.Observation, legal: List[pb.Action]) -> pb.Action:
            return opponent_policy_dumb(obs, legal) if use_dumb else opponent_fn(obs, legal)

        last_p0_transition_index: Optional[int] = None
        ep_return_p0 = 0.0
        last_info: str = ""

        done = False
        while not done:
            to_act_before = int(obs.to_act)

            if to_act_before == 0:

                obs_vec = encode_obs_p0(obs)
                act_idx, logp, value, mask_np = sample_action(obs_vec, legal)
                chosen_action = index_to_action(act_idx)

                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=chosen_action,
                    include_private=include_private,
                )
                last_info = info

                dw_before = int(obs.deadwood_p0)
                dw_after = int(next_obs.deadwood_p0)
                k = 0.1  # start 0.05–0.2
                shape = k * float(dw_before - dw_after)
                shape = float(np.clip(shape, -2.0, 2.0))

                reward_p0 = p0_reward_from_step(reward_cfg, reward_raw, actor_to_act_before_step=to_act_before)
                reward_p0 += shape
                ep_return_p0 += reward_p0

                tr = Transition(
                    obs=obs_vec,
                    act=act_idx,
                    logp=logp,
                    value=value,
                    reward=reward_p0,
                    done=done,
                    legal_mask=mask_np,
                )
                rollout.append(tr)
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
                    reward_p0 = p0_reward_from_step(reward_cfg, reward_raw, actor_to_act_before_step=to_act_before)
                    rollout[last_p0_transition_index].reward += reward_p0
                    rollout[last_p0_transition_index].done = True
                    ep_return_p0 += reward_p0

                obs, legal = next_obs, next_legal

            if len(rollout) >= ppo_cfg.rollout_steps:
                model.train()
                batch = rollout[:ppo_cfg.rollout_steps]
                adv, rets = compute_gae(batch, gamma=ppo_cfg.gamma, lam=ppo_cfg.gae_lambda)
                stats = ppo_update(model, optimizer, batch, adv, rets, ppo_cfg)

                consumed = ppo_cfg.rollout_steps
                rollout = rollout[consumed:]

                if last_p0_transition_index is not None:
                    last_p0_transition_index -= consumed
                    if last_p0_transition_index < 0:
                        last_p0_transition_index = None

                print(
                    f"[update] episodes={episode_counter} "
                    f"avg_all_last50={_avg_last(ret_all):.2f} "
                    f"avg_dumb_last50={_avg_last(ret_dumb):.2f} "
                    f"avg_heur_last50={_avg_last(ret_heur):.2f} "
                    f"policy_loss={stats['policy_loss']:.3f} "
                    f"value_loss={stats['value_loss']:.3f} "
                    f"entropy={stats['entropy']:.3f} "
                    f"kl={stats['approx_kl']:.4f}"
                )
                torch.save(
                    {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "episode": episode_counter},
                   CKPT_NEXT,
                )
                torch.save(
                    {"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "episode": episode_counter},
                    f"{CKPT_EP_DIR}/ppo_ep_{episode_counter}.pt",
                )

        # end episode bookkeeping
        ret_all.append(ep_return_p0)
        if episode_opponent == "dumb":
            ret_dumb.append(ep_return_p0)
        elif episode_opponent == "heur":
            ret_heur.append(ep_return_p0)

        episode_counter += 1

        if episode_counter % 50 == 0:
            print(
                f"[episode] {episode_counter} "
                f"avg_all_last50={_avg_last(ret_all):.2f} "
                f"avg_dumb_last50={_avg_last(ret_dumb):.2f} "
                f"avg_heur_last50={_avg_last(ret_heur):.2f} "
                f"last_info={last_info}"
            )

    if rollout:
        model.train()
        adv, rets = compute_gae(rollout, gamma=ppo_cfg.gamma, lam=ppo_cfg.gae_lambda)
        stats = ppo_update(model, optimizer, rollout, adv, rets, ppo_cfg)
        print(f"[final update] {stats}")


def load_latest_model_params(CKPT_LATEST, DUMB_LATEST, model, optimizer, ppo_cfg) -> int:
    if os.path.exists(CKPT_LATEST):
        ckpt = torch.load(CKPT_LATEST, map_location=ppo_cfg.device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        episode_counter = int(ckpt.get("episode", 0))
        print(f"Resumed from checkpoint at episode {episode_counter}")
        return episode_counter

    if os.path.exists(DUMB_LATEST):
        ckpt = torch.load(DUMB_LATEST, map_location=ppo_cfg.device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        last_dumb_episode = int(ckpt.get("episode", 0))
        print(f"Beginning New Curriculum with latest params from opponent_policy_dumb episode {last_dumb_episode}")
        return 0

    return 0

def load_latest_model_allow_obs_expansion(path: str, model: ActorCritic, optimizer, device: str) -> int:
    if not os.path.exists(path):
        return 0

    ckpt = torch.load(path, map_location=device)
    sd = ckpt["model_state_dict"]

    # Expand first layer if needed: shared[0] is first Linear in your nn.Sequential
    w_key = "shared.0.weight"
    b_key = "shared.0.bias"
    if w_key in sd:
        old_w = sd[w_key]
        new_w = model.state_dict()[w_key]
        if old_w.shape[1] != new_w.shape[1]:
            # Only support +k expansion
            if old_w.shape[0] != new_w.shape[0] or old_w.shape[1] > new_w.shape[1]:
                raise ValueError(f"Incompatible first layer: ckpt {old_w.shape} vs model {new_w.shape}")

            expanded = new_w.clone()
            expanded[:, : old_w.shape[1]] = old_w
            # remaining columns already init'd; optionally zero them:
            expanded[:, old_w.shape[1] :] = 0.0
            sd[w_key] = expanded

    model.load_state_dict(sd, strict=False)
    optimizer.state.clear()
    #optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    ep = int(ckpt.get("episode", 0))
    print(f"Resumed from checkpoint at episode {ep} (obs-dim expansion supported)")
    return ep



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

        mask_np = legal_mask_from_actions(legal)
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
    model.load_state_dict(ckpt["model_state_dict"])

    opp_name = opponent_name.lower()
    if opp_name == "dumb":
        opp_fn = opponent_policy_dumb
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
                ep_return_p0 += p0_reward_from_step(reward_cfg, reward_raw, actor_to_act_before_step=to_act_before)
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
                    ep_return_p0 += p0_reward_from_step(reward_cfg, reward_raw, actor_to_act_before_step=to_act_before)
                obs, legal = next_obs, next_legal

        scores.append(ep_return_p0)
        endings[last_info] = endings.get(last_info, 0) + 1
        print(f"[eval] game={i+1}/{games} opp={opp_name} score={ep_return_p0:.2f} info={last_info}")

    print(f"[eval summary] opp={opp_name} games={games} mean={float(np.mean(scores)):.2f} std={float(np.std(scores)):.2f}")
    for k, v in sorted(endings.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        print(f"[eval ending] count={v} info={k}")


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grpc_target", type=str, required=True, help="gRPC target like localhost:50051")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--include_private", action="store_true", help="If set, server includes both hands (NOT fair).")

    # reward semantics toggle
    parser.add_argument("--reward_p0_perspective", action="store_true", help="Reward is always from P0 perspective.")
    parser.add_argument("--reward_actor_perspective", action="store_true", help="Reward is for actor before step.")

    # eval mode
    parser.add_argument("--eval", action="store_true", help="Run evaluation instead of training.")
    parser.add_argument("--eval_games", type=int, default=200)
    parser.add_argument("--eval_opponent", type=str, default="heur", help="dumb|heur")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="gin_bot/checkpoints/opponent_pick_action_heuristic/ppo_latest.pt",
        help="Checkpoint path to load for eval",
    )

    args = parser.parse_args()

    reward_cfg = RewardConfig(
        reward_from_p0_perspective=bool(args.reward_p0_perspective or not args.reward_actor_perspective),
        reward_from_actor_perspective=bool(args.reward_actor_perspective),
    )

    ppo_cfg = PPOConfig(device=args.device)

    if args.eval:
        run_eval(
            grpc_target=args.grpc_target,
            games=args.eval_games,
            ppo_cfg=ppo_cfg,
            reward_cfg=reward_cfg,
            checkpoint_path=args.checkpoint,
            opponent_name=args.eval_opponent,
            include_private=args.include_private,
        )
        return

    run_training(
        grpc_target=args.grpc_target,
        episodes=args.episodes,
        ppo_cfg=ppo_cfg,
        reward_cfg=reward_cfg,
        opponent_fn=pick_action_heuristic,
        include_private=args.include_private,
    )


if __name__ == "__main__":
    main()
