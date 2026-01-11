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
  python gin_bot.minimal_ppo_gin_bot.py --grpc_target localhost:9090 --episodes 2000

"""

from __future__ import annotations

from gin_bot.heuristic_bot import pick_action_heuristic
import os
import argparse
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# -----------------------------
# Import your protobuf modules
# -----------------------------
# Adjust these imports to your actual module names.
# They must provide the classes shown in your .pyi:
#   - ResetRequest, ResetResponse, StepRequest, StepResponse
#   - Observation, Action
#   - ActionType enum values: DRAW_STOCK, DRAW_DISCARD, DISCARD, KNOCK, GIN
#
# Example:
#   import gin_pb2 as pb
#   import gin_pb2_grpc as pb_grpc
#
# If these imports fail, fix the names to match your build output.
try:
    import ginrl_pb2 as pb  # type: ignore
    import ginrl_pb2_grpc as pb_grpc # type: ignore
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
# We choose a simple, explicit mapping.
#
# There are 5 action types in your .pyi:
#   DRAW_STOCK, DRAW_DISCARD, DISCARD, KNOCK, GIN
#
# Legal actions provided by the server are Action(type, card_id).
# For DISCARD/KNOCK, card_id is the card being discarded (0..51).
# For GIN, your .pyi says card_id is used for discard/knock/gin, otherwise -1.
#
# Mapping:
#   0: DRAW_STOCK
#   1: DRAW_DISCARD
#   2..53:  DISCARD(card_id=0..51)
#   54..105: KNOCK(card_id=0..51)
#   106: GIN
#
# Total actions = 107
N_CARDS = 52
ACTION_DRAW_STOCK = 0
ACTION_DRAW_DISCARD = 1
ACTION_DISCARD_BASE = 2
ACTION_KNOCK_BASE = ACTION_DISCARD_BASE + N_CARDS  # 54
ACTION_GIN_BASE = ACTION_KNOCK_BASE + N_CARDS           # 106
N_ACTIONS = ACTION_GIN_BASE + N_CARDS # 158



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
    """Create a boolean mask over N_ACTIONS where True indicates legal."""
    mask = np.zeros(N_ACTIONS, dtype=np.bool_)
    for a in legal:
        mask[action_to_index(a)] = True
    return mask


# -----------------------------
# Observation encoding
# -----------------------------
# Your Observation provides:
#   to_act, phase, stock_count, discard_top, discard_count
#   hand_p0, hand_p1 (visibility depends on include_private)
#
# We train P0 only and encode only from P0's turn (obs.to_act == 0).
# We assume include_private=False so opponent hand is hidden.
#
# Encoding:
#   - hand presence: 52-dim binary
#   - discard_top: 52-dim one-hot (all zeros if -1)
#   - scalars: phase, stock_count, discard_count
#
# Total obs_dim = 52 + 52 + 3 = 107

OBS_HAND_DIM = 52
OBS_DISCARD_DIM = 52
OBS_SCALAR_DIM = 3
OBS_DIM = OBS_HAND_DIM + OBS_DISCARD_DIM + OBS_SCALAR_DIM


def encode_obs_p0(obs: pb.Observation) -> np.ndarray:
    """
    Encode an observation for P0.

    NOTE: This assumes obs.hand_p0 is present/meaningful when obs.to_act == 0.
    If your server hides hand_p0 when to_act != 0 and include_private=False,
    that's fine: we only call this on P0 turns.
    """
    hand = np.zeros(N_CARDS, dtype=np.float32)
    for cid in list(obs.hand_p0):
        if 0 <= int(cid) < N_CARDS:
            hand[int(cid)] = 1.0

    discard = np.zeros(N_CARDS, dtype=np.float32)
    if int(obs.discard_top) != -1 and 0 <= int(obs.discard_top) < N_CARDS:
        discard[int(obs.discard_top)] = 1.0

    scalars = np.array(
        [
            float(obs.phase) / 2.0,                 # phase in {0,1,2}
            float(obs.stock_count) / 31.0,          # rough normalization
            float(obs.discard_count) / 31.0,
            ],
        dtype=np.float32,
    )

    return np.concatenate([hand, discard, scalars], axis=0)


# -----------------------------
# Reward handling configuration
# -----------------------------

@dataclass(frozen=True)
class RewardConfig:
    """
    Controls how StepResponse.reward is interpreted.

    Set EXACTLY ONE of these to True after you verify a terminal step.
    """
    reward_from_p0_perspective: bool = True
    reward_from_actor_perspective: bool = False


def p0_reward_from_step(
        reward_cfg: RewardConfig,
        reward_from_server: float,
        actor_to_act_before_step: int,
) -> float:
    """
    Convert server reward into P0's perspective reward.

    If server reward is from P0 perspective: return as-is.
    If server reward is for the actor (player_to_act BEFORE step):
      - if actor was P0, keep sign
      - if actor was P1, flip sign (because that reward is "good for P1")
    """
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
    """
    Simple MLP Actor-Critic:
      - actor outputs logits for N_ACTIONS
      - critic outputs V(s)

    We apply action masking outside the network.
    """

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
        """
        obs: [B, obs_dim]
        returns:
          logits: [B, n_actions]
          values: [B]  (state value)
        """
        z = self.shared(obs)
        logits = self.actor(z)
        values = self.critic(z).squeeze(-1)
        return logits, values


def masked_categorical(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.distributions.Categorical:
    """
    Build a categorical distribution over actions with illegal actions masked out.

    logits: [n_actions]
    legal_mask: [n_actions] boolean tensor
    """
    # Replace illegal logits with a large negative number (acts like -inf for softmax).
    neg_inf = torch.finfo(logits.dtype).min
    masked_logits = torch.where(legal_mask, logits, torch.tensor(neg_inf, device=logits.device, dtype=logits.dtype))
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
    """
    Compute GAE advantages and returns for a flat list of transitions.

    Each transition corresponds to ONE P0 decision step.
    Terminal reward is assumed to be included in the last transition of the episode.
    """
    n = len(transitions)
    adv = np.zeros(n, dtype=np.float32)
    rets = np.zeros(n, dtype=np.float32)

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

    # Normalize advantages
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return adv, rets


# -----------------------------
# Opponent policy (baseline)
# -----------------------------

def opponent_policy_dumb(obs: pb.Observation, legal: List[pb.Action]) -> pb.Action:
    """
    Dumb opponent:
      - gin if possible
      - else knock if possible
      - else random legal action
    """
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
# This wrapper assumes your pb_grpc stub exposes methods:
#   Reset(ResetRequest) -> ResetResponse
#   Step(StepRequest) -> StepResponse
#
# If your service names differ, change GinClient accordingly.

class GinClient:
    """Thin gRPC client around your Reset/Step API."""

    def __init__(self, grpc_target: str):
        import grpc  # local import so this file still imports without grpc installed
        self.channel = grpc.insecure_channel(grpc_target)
        self.stub = pb_grpc.GinEnvStub(self.channel)  # adjust class name if needed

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
    # rollout / update
    rollout_steps: int = 4096          # number of P0 decisions per update
    ppo_epochs: int = 4
    minibatch_size: int = 256

    # RL params
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    lr: float = 3e-4

    # misc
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
    """Run PPO updates on a collected rollout."""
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

            logits, values = model(obs_t[mb])  # logits: [B, A], values: [B]
            # Mask logits per-sample
            neg_inf = torch.finfo(logits.dtype).min
            masked_logits = torch.where(mask_t[mb], logits, torch.tensor(neg_inf, device=device, dtype=logits.dtype))

            dist = torch.distributions.Categorical(logits=masked_logits)
            logp = dist.log_prob(act_t[mb])
            entropy = dist.entropy().mean()

            # PPO ratio
            ratio = torch.exp(logp - old_logp_t[mb])

            # Clipped surrogate objective
            unclipped = ratio * adv_t[mb]
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[mb]
            policy_loss = -torch.min(unclipped, clipped).mean()

            # Value loss
            value_loss = 0.5 * (ret_t[mb] - values).pow(2).mean()

            # Approx KL (for logging)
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


def run_training(
        grpc_target: str,
        episodes: int,
        ppo_cfg: PPOConfig,
        reward_cfg: RewardConfig,
        opponent_fn,
        include_private: bool = False,
) -> None:
    """
    Train PPO for a number of episodes.

    We collect transitions ONLY when P0 acts.
    P1 acts using opponent_fn and we do not record those steps.

    Terminal reward handling:
      - If the terminal reward arrives on a P1 step, we attach it to the last P0 transition.
      - This is correct if the terminal reward is a final hand outcome attributable to the whole episode.
    """
    CKPT_DIR = "gin_bot/checkpoints"
    #CKPT_EP_DIR = f"{CKPT_DIR}/opponent_policy_dumb/episodes"
    #CKPT_LATEST = f"{CKPT_DIR}/opponent_policy_dumb/ppo_latest.pt"
    DUMB_LATEST = f"{CKPT_DIR}/opponent_policy_dumb/ppo_latest.pt"
    CKPT_EP_DIR = f"{CKPT_DIR}/opponent_pick_action_heuristic/episodes"
    CKPT_LATEST = f"{CKPT_DIR}/opponent_pick_action_heuristic/ppo_latest.pt"
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(CKPT_EP_DIR, exist_ok=True)

    torch.manual_seed(ppo_cfg.seed)
    np.random.seed(ppo_cfg.seed)
    random.seed(ppo_cfg.seed)

    client = GinClient(grpc_target)

    model = ActorCritic(obs_dim=OBS_DIM, n_actions=N_ACTIONS).to(ppo_cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=ppo_cfg.lr)

    episode_counter = load_latest_model_params(CKPT_LATEST, DUMB_LATEST, model, optimizer, ppo_cfg)

    rollout: List[Transition] = []
    episode_returns: List[float] = []

    def mixed_opponent(obs: pb.Observation, legal: List[pb.Action]) -> pb.Action:
        # Start with lots of dumb to stabilize; slowly anneal to heuristic.
        # p_dumb goes from 0.5 down to 0.1 over 50k episodes (tune as you like).
        t = episode_counter
        p_dumb = max(0.1, 0.5 - (0.4 * (t / 50000.0)))
        if random.random() < p_dumb:
            return opponent_policy_dumb(obs, legal)
        return opponent_fn(obs, legal)  # your heuristic


    def sample_action(obs_vec: np.ndarray, legal: List[pb.Action]) -> Tuple[int, float, float, np.ndarray]:
        """Sample an action index from masked policy. Returns (act_idx, logp, value, mask)."""
        model.eval()
        with torch.no_grad():
            obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=ppo_cfg.device).unsqueeze(0)
            logits, value = model(obs_t)
            logits = logits.squeeze(0)  # [A]

            mask_np = legal_mask_from_actions(legal)
            mask_t = torch.tensor(mask_np, dtype=torch.bool, device=ppo_cfg.device)

            dist = masked_categorical(logits, mask_t)
            act = dist.sample()
            logp = dist.log_prob(act)
            return int(act.item()), float(logp.item()), float(value.item()), mask_np

    while episode_counter < episodes:
        episode_seed = ppo_cfg.seed + episode_counter + 1
        session_id, obs, legal = client.reset(seed=episode_seed, include_private=include_private)

        # Track which rollout index is "the last P0 action" in this episode
        last_p0_transition_index: Optional[int] = None
        ep_return_p0 = 0.0

        done = False
        while not done:
            to_act_before = int(obs.to_act)

            if to_act_before == 0:
                # P0 decision => record for PPO
                obs_vec = encode_obs_p0(obs)
                act_idx, logp, value, mask_np = sample_action(obs_vec, legal)
                chosen_action = index_to_action(act_idx)

                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=chosen_action,
                    include_private=include_private,
                )

                # Convert server reward to P0 perspective
                reward_p0 = p0_reward_from_step(reward_cfg, reward_raw, actor_to_act_before_step=to_act_before)

                # Terminal-only reward expected; often 0 until done=True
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
                # P1 acts using opponent policy; do NOT record transitions
                opp_action = mixed_opponent(obs, legal)
                next_obs, reward_raw, done, info, next_legal = client.step(
                    session_id=session_id,
                    action=opp_action,
                    include_private=include_private,
                )

                # If terminal reward arrives here, attach to last P0 transition
                if done and last_p0_transition_index is not None:
                    reward_p0 = p0_reward_from_step(reward_cfg, reward_raw, actor_to_act_before_step=to_act_before)
                    rollout[last_p0_transition_index].reward += reward_p0
                    rollout[last_p0_transition_index].done = True
                    ep_return_p0 += reward_p0

                obs, legal = next_obs, next_legal

            # If rollout is big enough, update PPO
            if len(rollout) >= ppo_cfg.rollout_steps:
                model.train()
                batch = rollout[:ppo_cfg.rollout_steps]
                adv, rets = compute_gae(batch, gamma=ppo_cfg.gamma, lam=ppo_cfg.gae_lambda)
                stats = ppo_update(model, optimizer, batch, adv, rets, ppo_cfg)
                # ✅ Keep leftovers instead of clearing everything, so last_p0_transition_index stays valid.
                consumed = ppo_cfg.rollout_steps
                rollout = rollout[consumed:]


                # If we were tracking an index into rollout, shift it by what we consumed.
                if last_p0_transition_index is not None:
                    last_p0_transition_index -= consumed
                    if last_p0_transition_index < 0:
                        # We consumed it; safest is to stop trying to attach terminal reward later.
                        last_p0_transition_index = None


                avg_ep = float(np.mean(episode_returns[-50:])) if episode_returns else 0.0
                print(
                    f"[update] episodes={episode_counter} "
                    f"avg_return_last50={avg_ep:.2f} "
                    f"policy_loss={stats['policy_loss']:.3f} "
                    f"value_loss={stats['value_loss']:.3f} "
                    f"entropy={stats['entropy']:.3f} "
                    f"kl={stats['approx_kl']:.4f}"
                )
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "episode": episode_counter,
                    },
                    CKPT_LATEST,
                )
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "episode": episode_counter,
                    },
                    f"{CKPT_EP_DIR}/ppo_ep_{episode_counter}.pt",
                )

        episode_returns.append(ep_return_p0)
        episode_counter += 1

        if episode_counter % 50 == 0:
            avg50 = float(np.mean(episode_returns[-50:]))
            print(f"[episode] {episode_counter} avg_return_last50={avg50:.2f}")

    # Final update if leftover rollout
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
        episode_counter = ckpt["episode"]
        print(f"Resumed from checkpoint at episode {episode_counter}")
    elif os.path.exists(DUMB_LATEST):
        ckpt = torch.load(DUMB_LATEST, map_location=ppo_cfg.device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        last_dumb_episode = ckpt["episode"]
        episode_counter = 0
        print(f"Beginning New Curriculum with latest params from opponent_policy_dumb episode {last_dumb_episode}")


        ...

    else:
        episode_counter = 0

    return episode_counter


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grpc_target", type=str, required=True, help="gRPC target like localhost:50051")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--include_private", action="store_true", help="If set, server includes both hands (NOT fair).")

    # Reward semantics toggle (set exactly one)
    parser.add_argument("--reward_p0_perspective", action="store_true", help="Reward is always from P0 perspective.")
    parser.add_argument("--reward_actor_perspective", action="store_true", help="Reward is for actor before step.")

    args = parser.parse_args()

    # Default: assume P0 perspective unless user overrides.
    reward_cfg = RewardConfig(
        reward_from_p0_perspective=bool(args.reward_p0_perspective or not args.reward_actor_perspective),
        reward_from_actor_perspective=bool(args.reward_actor_perspective),
    )

    ppo_cfg = PPOConfig(device=args.device)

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
