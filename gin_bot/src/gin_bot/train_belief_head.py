#!/usr/bin/env python3
import argparse
import glob
import os

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from gin_bot.minimal_ppo_gin_bot import ActorCritic, load_latest_model_allow_obs_expansion


OBS_HAND_DIM = 52
OBS_DISCARD_TOP_DIM = 52
OBS_DISCARD_PILE_DIM = 52
OBS_OPP_DISCARD_DIM = 52
OBS_OPP_PICKUP_DIM = 52

OBS_HAND_START = 0
OBS_DISCARD_TOP_START = OBS_HAND_START + OBS_HAND_DIM
OBS_DISCARD_PILE_START = OBS_DISCARD_TOP_START + OBS_DISCARD_TOP_DIM
OBS_OPP_DISCARD_START = OBS_DISCARD_PILE_START + OBS_DISCARD_PILE_DIM
OBS_OPP_PICKUP_START = OBS_OPP_DISCARD_START + OBS_OPP_DISCARD_DIM


class BeliefMLP(nn.Module):
    def __init__(self, obs_dim: int, hidden: int, layers: int):
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        blocks = [nn.Linear(obs_dim, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            blocks.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        self.shared = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, 52)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = self.shared(obs)
        return self.head(z)


class BeliefHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, layers: int):
        super().__init__()
        if layers < 1:
            raise ValueError("belief_head_layers must be >= 1")
        if layers == 1:
            self.net = nn.Linear(in_dim, 52)
        else:
            blocks = [nn.Linear(in_dim, hidden), nn.Tanh()]
            for _ in range(layers - 2):
                blocks.extend([nn.Linear(hidden, hidden), nn.Tanh()])
            blocks.append(nn.Linear(hidden, 52))
            self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BeliefWithShared(nn.Module):
    def __init__(self, shared: nn.Module, head: nn.Module):
        super().__init__()
        self.shared = shared
        self.head = head

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        z = self.shared(obs)
        return self.head(z)


def _extract_known_pickups(obs_batch: np.ndarray) -> np.ndarray:
    return obs_batch[:, OBS_OPP_PICKUP_START:OBS_OPP_PICKUP_START + OBS_OPP_PICKUP_DIM]


def _extract_unknown_mask(obs_batch: np.ndarray) -> np.ndarray:
    hand = obs_batch[:, OBS_HAND_START:OBS_HAND_START + OBS_HAND_DIM] > 0.5
    discard_top = obs_batch[:, OBS_DISCARD_TOP_START:OBS_DISCARD_TOP_START + OBS_DISCARD_TOP_DIM] > 0.5
    discard_pile = obs_batch[:, OBS_DISCARD_PILE_START:OBS_DISCARD_PILE_START + OBS_DISCARD_PILE_DIM] > 0.5
    known = _extract_known_pickups(obs_batch) > 0.5
    excluded = hand | discard_top | discard_pile
    unknown = ~(excluded | known)
    return unknown.astype(np.float32)


def _apply_hard_constraints(
    probs: torch.Tensor,
    known_mask: torch.Tensor,
    excluded_mask: torch.Tensor,
) -> torch.Tensor:
    probs = torch.where(known_mask > 0.5, torch.ones_like(probs), probs)
    probs = torch.where(excluded_mask > 0.5, torch.zeros_like(probs), probs)
    return probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train belief head to predict opponent hand marginals.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Directory with pimc_shard_*.npz files.")
    parser.add_argument("--out_dir", type=str, required=True, help="Base output directory for checkpoint.")
    parser.add_argument("--experiment_name", type=str, required=True, help="Experiment name for checkpoint naming.")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs.")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for training.")
    parser.add_argument("--model_hidden", type=int, default=512, help="Hidden size.")
    parser.add_argument("--model_layers", type=int, default=3, help="Hidden layer count.")
    parser.add_argument("--belief_head_layers", type=int, default=1, help="Layers in belief head MLP.")
    parser.add_argument("--belief_head_hidden", type=int, default=256, help="Hidden size for belief head.")
    parser.add_argument("--init_checkpoint", type=str, default="", help="Optional checkpoint to reuse shared trunk.")
    parser.add_argument("--freeze_trunk", type=int, default=1, help="Freeze shared trunk when using init_checkpoint.")
    parser.add_argument("--tb_dir", type=str, default="", help="TensorBoard output dir.")
    parser.add_argument("--obs_key", type=str, default="obs", help="Observation key (obs or obs_644).")
    parser.add_argument("--obs_dim", type=int, required=True, help="Observation dimension.")
    parser.add_argument("--opp_hand_key", type=str, default="opp_hand", help="Opponent hand key.")
    parser.add_argument("--known_obs_key", type=str, default="obs", help="Observation key to extract known pickups.")
    parser.add_argument("--known_pos_weight", type=float, default=1.0, help="Extra weight for known opponent pickups.")
    parser.add_argument("--mask_unknown_only", type=int, default=0, help="Train loss on unknown cards only.")
    parser.add_argument("--hard_constraints", type=int, default=0, help="Clamp known/impossible cards before loss.")
    parser.add_argument("--val_shards", type=int, default=0, help="Hold out shards for validation.")
    parser.add_argument("--patience", type=int, default=3, help="Early stop patience on val loss.")
    args = parser.parse_args()

    dataset_paths = sorted(glob.glob(os.path.join(args.dataset_dir, "pimc_shard_*.npz")))
    if not dataset_paths:
        raise FileNotFoundError(f"No pimc_shard_*.npz files found in {args.dataset_dir}")

    val_paths = []
    if int(args.val_shards) > 0 and len(dataset_paths) > int(args.val_shards):
        val_paths = dataset_paths[-int(args.val_shards):]
        dataset_paths = dataset_paths[:-int(args.val_shards)]

    exp_dir = os.path.join(args.out_dir, args.experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    tb_dir = args.tb_dir or os.path.join(exp_dir, "tb")
    writer = SummaryWriter(tb_dir)

    if args.init_checkpoint:
        base = ActorCritic(
            obs_dim=int(args.obs_dim),
            n_actions=56,
            hidden=int(args.model_hidden),
            layers=int(args.model_layers),
        ).to(args.device)
        load_latest_model_allow_obs_expansion(
            args.init_checkpoint,
            base,
            optimizer=torch.optim.Adam(base.parameters(), lr=args.lr),
            device=args.device,
        )
        if int(args.freeze_trunk) > 0:
            for param in base.shared.parameters():
                param.requires_grad = False
        head = BeliefHead(
            in_dim=int(args.model_hidden),
            hidden=int(args.belief_head_hidden),
            layers=int(args.belief_head_layers),
        ).to(args.device)
        model = BeliefWithShared(base.shared, head).to(args.device)
    else:
        model = BeliefMLP(obs_dim=int(args.obs_dim), hidden=int(args.model_hidden), layers=int(args.model_layers)).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    print(f"[belief] shards={len(dataset_paths) + len(val_paths)}")
    if val_paths:
        print(f"[belief] train_shards={len(dataset_paths)} val_shards={len(val_paths)}")

    best_val = None
    bad_epochs = 0
    global_step = 0
    for ep in range(int(args.epochs)):
        model.train()
        total_loss = 0.0
        total_steps = 0
        for path in dataset_paths:
            data = np.load(path)
            obs = data[args.obs_key]
            opp_hand = data[args.opp_hand_key]
            if args.known_pos_weight > 1.0:
                known_obs = data[args.known_obs_key]
                known_mask = _extract_known_pickups(known_obs)
            else:
                known_mask = None
            unknown_mask = _extract_unknown_mask(data[args.known_obs_key]) if int(args.mask_unknown_only) > 0 else None
            if int(args.hard_constraints) > 0:
                known_obs = data[args.known_obs_key]
                known_mask = _extract_known_pickups(known_obs)
                hand = known_obs[:, OBS_HAND_START:OBS_HAND_START + OBS_HAND_DIM] > 0.5
                discard_top = known_obs[:, OBS_DISCARD_TOP_START:OBS_DISCARD_TOP_START + OBS_DISCARD_TOP_DIM] > 0.5
                discard_pile = known_obs[:, OBS_DISCARD_PILE_START:OBS_DISCARD_PILE_START + OBS_DISCARD_PILE_DIM] > 0.5
                excluded_mask = (hand | discard_top | discard_pile).astype(np.float32)
            else:
                excluded_mask = None

            idxs = np.arange(len(obs))
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), int(args.batch_size)):
                batch_idx = idxs[start:start + int(args.batch_size)]
                obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                target_t = torch.tensor(opp_hand[batch_idx], dtype=torch.float32, device=args.device)
                logits = model(obs_t)
                if excluded_mask is not None:
                    km = torch.tensor(known_mask[batch_idx], dtype=torch.float32, device=args.device)
                    em = torch.tensor(excluded_mask[batch_idx], dtype=torch.float32, device=args.device)
                    probs = torch.sigmoid(logits)
                    probs = _apply_hard_constraints(probs, km, em)
                    loss = -(target_t * torch.log(probs + 1e-6) + (1 - target_t) * torch.log(1 - probs + 1e-6))
                else:
                    loss = bce(logits, target_t)
                if known_mask is not None:
                    km = torch.tensor(known_mask[batch_idx], dtype=torch.float32, device=args.device)
                    weight = 1.0 + km * (float(args.known_pos_weight) - 1.0)
                    loss = loss * weight
                if unknown_mask is not None:
                    um = torch.tensor(unknown_mask[batch_idx], dtype=torch.float32, device=args.device)
                    loss = loss * um
                    denom = um.sum().clamp(min=1.0)
                    loss = loss.sum() / denom
                else:
                    loss = loss.mean()

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += float(loss.item())
                total_steps += 1
                global_step += 1
                writer.add_scalar("train/batch_loss", float(loss.item()), global_step)

        avg_loss = total_loss / max(total_steps, 1)
        print(f"[belief] epoch={ep+1}/{int(args.epochs)} loss={avg_loss:.4f}")
        writer.add_scalar("train/epoch_loss", avg_loss, ep + 1)

        if val_paths:
            model.eval()
            val_loss = 0.0
            val_loss_unweighted = 0.0
            val_loss_clamped_all = 0.0
            val_steps = 0
            with torch.no_grad():
                for path in val_paths:
                    data = np.load(path)
                    obs = data[args.obs_key]
                    opp_hand = data[args.opp_hand_key]
                    if args.known_pos_weight > 1.0:
                        known_obs = data[args.known_obs_key]
                        known_mask = _extract_known_pickups(known_obs)
                    else:
                        known_mask = None
                    unknown_mask = _extract_unknown_mask(data[args.known_obs_key]) if int(args.mask_unknown_only) > 0 else None
                    if int(args.hard_constraints) > 0:
                        known_obs = data[args.known_obs_key]
                        known_mask = _extract_known_pickups(known_obs)
                        hand = known_obs[:, OBS_HAND_START:OBS_HAND_START + OBS_HAND_DIM] > 0.5
                        discard_top = known_obs[:, OBS_DISCARD_TOP_START:OBS_DISCARD_TOP_START + OBS_DISCARD_TOP_DIM] > 0.5
                        discard_pile = known_obs[:, OBS_DISCARD_PILE_START:OBS_DISCARD_PILE_START + OBS_DISCARD_PILE_DIM] > 0.5
                        excluded_mask = (hand | discard_top | discard_pile).astype(np.float32)
                    else:
                        excluded_mask = None
                    idxs = np.arange(len(obs))
                    for start in range(0, len(idxs), int(args.batch_size)):
                        batch_idx = idxs[start:start + int(args.batch_size)]
                        obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                        target_t = torch.tensor(opp_hand[batch_idx], dtype=torch.float32, device=args.device)
                        logits = model(obs_t)
                        if excluded_mask is not None:
                            km = torch.tensor(known_mask[batch_idx], dtype=torch.float32, device=args.device)
                            em = torch.tensor(excluded_mask[batch_idx], dtype=torch.float32, device=args.device)
                            probs = torch.sigmoid(logits)
                            probs = _apply_hard_constraints(probs, km, em)
                            loss = -(target_t * torch.log(probs + 1e-6) + (1 - target_t) * torch.log(1 - probs + 1e-6))
                            loss_clamped_all = loss.mean()
                        else:
                            loss = bce(logits, target_t)
                            loss_clamped_all = loss.mean()
                        if unknown_mask is not None:
                            um = torch.tensor(unknown_mask[batch_idx], dtype=torch.float32, device=args.device)
                            loss_unweighted = (loss * um).sum() / um.sum().clamp(min=1.0)
                        else:
                            loss_unweighted = loss.mean()
                        if known_mask is not None:
                            km = torch.tensor(known_mask[batch_idx], dtype=torch.float32, device=args.device)
                            weight = 1.0 + km * (float(args.known_pos_weight) - 1.0)
                            loss = loss * weight
                        if unknown_mask is not None:
                            um = torch.tensor(unknown_mask[batch_idx], dtype=torch.float32, device=args.device)
                            loss = (loss * um).sum() / um.sum().clamp(min=1.0)
                        else:
                            loss = loss.mean()
                        val_loss += float(loss.item())
                        val_loss_unweighted += float(loss_unweighted.item())
                        val_loss_clamped_all += float(loss_clamped_all.item())
                        val_steps += 1
            val_avg = val_loss / max(val_steps, 1)
            val_unweighted_avg = val_loss_unweighted / max(val_steps, 1)
            val_clamped_all_avg = val_loss_clamped_all / max(val_steps, 1)
            writer.add_scalar("val/epoch_loss", val_avg, ep + 1)
            writer.add_scalar("val/epoch_loss_unweighted", val_unweighted_avg, ep + 1)
            writer.add_scalar("val/epoch_loss_clamped_all", val_clamped_all_avg, ep + 1)
            print(f"[belief] epoch={ep+1} val_loss={val_avg:.4f} val_loss_unweighted={val_unweighted_avg:.4f} val_loss_clamped_all={val_clamped_all_avg:.4f}")
            if best_val is None or val_avg < best_val:
                best_val = val_avg
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= int(args.patience):
                    print(f"[belief] early stop at epoch {ep+1}")
                    break

    ckpt_path = os.path.join(exp_dir, f"{args.experiment_name}_belief_head.pt")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "obs_dim": int(args.obs_dim),
            "hidden": int(args.model_hidden),
            "layers": int(args.model_layers),
        },
        ckpt_path,
    )
    print(f"[belief] saved {ckpt_path}")


if __name__ == "__main__":
    main()
