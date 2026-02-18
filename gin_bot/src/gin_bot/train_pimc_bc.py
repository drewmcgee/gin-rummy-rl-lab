#!/usr/bin/env python3
import argparse
import glob
import os
from typing import List

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from gin_bot.minimal_ppo_gin_bot import (
    ActorCritic,
    load_latest_model_allow_obs_expansion,
    OBS_DIM,
    N_ACTIONS,
    masked_cross_entropy,
)


def _soft_target_loss(
    logits: torch.Tensor,
    mask: torch.Tensor,
    q_actions: torch.Tensor,
    q_values: torch.Tensor,
    q_counts: torch.Tensor,
    fallback_act: torch.Tensor,
    temp: float,
) -> torch.Tensor:
    # Mask illegal actions.
    neg_inf = torch.finfo(logits.dtype).min
    masked_logits = torch.where(mask, logits, torch.tensor(neg_inf, device=logits.device, dtype=logits.dtype))
    log_probs = torch.log_softmax(masked_logits, dim=-1)

    target = torch.zeros_like(logits)
    batch = logits.shape[0]
    for i in range(batch):
        count = int(q_counts[i].item())
        if count <= 0:
            target[i, int(fallback_act[i].item())] = 1.0
            continue
        acts = q_actions[i, :count]
        vals = q_values[i, :count] / max(temp, 1e-6)
        probs = torch.softmax(vals, dim=0)
        target[i, acts] = probs

    loss = -(target * log_probs).sum(dim=-1)
    return loss.mean()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BC model on PIMC dataset shards.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Directory with pimc_shard_*.npz files.")
    parser.add_argument("--out_dir", type=str, required=True, help="Base output directory for checkpoint.")
    parser.add_argument("--experiment_name", type=str, required=True, help="Experiment name for checkpoint naming.")
    parser.add_argument("--init_checkpoint", type=str, default="", help="Optional checkpoint to warm start from.")
    parser.add_argument("--epochs", type=int, default=3, help="BC epochs.")
    parser.add_argument("--batch_size", type=int, default=512, help="BC batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="BC learning rate.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for training.")
    parser.add_argument("--model_hidden", type=int, default=512, help="Hidden size.")
    parser.add_argument("--model_layers", type=int, default=3, help="Number of hidden layers.")
    parser.add_argument("--tb_dir", type=str, default="", help="TensorBoard output dir (defaults to <out_dir>/<experiment>/tb).")
    parser.add_argument("--val_shards", type=int, default=0, help="Number of shards to hold out for validation.")
    parser.add_argument("--patience", type=int, default=2, help="Early stop patience on val loss.")
    parser.add_argument("--final_train_full", type=int, default=1, help="Train one final epoch on full data after early stop.")
    parser.add_argument("--soft_targets", type=int, default=0, help="Use q_values soft targets when present.")
    parser.add_argument("--soft_temp", type=float, default=1.0, help="Soft target temperature.")
    parser.add_argument("--ckpt_suffix", type=str, default="", help="Checkpoint suffix override.")
    parser.add_argument("--obs_key", type=str, default="obs", help="Observation key in dataset (obs or obs_644).")
    parser.add_argument("--obs_dim", type=int, default=OBS_DIM, help="Observation dimension for the model.")
    parser.add_argument("--act_key", type=str, default="act", help="Action key in dataset (act or act_os).")
    parser.add_argument("--mask_key", type=str, default="mask", help="Mask key in dataset (mask or mask_os).")
    parser.add_argument("--n_actions", type=int, default=N_ACTIONS, help="Number of actions for the model.")
    parser.add_argument("--q_actions_key", type=str, default="q_actions", help="Q-actions key in dataset.")
    parser.add_argument("--q_values_key", type=str, default="q_values", help="Q-values key in dataset.")
    parser.add_argument("--q_counts_key", type=str, default="q_counts", help="Q-counts key in dataset.")
    args = parser.parse_args()

    dataset_paths = sorted(glob.glob(os.path.join(args.dataset_dir, "pimc_shard_*.npz")))
    if not dataset_paths:
        raise FileNotFoundError(f"No pimc_shard_*.npz files found in {args.dataset_dir}")

    model = ActorCritic(
        obs_dim=int(args.obs_dim),
        n_actions=int(args.n_actions),
        hidden=int(args.model_hidden),
        layers=int(args.model_layers),
    ).to(args.device)

    if args.init_checkpoint:
        load_latest_model_allow_obs_expansion(args.init_checkpoint, model, optimizer=torch.optim.Adam(model.parameters(), lr=args.lr), device=args.device)
        print(f"[pimc_bc] loaded init checkpoint {args.init_checkpoint}")

    exp_dir = os.path.join(args.out_dir, args.experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    tb_dir = args.tb_dir or os.path.join(exp_dir, "tb")
    writer = SummaryWriter(tb_dir)

    print(f"[pimc_bc] shards={len(dataset_paths)}")
    val_paths: List[str] = []
    if int(args.val_shards) > 0 and len(dataset_paths) > int(args.val_shards):
        val_paths = dataset_paths[-int(args.val_shards):]
        dataset_paths = dataset_paths[:-int(args.val_shards)]
        print(f"[pimc_bc] train_shards={len(dataset_paths)} val_shards={len(val_paths)}")
    # Inline BC loop to log loss to TensorBoard.
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    global_step = 0
    best_val = None
    bad_epochs = 0
    for ep in range(int(args.epochs)):
        total_loss = 0.0
        total_steps = 0
        for path in dataset_paths:
            data = np.load(path)
            obs = data[args.obs_key]
            act = data[args.act_key]
            mask = data[args.mask_key]
            q_actions = data[args.q_actions_key] if int(args.soft_targets) > 0 and args.q_actions_key in data else None
            q_values = data[args.q_values_key] if int(args.soft_targets) > 0 and args.q_values_key in data else None
            q_counts = data[args.q_counts_key] if int(args.soft_targets) > 0 and args.q_counts_key in data else None
            if int(args.soft_targets) > 0 and (q_actions is None or q_values is None or q_counts is None):
                raise ValueError(f"Soft targets requested but q_values missing in {path}")

            idxs = np.arange(len(obs))
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), int(args.batch_size)):
                batch_idx = idxs[start:start + int(args.batch_size)]
                obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                act_t = torch.tensor(act[batch_idx], dtype=torch.long, device=args.device)
                mask_t = torch.tensor(mask[batch_idx], dtype=torch.bool, device=args.device)
                valid = act_t >= 0
                if not torch.any(valid):
                    continue
                obs_t = obs_t[valid]
                act_t = act_t[valid]
                mask_t = mask_t[valid]

                logits, _values = model(obs_t)
                if int(args.soft_targets) > 0:
                    q_actions_t = torch.tensor(q_actions[batch_idx][valid.cpu().numpy()], dtype=torch.long, device=args.device)
                    q_values_t = torch.tensor(q_values[batch_idx][valid.cpu().numpy()], dtype=torch.float32, device=args.device)
                    q_counts_t = torch.tensor(q_counts[batch_idx][valid.cpu().numpy()], dtype=torch.long, device=args.device)
                    loss = _soft_target_loss(logits, mask_t, q_actions_t, q_values_t, q_counts_t, act_t, float(args.soft_temp))
                else:
                    loss = masked_cross_entropy(logits, mask_t, act_t)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += float(loss.item())
                total_steps += 1
                global_step += 1
                writer.add_scalar("train/batch_loss", float(loss.item()), global_step)

        avg_loss = total_loss / max(total_steps, 1)
        print(f"[pimc_bc] epoch={ep+1}/{int(args.epochs)} loss={avg_loss:.4f}")
        writer.add_scalar("train/epoch_loss", avg_loss, ep + 1)

        if val_paths:
            model.eval()
            val_loss = 0.0
            val_steps = 0
            with torch.no_grad():
                for path in val_paths:
                    data = np.load(path)
                    obs = data[args.obs_key]
                    act = data[args.act_key]
                    mask = data[args.mask_key]
                    q_actions = data[args.q_actions_key] if int(args.soft_targets) > 0 and args.q_actions_key in data else None
                    q_values = data[args.q_values_key] if int(args.soft_targets) > 0 and args.q_values_key in data else None
                    q_counts = data[args.q_counts_key] if int(args.soft_targets) > 0 and args.q_counts_key in data else None
                    if int(args.soft_targets) > 0 and (q_actions is None or q_values is None or q_counts is None):
                        raise ValueError(f"Soft targets requested but q_values missing in {path}")
                    idxs = np.arange(len(obs))
                    for start in range(0, len(idxs), int(args.batch_size)):
                        batch_idx = idxs[start:start + int(args.batch_size)]
                        obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                        act_t = torch.tensor(act[batch_idx], dtype=torch.long, device=args.device)
                        mask_t = torch.tensor(mask[batch_idx], dtype=torch.bool, device=args.device)
                        valid = act_t >= 0
                        if not torch.any(valid):
                            continue
                        obs_t = obs_t[valid]
                        act_t = act_t[valid]
                        mask_t = mask_t[valid]
                        logits, _values = model(obs_t)
                        if int(args.soft_targets) > 0:
                            q_actions_t = torch.tensor(q_actions[batch_idx][valid.cpu().numpy()], dtype=torch.long, device=args.device)
                            q_values_t = torch.tensor(q_values[batch_idx][valid.cpu().numpy()], dtype=torch.float32, device=args.device)
                            q_counts_t = torch.tensor(q_counts[batch_idx][valid.cpu().numpy()], dtype=torch.long, device=args.device)
                            loss = _soft_target_loss(logits, mask_t, q_actions_t, q_values_t, q_counts_t, act_t, float(args.soft_temp))
                        else:
                            loss = masked_cross_entropy(logits, mask_t, act_t)
                        val_loss += float(loss.item())
                        val_steps += 1
            model.train()
            val_avg = val_loss / max(val_steps, 1)
            writer.add_scalar("val/epoch_loss", val_avg, ep + 1)
            print(f"[pimc_bc] epoch={ep+1} val_loss={val_avg:.4f}")
            if best_val is None or val_avg < best_val:
                best_val = val_avg
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= int(args.patience):
                    print(f"[pimc_bc] early stop at epoch {ep+1}")
                    break
    if int(args.final_train_full) > 0 and val_paths:
        print("[pimc_bc] final_train_full=1 (one epoch on full data)")
        full_paths = dataset_paths + val_paths
        total_loss = 0.0
        total_steps = 0
        for path in full_paths:
            data = np.load(path)
            obs = data[args.obs_key]
            act = data[args.act_key]
            mask = data[args.mask_key]
            q_actions = data[args.q_actions_key] if int(args.soft_targets) > 0 and args.q_actions_key in data else None
            q_values = data[args.q_values_key] if int(args.soft_targets) > 0 and args.q_values_key in data else None
            q_counts = data[args.q_counts_key] if int(args.soft_targets) > 0 and args.q_counts_key in data else None
            if int(args.soft_targets) > 0 and (q_actions is None or q_values is None or q_counts is None):
                raise ValueError(f"Soft targets requested but q_values missing in {path}")
            idxs = np.arange(len(obs))
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), int(args.batch_size)):
                batch_idx = idxs[start:start + int(args.batch_size)]
                obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                act_t = torch.tensor(act[batch_idx], dtype=torch.long, device=args.device)
                mask_t = torch.tensor(mask[batch_idx], dtype=torch.bool, device=args.device)
                valid = act_t >= 0
                if not torch.any(valid):
                    continue
                obs_t = obs_t[valid]
                act_t = act_t[valid]
                mask_t = mask_t[valid]
                logits, _values = model(obs_t)
                if int(args.soft_targets) > 0:
                    q_actions_t = torch.tensor(q_actions[batch_idx][valid.cpu().numpy()], dtype=torch.long, device=args.device)
                    q_values_t = torch.tensor(q_values[batch_idx][valid.cpu().numpy()], dtype=torch.float32, device=args.device)
                    q_counts_t = torch.tensor(q_counts[batch_idx][valid.cpu().numpy()], dtype=torch.long, device=args.device)
                    loss = _soft_target_loss(logits, mask_t, q_actions_t, q_values_t, q_counts_t, act_t, float(args.soft_temp))
                else:
                    loss = masked_cross_entropy(logits, mask_t, act_t)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
                total_steps += 1
        avg_loss = total_loss / max(total_steps, 1)
        print(f"[pimc_bc] final_full_epoch loss={avg_loss:.4f}")
        writer.add_scalar("train/final_full_epoch_loss", avg_loss, global_step + 1)

    writer.close()

    if args.ckpt_suffix:
        suffix = args.ckpt_suffix
    else:
        suffix = "pimc_bc_soft" if int(args.soft_targets) > 0 else "pimc_bc"
    ckpt_path = os.path.join(exp_dir, f"{args.experiment_name}_{suffix}.pt")
    torch.save({"model_state_dict": model.state_dict(), "episode": 0}, ckpt_path)
    print(f"[pimc_bc] saved {ckpt_path}")


if __name__ == "__main__":
    main()
