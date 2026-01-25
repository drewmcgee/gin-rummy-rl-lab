#!/usr/bin/env python3
import argparse
import glob
import os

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
    args = parser.parse_args()

    dataset_paths = sorted(glob.glob(os.path.join(args.dataset_dir, "pimc_shard_*.npz")))
    if not dataset_paths:
        raise FileNotFoundError(f"No pimc_shard_*.npz files found in {args.dataset_dir}")

    model = ActorCritic(
        obs_dim=OBS_DIM,
        n_actions=N_ACTIONS,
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
            obs = data["obs"]
            act = data["act"]
            mask = data["mask"]

            idxs = np.arange(len(obs))
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), int(args.batch_size)):
                batch_idx = idxs[start:start + int(args.batch_size)]
                obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                act_t = torch.tensor(act[batch_idx], dtype=torch.long, device=args.device)
                mask_t = torch.tensor(mask[batch_idx], dtype=torch.bool, device=args.device)

                logits, _values = model(obs_t)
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
                    obs = data["obs"]
                    act = data["act"]
                    mask = data["mask"]
                    idxs = np.arange(len(obs))
                    for start in range(0, len(idxs), int(args.batch_size)):
                        batch_idx = idxs[start:start + int(args.batch_size)]
                        obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                        act_t = torch.tensor(act[batch_idx], dtype=torch.long, device=args.device)
                        mask_t = torch.tensor(mask[batch_idx], dtype=torch.bool, device=args.device)
                        logits, _values = model(obs_t)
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
            obs = data["obs"]
            act = data["act"]
            mask = data["mask"]
            idxs = np.arange(len(obs))
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), int(args.batch_size)):
                batch_idx = idxs[start:start + int(args.batch_size)]
                obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                act_t = torch.tensor(act[batch_idx], dtype=torch.long, device=args.device)
                mask_t = torch.tensor(mask[batch_idx], dtype=torch.bool, device=args.device)
                logits, _values = model(obs_t)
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

    ckpt_path = os.path.join(exp_dir, f"{args.experiment_name}_pimc_bc.pt")
    torch.save({"model_state_dict": model.state_dict(), "episode": 0}, ckpt_path)
    print(f"[pimc_bc] saved {ckpt_path}")


if __name__ == "__main__":
    main()
