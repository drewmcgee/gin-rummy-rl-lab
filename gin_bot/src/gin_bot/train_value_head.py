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
)


def _explained_variance(target: np.ndarray, pred: np.ndarray) -> float:
    var_y = float(np.var(target))
    if var_y <= 1e-8:
        return 0.0
    return 1.0 - float(np.var(target - pred)) / var_y


def _build_targets(data: np.lib.npyio.NpzFile, args: argparse.Namespace) -> np.ndarray:
    if args.value_target == "score":
        return data[args.score_key].astype(np.float32)
    if args.value_target == "fixed":
        return data[args.fixed_key].astype(np.float32)
    if args.value_target == "q_mean":
        if args.q_values_key not in data or args.q_counts_key not in data:
            if args.q_fallback == "score":
                return data[args.score_key].astype(np.float32)
            if args.q_fallback == "fixed":
                return data[args.fixed_key].astype(np.float32)
            raise ValueError("q_mean requested but q_values/q_counts missing.")
        q_actions = data[args.q_actions_key] if args.q_actions_key in data else None
        q_values = data[args.q_values_key]
        q_counts = data[args.q_counts_key]
        if q_values.shape[0] != data[args.obs_key].shape[0]:
            if args.q_fallback == "score":
                return data[args.score_key].astype(np.float32)
            if args.q_fallback == "fixed":
                return data[args.fixed_key].astype(np.float32)
            raise ValueError(
                f"q_mean requested but q_values len {q_values.shape[0]} != obs len {data[args.obs_key].shape[0]}"
            )
        out = np.zeros((q_values.shape[0],), dtype=np.float32)
        for i in range(q_values.shape[0]):
            count = int(q_counts[i])
            if count > 0:
                out[i] = float(np.mean(q_values[i, :count]))
            else:
                out[i] = 0.0
        return out
    raise ValueError(f"Unknown value_target {args.value_target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train value head on PIMC dataset shards.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Directory with pimc_shard_*.npz files.")
    parser.add_argument("--out_dir", type=str, required=True, help="Base output directory for checkpoint.")
    parser.add_argument("--experiment_name", type=str, required=True, help="Experiment name for checkpoint naming.")
    parser.add_argument("--init_checkpoint", type=str, required=True, help="Policy checkpoint to warm start from.")
    parser.add_argument("--epochs", type=int, default=3, help="Value epochs.")
    parser.add_argument("--batch_size", type=int, default=512, help="Value batch size.")
    parser.add_argument("--lr", type=float, default=3e-4, help="Value learning rate.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for training.")
    parser.add_argument("--model_hidden", type=int, default=512, help="Hidden size.")
    parser.add_argument("--model_layers", type=int, default=3, help="Number of hidden layers.")
    parser.add_argument("--value_head_layers", type=int, default=1, help="Number of layers in value head MLP.")
    parser.add_argument("--value_head_hidden", type=int, default=0, help="Hidden size for value head (0 = model_hidden).")
    parser.add_argument("--tb_dir", type=str, default="", help="TensorBoard output dir (defaults to <out_dir>/<experiment>/tb).")
    parser.add_argument("--obs_key", type=str, default="obs_644", help="Observation key in dataset (obs or obs_644).")
    parser.add_argument("--obs_dim", type=int, default=OBS_DIM, help="Observation dimension for the model.")
    parser.add_argument("--value_target", type=str, default="score", choices=["score", "fixed", "q_mean"], help="Target for value regression.")
    parser.add_argument("--score_key", type=str, default="score", help="Score key in dataset.")
    parser.add_argument("--fixed_key", type=str, default="fixed", help="Fixed outcome key in dataset.")
    parser.add_argument("--q_actions_key", type=str, default="q_actions", help="Q-actions key in dataset.")
    parser.add_argument("--q_values_key", type=str, default="q_values", help="Q-values key in dataset.")
    parser.add_argument("--q_counts_key", type=str, default="q_counts", help="Q-counts key in dataset.")
    parser.add_argument("--q_fallback", type=str, default="score", choices=["score", "fixed", "error"], help="Fallback target when q_values are missing or mismatched.")
    parser.add_argument("--train_shared", type=int, default=0, help="Train shared trunk (default 0).")
    parser.add_argument("--val_shards", type=int, default=0, help="Number of shards to hold out for validation.")
    parser.add_argument("--patience", type=int, default=3, help="Early stop patience on val loss.")
    args = parser.parse_args()

    dataset_paths = sorted(glob.glob(os.path.join(args.dataset_dir, "pimc_shard_*.npz")))
    if not dataset_paths:
        raise FileNotFoundError(f"No pimc_shard_*.npz files found in {args.dataset_dir}")

    model = ActorCritic(
        obs_dim=int(args.obs_dim),
        n_actions=56,
        hidden=int(args.model_hidden),
        layers=int(args.model_layers),
        value_head_layers=int(args.value_head_layers),
        value_head_hidden=(int(args.value_head_hidden) if int(args.value_head_hidden) > 0 else int(args.model_hidden)),
    ).to(args.device)

    load_latest_model_allow_obs_expansion(
        args.init_checkpoint,
        model,
        optimizer=torch.optim.Adam(model.parameters(), lr=args.lr),
        device=args.device,
    )
    print(f"[value_head] loaded init checkpoint {args.init_checkpoint}")

    for param in model.actor.parameters():
        param.requires_grad = False
    if int(args.train_shared) == 0:
        for param in model.shared.parameters():
            param.requires_grad = False

    exp_dir = os.path.join(args.out_dir, args.experiment_name)
    os.makedirs(exp_dir, exist_ok=True)
    tb_dir = args.tb_dir or os.path.join(exp_dir, "tb")
    writer = SummaryWriter(tb_dir)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    global_step = 0

    val_paths = []
    if int(args.val_shards) > 0 and len(dataset_paths) > int(args.val_shards):
        val_paths = dataset_paths[-int(args.val_shards):]
        dataset_paths = dataset_paths[:-int(args.val_shards)]
    print(f"[value_head] shards={len(dataset_paths) + len(val_paths)}")
    if val_paths:
        print(f"[value_head] train_shards={len(dataset_paths)} val_shards={len(val_paths)}")
    for ep in range(int(args.epochs)):
        total_loss = 0.0
        total_steps = 0
        all_targets = []
        all_preds = []
        for path in dataset_paths:
            data = np.load(path)
            obs = data[args.obs_key]
            targets = _build_targets(data, args)

            idxs = np.arange(len(obs))
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), int(args.batch_size)):
                batch_idx = idxs[start:start + int(args.batch_size)]
                obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                target_t = torch.tensor(targets[batch_idx], dtype=torch.float32, device=args.device)

                _logits, values = model(obs_t)
                loss = torch.nn.functional.mse_loss(values, target_t)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += float(loss.item())
                total_steps += 1
                global_step += 1
                writer.add_scalar("train/batch_loss", float(loss.item()), global_step)

                all_targets.append(target_t.detach().cpu().numpy())
                all_preds.append(values.detach().cpu().numpy())

        avg_loss = total_loss / max(total_steps, 1)
        targets_np = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.float32)
        preds_np = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.float32)
        ev = _explained_variance(targets_np, preds_np) if targets_np.size else 0.0
        print(f"[value_head] epoch={ep+1}/{int(args.epochs)} loss={avg_loss:.4f} ev={ev:.4f}")
        writer.add_scalar("train/epoch_loss", avg_loss, ep + 1)
        writer.add_scalar("train/explained_variance", ev, ep + 1)

        if val_paths:
            model.eval()
            val_loss = 0.0
            val_steps = 0
            val_targets = []
            val_preds = []
            with torch.no_grad():
                for path in val_paths:
                    data = np.load(path)
                    obs = data[args.obs_key]
                    targets = _build_targets(data, args)
                    idxs = np.arange(len(obs))
                    for start in range(0, len(idxs), int(args.batch_size)):
                        batch_idx = idxs[start:start + int(args.batch_size)]
                        obs_t = torch.tensor(obs[batch_idx], dtype=torch.float32, device=args.device)
                        target_t = torch.tensor(targets[batch_idx], dtype=torch.float32, device=args.device)
                        _logits, values = model(obs_t)
                        loss = torch.nn.functional.mse_loss(values, target_t)
                        val_loss += float(loss.item())
                        val_steps += 1
                        val_targets.append(target_t.detach().cpu().numpy())
                        val_preds.append(values.detach().cpu().numpy())
            model.train()
            val_avg = val_loss / max(val_steps, 1)
            val_targets_np = np.concatenate(val_targets) if val_targets else np.array([], dtype=np.float32)
            val_preds_np = np.concatenate(val_preds) if val_preds else np.array([], dtype=np.float32)
            val_ev = _explained_variance(val_targets_np, val_preds_np) if val_targets_np.size else 0.0
            writer.add_scalar("val/epoch_loss", val_avg, ep + 1)
            writer.add_scalar("val/explained_variance", val_ev, ep + 1)
            print(f"[value_head] epoch={ep+1} val_loss={val_avg:.4f} val_ev={val_ev:.4f}")
            if ep == 0:
                best_val = val_avg
                bad_epochs = 0
            else:
                if val_avg < best_val:
                    best_val = val_avg
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= int(args.patience):
                        print(f"[value_head] early stop at epoch {ep+1}")
                        break

    ckpt_name = f"{args.experiment_name}_value_head.pt"
    out_path = os.path.join(exp_dir, ckpt_name)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "obs_dim": int(args.obs_dim),
            "n_actions": 56,
            "hidden": int(args.model_hidden),
            "layers": int(args.model_layers),
        },
        out_path,
    )
    print(f"[value_head] saved {out_path}")


if __name__ == "__main__":
    main()
