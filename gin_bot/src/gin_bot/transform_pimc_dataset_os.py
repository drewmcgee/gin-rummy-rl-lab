#!/usr/bin/env python3
import argparse
import glob
import os

import numpy as np


def map_act_to_os(act: int) -> int:
    if act == 0:
        return 53  # draw stock
    if act == 1:
        return 52  # draw upcard
    if 2 <= act <= 53:
        return act - 2  # discard card_id
    if 54 <= act <= 157:
        return 55  # knock/gin -> knock
    return -1


def map_q_to_os(q_actions: np.ndarray, q_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    mapped = {}
    for act, val in zip(q_actions, q_values):
        act = int(act)
        if act < 0:
            continue
        act_os = map_act_to_os(act)
        if act_os < 0:
            continue
        prev = mapped.get(act_os)
        if prev is None or val > prev:
            mapped[act_os] = float(val)
    if not mapped:
        return np.full((1,), -1, dtype=np.int64), np.full((1,), 0.0, dtype=np.float32), 0
    acts = np.array(sorted(mapped.keys()), dtype=np.int64)
    vals = np.array([mapped[a] for a in acts], dtype=np.float32)
    return acts, vals, len(acts)


def map_mask_to_os(mask: np.ndarray) -> np.ndarray:
    mask_os = np.zeros(56, dtype=np.float32)
    for idx, val in enumerate(mask):
        if not val:
            continue
        act_os = map_act_to_os(int(idx))
        if act_os >= 0:
            mask_os[act_os] = 1.0
    return mask_os


def main() -> None:
    parser = argparse.ArgumentParser(description="Transform PIMC dataset to OpenSpiel action ids.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Source dataset dir with pimc_shard_*.npz.")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for transformed shards.")
    parser.add_argument("--shard_size", type=int, default=50000, help="Shard size for output.")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.dataset_dir, "pimc_shard_*.npz")))
    if not paths:
        raise FileNotFoundError(f"No pimc_shard_*.npz files found in {args.dataset_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_obs = []
    out_obs_644 = []
    out_act = []
    out_act_os = []
    out_mask = []
    out_mask_os = []
    out_score = []
    out_fixed = []
    out_q_actions_os = []
    out_q_values_os = []
    out_q_counts_os = []
    shard_idx = 0

    for path in paths:
        data = np.load(path)
        obs = data["obs"]
        act = data["act"]
        mask = data["mask"]
        ret_score = data["ret_score"]
        ret_fixed = data["ret_fixed"]
        obs_644 = data["obs_644"] if "obs_644" in data else None
        q_actions = data["q_actions"] if "q_actions" in data else None
        q_values = data["q_values"] if "q_values" in data else None
        q_counts = data["q_counts"] if "q_counts" in data else None

        for i in range(len(act)):
            a = int(act[i])
            if a < 0:
                continue
            a_os = map_act_to_os(a)
            if a_os < 0:
                continue
            out_obs.append(obs[i])
            out_act.append(a)
            out_act_os.append(a_os)
            out_mask.append(mask[i])
            out_mask_os.append(map_mask_to_os(mask[i]))
            out_score.append(float(ret_score[i]))
            out_fixed.append(float(ret_fixed[i]))
            if obs_644 is not None:
                out_obs_644.append(obs_644[i])
            if q_actions is not None and q_values is not None:
                q_act_os, q_val_os, q_count_os = map_q_to_os(q_actions[i], q_values[i])
                out_q_actions_os.append(q_act_os)
                out_q_values_os.append(q_val_os)
                out_q_counts_os.append(q_count_os)

            if len(out_obs) >= int(args.shard_size):
                _save_shard(
                    args.out_dir,
                    shard_idx,
                    out_obs,
                    out_obs_644,
                    out_act,
                    out_act_os,
                    out_mask,
                    out_mask_os,
                    out_score,
                    out_fixed,
                    out_q_actions_os,
                    out_q_values_os,
                    out_q_counts_os,
                )
                shard_idx += 1
                out_obs = []
                out_obs_644 = []
                out_act = []
                out_act_os = []
                out_mask = []
                out_mask_os = []
                out_score = []
                out_fixed = []
                out_q_actions_os = []
                out_q_values_os = []
                out_q_counts_os = []

    if out_obs:
        _save_shard(
            args.out_dir,
            shard_idx,
            out_obs,
            out_obs_644,
            out_act,
            out_act_os,
            out_mask,
            out_mask_os,
            out_score,
            out_fixed,
            out_q_actions_os,
            out_q_values_os,
            out_q_counts_os,
        )


def _save_shard(
    out_dir: str,
    shard_idx: int,
    obs: list[np.ndarray],
    obs_644: list[np.ndarray],
    act: list[int],
    act_os: list[int],
    mask: list[np.ndarray],
    mask_os: list[np.ndarray],
    ret_score: list[float],
    ret_fixed: list[float],
    q_actions_os: list[np.ndarray],
    q_values_os: list[np.ndarray],
    q_counts_os: list[int],
) -> None:
    payload = {
        "obs": np.stack(obs).astype(np.float32, copy=False),
        "act": np.array(act, dtype=np.int64),
        "act_os": np.array(act_os, dtype=np.int64),
        "mask": np.stack(mask).astype(np.float32, copy=False),
        "mask_os": np.stack(mask_os).astype(np.float32, copy=False),
        "ret_score": np.array(ret_score, dtype=np.float32),
        "ret_fixed": np.array(ret_fixed, dtype=np.float32),
    }
    if obs_644:
        payload["obs_644"] = np.stack(obs_644).astype(np.float32, copy=False)
    if q_actions_os:
        max_len = max(len(arr) for arr in q_actions_os)
        padded_actions = np.full((len(q_actions_os), max_len), -1, dtype=np.int64)
        padded_values = np.zeros((len(q_values_os), max_len), dtype=np.float32)
        for i, (acts, vals) in enumerate(zip(q_actions_os, q_values_os)):
            padded_actions[i, : len(acts)] = acts
            padded_values[i, : len(vals)] = vals
        payload["q_actions_os"] = padded_actions
        payload["q_values_os"] = padded_values
        payload["q_counts_os"] = np.array(q_counts_os, dtype=np.int64)
    path = os.path.join(out_dir, f"pimc_shard_{shard_idx:05d}.npz")
    np.savez_compressed(path, **payload)
    print(f"[transform] saved {path} ({len(obs)} rows)")


if __name__ == "__main__":
    main()
