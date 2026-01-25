#!/usr/bin/env python3
import argparse
import glob
import os
import random
from typing import List, Sequence, Tuple

import numpy as np

from gin_bot.minimal_ppo_gin_bot import N_ACTIONS, N_CARDS, OBS_HAND_DIM, OBS_DISCARD_TOP_DIM, OBS_DISCARD_PILE_DIM
from gin_bot.minimal_ppo_gin_bot import OBS_OPP_DISCARD_DIM, OBS_OPP_PICKUP_DIM, OBS_SCALAR_DIM, OBS_DEADWOOD_DIM
from gin_bot.minimal_ppo_gin_bot import OBS_IN_MELD_DIM, OBS_IN_PAIR_DIM, OBS_IN_RUN2_DIM


def _card_id_to_rank_suit(card_id: int) -> Tuple[int, int]:
    rank = card_id % 13
    suit = card_id // 13
    return rank, suit


def _apply_suit_perm_to_card(card_id: int, suit_perm: Sequence[int]) -> int:
    rank, suit = _card_id_to_rank_suit(card_id)
    new_suit = suit_perm[suit]
    return new_suit * 13 + rank


def _permute_card_block(block: np.ndarray, suit_perm: Sequence[int]) -> np.ndarray:
    out = np.zeros_like(block)
    for card_id in range(N_CARDS):
        new_id = _apply_suit_perm_to_card(card_id, suit_perm)
        out[new_id] = block[card_id]
    return out


def _permute_obs(obs: np.ndarray, suit_perm: Sequence[int]) -> np.ndarray:
    idx = 0
    hand = obs[idx:idx + OBS_HAND_DIM]
    idx += OBS_HAND_DIM
    discard_top = obs[idx:idx + OBS_DISCARD_TOP_DIM]
    idx += OBS_DISCARD_TOP_DIM
    discard_pile = obs[idx:idx + OBS_DISCARD_PILE_DIM]
    idx += OBS_DISCARD_PILE_DIM
    opp_discards = obs[idx:idx + OBS_OPP_DISCARD_DIM]
    idx += OBS_OPP_DISCARD_DIM
    opp_pickups = obs[idx:idx + OBS_OPP_PICKUP_DIM]
    idx += OBS_OPP_PICKUP_DIM
    scalars = obs[idx:idx + OBS_SCALAR_DIM]
    idx += OBS_SCALAR_DIM
    deadwood = obs[idx:idx + OBS_DEADWOOD_DIM]
    idx += OBS_DEADWOOD_DIM
    in_meld = obs[idx:idx + OBS_IN_MELD_DIM]
    idx += OBS_IN_MELD_DIM
    in_pair = obs[idx:idx + OBS_IN_PAIR_DIM]
    idx += OBS_IN_PAIR_DIM
    in_run2 = obs[idx:idx + OBS_IN_RUN2_DIM]
    idx += OBS_IN_RUN2_DIM

    return np.concatenate(
        [
            _permute_card_block(hand, suit_perm),
            _permute_card_block(discard_top, suit_perm),
            _permute_card_block(discard_pile, suit_perm),
            _permute_card_block(opp_discards, suit_perm),
            _permute_card_block(opp_pickups, suit_perm),
            scalars,
            deadwood,
            _permute_card_block(in_meld, suit_perm),
            _permute_card_block(in_pair, suit_perm),
            _permute_card_block(in_run2, suit_perm),
        ],
        axis=0,
    )


def _permute_action(act: int, suit_perm: Sequence[int]) -> int:
    if act == 0 or act == 1:
        return act
    card_id = (act - 2) % N_CARDS
    action_bucket = (act - 2) // N_CARDS  # 0 discard, 1 knock, 2 gin
    new_card = _apply_suit_perm_to_card(card_id, suit_perm)
    return 2 + action_bucket * N_CARDS + new_card


def _permute_legal_mask(mask: np.ndarray, suit_perm: Sequence[int]) -> np.ndarray:
    out = np.zeros_like(mask)
    out[0] = mask[0]
    out[1] = mask[1]
    for action_bucket in range(3):
        base = 2 + action_bucket * N_CARDS
        for card_id in range(N_CARDS):
            new_card = _apply_suit_perm_to_card(card_id, suit_perm)
            out[base + new_card] = mask[base + card_id]
    return out


def _save_aug_shard(
    out_dir: str,
    shard_idx: int,
    obs_buf: List[np.ndarray],
    act_buf: List[int],
    mask_buf: List[np.ndarray],
    ret_score_buf: List[float],
    ret_fixed_buf: List[float],
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"pimc_shard_{shard_idx:05d}.npz")
    np.savez_compressed(
        path,
        obs=np.stack(obs_buf).astype(np.float32, copy=False),
        act=np.array(act_buf, dtype=np.int64),
        mask=np.stack(mask_buf).astype(np.bool_, copy=False),
        ret_score=np.array(ret_score_buf, dtype=np.float32),
        ret_fixed=np.array(ret_fixed_buf, dtype=np.float32),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Suit-permutation augmentation for PIMC dataset shards.")
    parser.add_argument("--dataset_dir", type=str, required=True, help="Input directory with pimc_shard_*.npz.")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for augmented shards.")
    parser.add_argument("--perms_per_transition", type=int, default=3, help="Number of random suit perms per transition.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (0 = random).")
    parser.add_argument("--shard_size", type=int, default=50000, help="Transitions per output shard.")
    parser.add_argument("--include_original", type=int, default=0, help="Also include original transitions.")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.dataset_dir, "pimc_shard_*.npz")))
    if not paths:
        raise FileNotFoundError(f"No pimc_shard_*.npz files found in {args.dataset_dir}")

    rng = random.Random(args.seed if args.seed != 0 else None)
    suit_perms = [
        (a, b, c, d)
        for a in range(4)
        for b in range(4)
        for c in range(4)
        for d in range(4)
        if len({a, b, c, d}) == 4
    ]

    existing = [
        name for name in os.listdir(args.out_dir)
        if name.startswith("pimc_shard_") and name.endswith(".npz")
    ] if os.path.exists(args.out_dir) else []
    shard_idx = 0
    if existing:
        ids = []
        for name in existing:
            stem = name[len("pimc_shard_"):-len(".npz")]
            if stem.isdigit():
                ids.append(int(stem))
        if ids:
            shard_idx = max(ids) + 1

    obs_buf: List[np.ndarray] = []
    act_buf: List[int] = []
    mask_buf: List[np.ndarray] = []
    ret_score_buf: List[float] = []
    ret_fixed_buf: List[float] = []

    for path in paths:
        data = np.load(path)
        obs = data["obs"]
        act = data["act"]
        mask = data["mask"]
        ret_score = data["ret_score"]
        ret_fixed = data["ret_fixed"]

        for i in range(len(obs)):
            if args.include_original:
                obs_buf.append(obs[i])
                act_buf.append(int(act[i]))
                mask_buf.append(mask[i])
                ret_score_buf.append(float(ret_score[i]))
                ret_fixed_buf.append(float(ret_fixed[i]))

            perms = rng.sample(suit_perms, min(args.perms_per_transition, len(suit_perms)))
            for perm in perms:
                obs_buf.append(_permute_obs(obs[i], perm))
                act_buf.append(_permute_action(int(act[i]), perm))
                mask_buf.append(_permute_legal_mask(mask[i], perm))
                ret_score_buf.append(float(ret_score[i]))
                ret_fixed_buf.append(float(ret_fixed[i]))

            if len(obs_buf) >= args.shard_size:
                _save_aug_shard(
                    args.out_dir,
                    shard_idx,
                    obs_buf,
                    act_buf,
                    mask_buf,
                    ret_score_buf,
                    ret_fixed_buf,
                )
                obs_buf = []
                act_buf = []
                mask_buf = []
                ret_score_buf = []
                ret_fixed_buf = []
                shard_idx += 1

    if obs_buf:
        _save_aug_shard(
            args.out_dir,
            shard_idx,
            obs_buf,
            act_buf,
            mask_buf,
            ret_score_buf,
            ret_fixed_buf,
        )


if __name__ == "__main__":
    main()
