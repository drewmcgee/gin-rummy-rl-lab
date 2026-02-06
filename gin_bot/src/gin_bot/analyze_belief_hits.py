import argparse
import glob
import os

import numpy as np
import torch

from gin_bot.minimal_ppo_gin_bot import ActorCritic
from gin_bot.train_belief_head import BeliefHead, BeliefWithShared

OBS_HAND_DIM = 52
OBS_DISCARD_TOP_DIM = 52
OBS_DISCARD_PILE_DIM = 52
OBS_OPP_DISCARD_DIM = 52
OBS_OPP_PICKUP_DIM = 52
OBS_SCALAR_DIM = 5

OBS_HAND_START = 0
OBS_DISCARD_TOP_START = OBS_HAND_START + OBS_HAND_DIM
OBS_DISCARD_PILE_START = OBS_DISCARD_TOP_START + OBS_DISCARD_TOP_DIM
OBS_OPP_DISCARD_START = OBS_DISCARD_PILE_START + OBS_DISCARD_PILE_DIM
OBS_OPP_PICKUP_START = OBS_OPP_DISCARD_START + OBS_OPP_DISCARD_DIM
OBS_SCALAR_START = OBS_OPP_PICKUP_START + OBS_OPP_PICKUP_DIM

TURN_COUNT_SCALAR_INDEX = 3


def _bucket_from_turn(turn_count: int) -> int:
    if turn_count <= 5:
        return 0
    if turn_count <= 10:
        return 1
    if turn_count <= 15:
        return 2
    if turn_count <= 20:
        return 3
    if turn_count <= 25:
        return 4
    if turn_count <= 30:
        return 5
    if turn_count <= 35:
        return 6
    if turn_count <= 40:
        return 7
    if turn_count <= 45:
        return 8
    if turn_count <= 50:
        return 9
    return 10


def _bucket_label(bucket_idx: int) -> str:
    return [
        "1-5",
        "6-10",
        "11-15",
        "16-20",
        "21-25",
        "26-30",
        "31-35",
        "36-40",
        "41-45",
        "46-50",
        "51+",
    ][bucket_idx]


def _load_model(
    path: str,
    obs_dim: int,
    model_hidden: int,
    model_layers: int,
    belief_head_layers: int,
    belief_head_hidden: int,
    device: str,
) -> BeliefWithShared:
    base = ActorCritic(
        obs_dim=obs_dim,
        n_actions=56,
        hidden=model_hidden,
        layers=model_layers,
    ).to(device)
    head = BeliefHead(
        in_dim=model_hidden,
        hidden=belief_head_hidden,
        layers=belief_head_layers,
    ).to(device)
    model = BeliefWithShared(base.shared, head).to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze belief head matches by game stage.")
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model_hidden", type=int, default=512)
    parser.add_argument("--model_layers", type=int, default=3)
    parser.add_argument("--belief_head_layers", type=int, default=2)
    parser.add_argument("--belief_head_hidden", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    shard_paths = sorted(glob.glob(os.path.join(args.dataset_dir, "*.npz")))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found in {args.dataset_dir}")

    model = _load_model(
        args.checkpoint,
        obs_dim=644,
        model_hidden=args.model_hidden,
        model_layers=args.model_layers,
        belief_head_layers=args.belief_head_layers,
        belief_head_hidden=args.belief_head_hidden,
        device=args.device,
    )

    bucket_counts = np.zeros(11, dtype=np.int64)
    bucket_known_sum = np.zeros(11, dtype=np.float64)
    bucket_expected_unknown_sum = np.zeros(11, dtype=np.float64)
    bucket_top10_unknown_sum = np.zeros(11, dtype=np.float64)

    for shard_path in shard_paths:
        data = np.load(shard_path)
        obs_422 = data["obs"]
        obs_644 = data["obs_644"]
        opp_hand = data["opp_hand"]

        for start in range(0, obs_644.shape[0], args.batch_size):
            end = min(start + args.batch_size, obs_644.shape[0])
            obs_644_batch = torch.tensor(obs_644[start:end], dtype=torch.float32, device=args.device)
            with torch.no_grad():
                logits = model(obs_644_batch)
                probs = torch.sigmoid(logits).cpu().numpy()

            obs_422_batch = obs_422[start:end]
            opp_hand_batch = opp_hand[start:end]

            hand_mask = obs_422_batch[:, OBS_HAND_START:OBS_DISCARD_TOP_START]
            discard_pile = obs_422_batch[:, OBS_DISCARD_PILE_START:OBS_OPP_DISCARD_START]
            opp_pickups = obs_422_batch[:, OBS_OPP_PICKUP_START:OBS_SCALAR_START]

            impossible = np.clip(hand_mask + discard_pile, 0.0, 1.0)
            unknown_mask = 1.0 - np.clip(impossible + opp_pickups, 0.0, 1.0)
            unknown_mask = np.clip(unknown_mask, 0.0, 1.0)

            known_counts = opp_pickups.sum(axis=1)
            expected_unknown = (probs * opp_hand_batch * unknown_mask).sum(axis=1)

            masked_probs = probs.copy()
            masked_probs[unknown_mask == 0.0] = -1.0
            top10_hits = []
            for row_idx in range(masked_probs.shape[0]):
                row = masked_probs[row_idx]
                if np.all(row < 0):
                    top10_hits.append(0.0)
                    continue
                k = min(10, int(unknown_mask[row_idx].sum()))
                if k == 0:
                    top10_hits.append(0.0)
                    continue
                top_idx = np.argpartition(-row, k - 1)[:k]
                top10_hits.append(float(opp_hand_batch[row_idx, top_idx].sum()))
            top10_hits = np.array(top10_hits, dtype=np.float64)

            turn_scalar = obs_422_batch[:, OBS_SCALAR_START + TURN_COUNT_SCALAR_INDEX]
            turn_counts = np.rint(turn_scalar * 31.0).astype(int)

            for idx in range(turn_counts.shape[0]):
                bucket = _bucket_from_turn(int(turn_counts[idx]))
                bucket_counts[bucket] += 1
                bucket_known_sum[bucket] += known_counts[idx]
                bucket_expected_unknown_sum[bucket] += expected_unknown[idx]
                bucket_top10_unknown_sum[bucket] += top10_hits[idx]

    safe_counts = np.where(bucket_counts == 0, 1, bucket_counts)
    known_avg = bucket_known_sum / safe_counts
    expected_unknown_avg = bucket_expected_unknown_sum / safe_counts
    top10_unknown_avg = bucket_top10_unknown_sum / safe_counts
    max_turn_seen = None
    # Recompute max turn for quick diagnostics
    for shard_path in shard_paths:
        data = np.load(shard_path)
        obs_422 = data["obs"]
        turn_scalar = obs_422[:, OBS_SCALAR_START + TURN_COUNT_SCALAR_INDEX]
        turn_counts = np.rint(turn_scalar * 31.0).astype(int)
        shard_max = int(turn_counts.max())
        max_turn_seen = shard_max if max_turn_seen is None else max(max_turn_seen, shard_max)

    print("[belief_hits] bucket_counts", bucket_counts.tolist())
    print("[belief_hits] max_turn_seen", max_turn_seen)

    labels = [_bucket_label(i) for i in range(4)]
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        raise RuntimeError("Pillow is required for plotting.") from exc

    def _draw_bar_chart(
        path: str,
        title: str,
        y_label: str,
        series_a: np.ndarray,
        series_b: np.ndarray,
    ) -> None:
        width = 1200
        height = 480
        margin_left = 60
        margin_right = 20
        margin_top = 40
        margin_bottom = 60
        plot_w = width - margin_left - margin_right
        plot_h = height - margin_top - margin_bottom
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()

        total_vals = series_a + series_b
        max_val = max(float(total_vals.max()), 1.0)
        bar_group_w = plot_w / len(labels)
        bar_w = bar_group_w * 0.6

        def _y_to_px(val: float) -> float:
            return margin_top + plot_h * (1.0 - val / max_val)

        # Axes
        draw.line((margin_left, margin_top, margin_left, margin_top + plot_h), fill="black")
        draw.line((margin_left, margin_top + plot_h, margin_left + plot_w, margin_top + plot_h), fill="black")
        # Y ticks
        tick_count = 5
        for i in range(tick_count + 1):
            val = max_val * i / tick_count
            y = _y_to_px(val)
            draw.line((margin_left - 4, y, margin_left, y), fill="black")
            draw.text((5, y - 6), f"{val:.1f}", fill="black", font=font)

        # Bars (stacked: unknown=blue, known=green cap)
        for i, label in enumerate(labels):
            base_x = margin_left + i * bar_group_w + bar_group_w * 0.5
            unknown_val = float(series_a[i])
            known_val = float(series_b[i])
            x0 = base_x - bar_w / 2
            x1 = base_x + bar_w / 2
            y_unknown = _y_to_px(unknown_val)
            y_total = _y_to_px(unknown_val + known_val)
            draw.rectangle([x0, y_unknown, x1, margin_top + plot_h], fill="#1f77b4")
            draw.rectangle([x0, y_total, x1, y_unknown], fill="#2ca02c")
            label_x = base_x - (len(label) * 3)
            draw.text((label_x, margin_top + plot_h + 8), label, fill="black", font=font)

        draw.text((margin_left, 10), title, fill="black", font=font)
        draw.text((10, margin_top - 10), y_label, fill="black", font=font)
        draw.text((width - 240, 10), "blue=unknown, green=known", fill="black", font=font)

        img.save(path)

    expected_path = os.path.join(out_dir, "belief_expected_matches.png")
    _draw_bar_chart(
        expected_path,
        "Belief matches by game stage (expected)",
        "expected matches",
        expected_unknown_avg,
        expected_unknown_avg + known_avg,
    )

    top10_path = os.path.join(out_dir, "belief_top10_matches.png")
    _draw_bar_chart(
        top10_path,
        "Belief matches by game stage (top-10)",
        "top-10 matches",
        top10_unknown_avg,
        top10_unknown_avg + known_avg,
    )

    print("[belief_hits] saved", expected_path)
    print("[belief_hits] saved", top10_path)


if __name__ == "__main__":
    main()
