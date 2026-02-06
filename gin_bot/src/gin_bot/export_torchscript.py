import argparse
import pathlib

import torch

from gin_bot.minimal_ppo_gin_bot import ActorCritic


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ActorCritic to TorchScript.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint.")
    parser.add_argument("--out", type=str, required=True, help="Output TorchScript path.")
    parser.add_argument("--obs_dim", type=int, required=True, help="Observation dimension.")
    parser.add_argument("--n_actions", type=int, required=True, help="Action space size.")
    parser.add_argument("--model_hidden", type=int, required=True, help="Hidden layer size.")
    parser.add_argument("--model_layers", type=int, required=True, help="Hidden layer count.")
    parser.add_argument("--value_head_layers", type=int, default=1, help="Number of layers in value head MLP.")
    parser.add_argument("--value_head_hidden", type=int, default=0, help="Hidden size for value head (0 = model_hidden).")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device.")
    args = parser.parse_args()

    ckpt_path = pathlib.Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(args.device)
    model = ActorCritic(
        obs_dim=int(args.obs_dim),
        n_actions=int(args.n_actions),
        hidden=int(args.model_hidden),
        layers=int(args.model_layers),
        value_head_layers=int(args.value_head_layers),
        value_head_hidden=(int(args.value_head_hidden) if int(args.value_head_hidden) > 0 else int(args.model_hidden)),
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    example = torch.zeros(1, int(args.obs_dim), device=device)
    traced = torch.jit.trace(model, example)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(out_path))
    print(f"[export] saved TorchScript to {out_path}")


if __name__ == "__main__":
    main()
