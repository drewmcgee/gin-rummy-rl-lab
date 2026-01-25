"""
policy_server.py

Minimal HTTP policy service for gin-server. Exposes:
  POST /policy/act  -> { action: {type, cardId}, policyId }
  GET /health       -> "ok"

Request JSON:
{
  "observation": { ... ginrl.proto fields in camelCase ... },
  "legalActions": [{ "type": "DRAW_STOCK", "cardId": -1 }, ...]
}
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List

import torch

from gin_bot import ginrl_pb2 as pb
from gin_bot.minimal_ppo_gin_bot import (
    ActorCritic,
    OBS_DIM,
    N_ACTIONS,
    greedy_action_from_model,
)


TYPE_TO_ENUM = {
    "DRAW_STOCK": pb.DRAW_STOCK,
    "DRAW_DISCARD": pb.DRAW_DISCARD,
    "DISCARD": pb.DISCARD,
    "KNOCK": pb.KNOCK,
    "GIN": pb.GIN,
}

ENUM_TO_TYPE = {v: k for k, v in TYPE_TO_ENUM.items()}


def _to_int(value: Any, default: int) -> int:
    if value is None:
        return default
    return int(value)


def _int_list(value: Any) -> List[int]:
    if value is None:
        return []
    return [int(v) for v in value if v is not None]


def _obs_from_json(obs: Dict[str, Any]) -> pb.Observation:
    return pb.Observation(
        to_act=_to_int(obs.get("toAct"), 0),
        phase=_to_int(obs.get("phase"), 0),
        stock_count=_to_int(obs.get("stockCount"), 0),
        discard_top=_to_int(obs.get("discardTop"), -1),
        discard_count=_to_int(obs.get("discardCount"), 0),
        discard_pile=_int_list(obs.get("discardPile")),
        opp_discards=_int_list(obs.get("oppDiscards")),
        opp_discard_pickups=_int_list(obs.get("oppDiscardPickups")),
        turn_count=_to_int(obs.get("turnCount"), 0),
        draw_count=_to_int(obs.get("drawCount"), 0),
        hand_p0=_int_list(obs.get("handP0")),
        hand_p1=_int_list(obs.get("handP1")),
        done=bool(obs.get("done", False)),
        terminal_reason=str(obs.get("terminalReason", "")),
        deadwood_p0=_to_int(obs.get("deadwoodP0"), -1),
        deadwood_p1=_to_int(obs.get("deadwoodP1"), -1),
    )


def _actions_from_json(actions: List[Dict[str, Any]]) -> List[pb.Action]:
    out: List[pb.Action] = []
    for a in actions or []:
        a_type = str(a.get("type", ""))
        if a_type not in TYPE_TO_ENUM:
            raise ValueError(f"Unknown action type: {a_type}")
        card_id = _to_int(a.get("cardId"), -1)
        out.append(pb.Action(type=TYPE_TO_ENUM[a_type], card_id=card_id))
    return out


class PolicyHandler(BaseHTTPRequestHandler):
    model: ActorCritic = None
    device: str = "cpu"
    policy_id: str = "policy"
    verbose: bool = False

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path != "/policy/act":
            self.send_response(404)
            self.end_headers()
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw or "{}")

            obs_json = payload.get("observation") or {}
            legal_json = payload.get("legalActions") or []

            obs = _obs_from_json(obs_json)
            legal = _actions_from_json(legal_json)

            if self.verbose:
                legal_types = [ENUM_TO_TYPE.get(int(a.type), "UNKNOWN") for a in legal]
                print(
                    "[policy] to_act=%s phase=%s discard_top=%s discard_count=%s legal=%s"
                    % (
                        obs.to_act,
                        obs.phase,
                        obs.discard_top,
                        obs.discard_count,
                        ",".join(legal_types),
                    )
                )

            action = greedy_action_from_model(
                self.model,
                obs,
                legal,
                self.device,
            )

            action_type = ENUM_TO_TYPE.get(int(action.type), "DRAW_STOCK")
            resp = {
                "action": {"type": action_type, "cardId": int(action.card_id)},
                "policyId": self.policy_id,
            }
            self._send_json(200, resp)
        except Exception as exc:
            self._send_json(500, {"error": str(exc), "policyId": self.policy_id})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--policy_id", default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    device = args.device
    model = ActorCritic(obs_dim=OBS_DIM, n_actions=N_ACTIONS).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)

    PolicyHandler.model = model
    PolicyHandler.device = device
    PolicyHandler.policy_id = args.policy_id or os.path.basename(args.checkpoint)
    PolicyHandler.verbose = args.verbose

    server = HTTPServer((args.host, args.port), PolicyHandler)
    print(f"[policy] listening on {args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
