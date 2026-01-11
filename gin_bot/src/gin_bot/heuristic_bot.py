from __future__ import annotations
import random
import grpc

from gin_bot import ginrl_pb2 as pb
from gin_bot import ginrl_pb2_grpc as grpc_pb


import random
from collections import defaultdict

def pick_action(obs, legal: list[pb.Action]) -> pb.Action:
    return pick_action_heuristic(obs, legal) if obs.to_act == 0 else pick_action_p1(obs, legal)

def _by_type(legal: list[pb.Action]):
    by = defaultdict(list)
    for a in legal:
        by[a.type].append(a)   # if your field isn't `type`, see note below
    return by

def pick_action_p1(obs, legal: list[pb.Action]) -> pb.Action:
    by_type = _by_type(legal)
    if pb.GIN in by_type:
        return by_type[pb.GIN][0]
    if pb.KNOCK in by_type:
        return by_type[pb.KNOCK][0]
    return random.choice(legal)

def pick_action_heuristic(obs, legal: list[pb.Action]) -> pb.Action:
    by_type = _by_type(legal)

    # Always take immediate win/end options
    if pb.GIN in by_type:
        return by_type[pb.GIN][0]
    if pb.KNOCK in by_type:
        return by_type[pb.KNOCK][0]

    discards = by_type.get(pb.DISCARD, [])
    if discards:
        def rank(cid: int) -> int: return cid % 13
        def suit(cid: int) -> int: return cid // 13  # change if your encoding differs

        discard_ids = {a.card_id for a in discards}

        # protect sets/pairs among discardable actions
        rank_counts = {}
        for a in discards:
            r = rank(a.card_id)
            rank_counts[r] = rank_counts.get(r, 0) + 1

        def is_set_candidate(a: pb.Action) -> bool:
            return rank_counts[rank(a.card_id)] >= 2

        def is_run_candidate(a: pb.Action) -> bool:
            cid = a.card_id
            r, s = rank(cid), suit(cid)
            left  = r > 0  and (cid - 1) in discard_ids and suit(cid - 1) == s
            right = r < 12 and (cid + 1) in discard_ids and suit(cid + 1) == s
            return left or right

        candidates = [a for a in discards if not is_set_candidate(a)] or discards
        candidates = [a for a in candidates if not is_run_candidate(a)] or candidates

        return max(candidates, key=lambda a: rank(a.card_id))

    return random.choice(legal)



def play_one(stub: grpc_pb.GinEnvStub, seed: int, include_private: bool = True, max_steps: int = 500) -> dict:
    rng = random.Random(seed)

    r = stub.Reset(pb.ResetRequest(seed=seed, ruleset="standard", include_private=include_private))
    session_id = r.session_id
    obs = r.obs
    legal = list(r.legal_actions)

    steps = 0
    while True:
        if obs.done:
            return {
                "seed": seed,
                "steps": steps,
                "terminal_reason": obs.terminal_reason,
                "deadwood_p0": obs.deadwood_p0,
                "deadwood_p1": obs.deadwood_p1,
            }

        if not legal:
            raise RuntimeError("No legal actions returned but game not done.")

        a = pick_action(obs, legal)

        s = stub.Step(pb.StepRequest(session_id=session_id, action=a, include_private=include_private))
        obs = s.obs
        legal = list(s.legal_actions)

        steps += 1
        if steps >= max_steps:
            raise RuntimeError(f"Exceeded max_steps={max_steps} (possible loop/bug).")


def main():
    channel = grpc.insecure_channel("localhost:9090")
    stub = grpc_pb.GinEnvStub(channel)

    results = []
    for i in range(20):
        res = play_one(stub, seed=1000 + i, include_private=True)
        results.append(res)
        print(res)

    # quick aggregate
    print("\nSummary:")
    print("games:", len(results))
    print("avg steps:", sum(r["steps"] for r in results) / len(results))


if __name__ == "__main__":
    main()
