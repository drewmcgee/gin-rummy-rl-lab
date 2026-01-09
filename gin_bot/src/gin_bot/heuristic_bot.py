import random
import grpc

from gin_bot import ginrl_pb2 as pb
from gin_bot import ginrl_pb2_grpc as grpc_pb

def pick_action(rng: random.Random, legal: list[pb.Action]) -> pb.Action:
    """
    Super dumb policy:
      - If you can gin, do it.
      - Else if you can knock, 20% chance to knock (otherwise just discard).
      - Else: pick uniformly at random among legal.
    """
    # Group by type
    by_type: dict[int, list[pb.Action]] = {}
    for a in legal:
        by_type.setdefault(a.type, []).append(a)

    # Prefer GIN if present
    if pb.GIN in by_type:
        return rng.choice(by_type[pb.GIN])

    # Sometimes knock if present
    if pb.KNOCK in by_type and rng.random() < 1.00:
        return rng.choice(by_type[pb.KNOCK])


    if pb.DISCARD in by_type:
        return max(by_type[pb.DISCARD], key=lambda a: a.card_id % 13)



    # Otherwise random legal
    return rng.choice(legal)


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


        a = pick_action(rng, legal)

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
