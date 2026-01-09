import grpc
import ginrl_pb2 as pb
import ginrl_pb2_grpc as grpc_pb

def main():
    channel = grpc.insecure_channel("localhost:9090")
    stub = grpc_pb.GinEnvStub(channel)

    r = stub.Reset(pb.ResetRequest(seed=1, ruleset="standard", include_private=True))
    print("RESET session_id:", r.session_id)
    print("phase:", r.obs.phase, "to_act:", r.obs.to_act)
    print("stock:", r.obs.stock_count, "discard_top:", r.obs.discard_top, "discard_count:", r.obs.discard_count)
    print("legal:", [(a.type, a.card_id) for a in r.legal_actions])

    # take the first legal action
    a0 = r.legal_actions[0]
    s = stub.Step(pb.StepRequest(session_id=r.session_id, action=a0, include_private=True))
    print("STEP done:", s.done, "reward:", s.reward, "info:", s.info)
    print("legal:", [(a.type, a.card_id) for a in s.legal_actions])

if __name__ == "__main__":
    main()
