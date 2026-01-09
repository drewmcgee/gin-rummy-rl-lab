/*
package com.drew.gin.grpc;

import com.drew.gin.core.game.*;


import io.grpc.stub.StreamObserver;
import net.devh.boot.grpc.server.service.GrpcService;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

@GrpcService
public class GinEnvService extends GinEnvGrpc.GinEnvImplBase {

    private static final class Session {
        final String id;
        final long seed;
        final GinEngine engine;
        final GameState state;

        Session(String id, long seed, GinEngine engine, GameState state) {
            this.id = id;
            this.seed = seed;
            this.engine = engine;
            this.state = state;
        }
    }

    private final Map<String, Session> sessions = new ConcurrentHashMap<>();

    @Override
    public void reset(ResetRequest request, StreamObserver<ResetResponse> responseObserver) {
        long seed = request.getSeed() != 0 ? request.getSeed() : new Random().nextLong();
        String id = UUID.randomUUID().toString();

        GinEngine engine = new GinEngine(seed, GinRules.standard());
        GameState state = engine.reset();

        Session s = new Session(id, seed, engine, state);
        sessions.put(id, s);

        ResetResponse resp = ResetResponse.newBuilder()
                .setSessionId(id)
                .setObs(toObs(s.state, request.getIncludePrivate()))
                .addAllLegalActions(toLegal(s.engine, s.state))
                .build();

        responseObserver.onNext(resp);
        responseObserver.onCompleted();
    }

    @Override
    public void step(StepRequest request, StreamObserver<StepResponse> responseObserver) {
        Session s = require(request.getSessionId());

        // reward returned as P0 perspective (match your engine/state)
        float rewardBefore = (float) s.state.rewardP0;

        s.engine.step(s.state, fromProto(request.getAction()));

        StepResponse resp = StepResponse.newBuilder()
                .setObs(toObs(s.state, request.getIncludePrivate()))
                .setReward(rewardBefore)
                .setDone(s.state.done)
                .setInfo(s.state.terminalReason == null ? "" : s.state.terminalReason)
                .addAllLegalActions(toLegal(s.engine, s.state))
                .build();

        responseObserver.onNext(resp);
        responseObserver.onCompleted();
    }

    @Override
    public void batchStep(BatchStepRequest request, StreamObserver<BatchStepResponse> responseObserver) {
        BatchStepResponse.Builder out = BatchStepResponse.newBuilder();
        for (StepRequest sr : request.getStepsList()) {
            Session s = require(sr.getSessionId());
            float rewardBefore = (float) s.state.rewardP0;
            s.engine.step(s.state, fromProto(sr.getAction()));
            out.addResults(
                    StepResponse.newBuilder()
                            .setObs(toObs(s.state, sr.getIncludePrivate()))
                            .setReward(rewardBefore)
                            .setDone(s.state.done)
                            .setInfo(s.state.terminalReason == null ? "" : s.state.terminalReason)
                            .addAllLegalActions(toLegal(s.engine, s.state))
                            .build()
            );
        }
        responseObserver.onNext(out.build());
        responseObserver.onCompleted();
    }

    @Override
    public void getState(GetStateRequest request, StreamObserver<GetStateResponse> responseObserver) {
        Session s = require(request.getSessionId());
        responseObserver.onNext(
                GetStateResponse.newBuilder()
                        .setObs(toObs(s.state, request.getIncludePrivate()))
                        .addAllLegalActions(toLegal(s.engine, s.state))
                        .build()
        );
        responseObserver.onCompleted();
    }

    private Session require(String id) {
        Session s = sessions.get(id);
        if (s == null) throw new IllegalArgumentException("Unknown session_id: " + id);
        return s;
    }

    private static List<Action> toLegal(GinEngine engine, GameState state) {
        List<com.drew.gin.core.game.Action> legal = engine.legalActions(state);
        List<Action> out = new ArrayList<>(legal.size());
        for (com.drew.gin.core.game.Action a : legal) {
            out.add(Action.newBuilder()
                    .setType(ActionType.valueOf(a.type().name()))
                    .setCardId(a.cardId())
                    .build());
        }
        return out;
    }

    private static com.drew.gin.core.game.Action fromProto(Action a) {
        com.drew.gin.core.game.ActionType t = com.drew.gin.core.game.ActionType.valueOf(a.getType().name());
        return switch (t) {
            case DRAW_STOCK -> com.drew.gin.core.game.Action.drawStock();
            case DRAW_DISCARD -> com.drew.gin.core.game.Action.drawDiscard();
            case DISCARD -> com.drew.gin.core.game.Action.discard(a.getCardId());
            case KNOCK -> com.drew.gin.core.game.Action.knock(a.getCardId());
            case GIN -> com.drew.gin.core.game.Action.gin(a.getCardId());
        };
    }

    private static Observation toObs(GameState s, boolean includePrivate) {
        Observation.Builder b = Observation.newBuilder();
        b.setToAct(s.toAct == Player.P0 ? 0 : 1);
        b.setPhase(s.phase == Phase.NEED_DRAW ? 0 : (s.phase == Phase.NEED_DISCARD ? 1 : 2));
        b.setStockCount(s.stock.size());
        b.setDiscardCount(s.discard.size());
        b.setDiscardTop(s.discard.isEmpty() ? -1 : s.discard.get(s.discard.size() - 1));
        b.setDone(s.done);
        b.setTerminalReason(s.terminalReason == null ? "" : s.terminalReason);

        if (includePrivate) {
            for (int id : s.hand0) b.addHandP0(id);
            for (int id : s.hand1) b.addHandP1(id);
        } else {
            // simplest: only expose current player’s hand
            if (s.toAct == Player.P0) for (int id : s.hand0) b.addHandP0(id);
            else for (int id : s.hand1) b.addHandP1(id);
        }

        // Optional: add deadwood if you have a fast evaluator available.
        // b.setDeadwoodP0(...)
        // b.setDeadwoodP1(...)

        return b.build();
    }
}
*/
