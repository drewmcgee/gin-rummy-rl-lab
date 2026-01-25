package com.drew.gin.grpc;

import com.drew.gin.core.dto.MinDeadwoodRequest;
import com.drew.gin.core.dto.MinDeadwoodResponse;
import com.drew.gin.core.game.GameState;
import com.drew.gin.core.game.GinEngine;
import com.drew.gin.core.game.GinRules;
import com.drew.gin.core.game.Phase;
import com.drew.gin.core.game.Player;
import com.drew.gin.core.GinHandEvaluator;

import io.grpc.Status;
import io.grpc.stub.StreamObserver;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

import net.devh.boot.grpc.server.service.GrpcService;

@GrpcService
public class GinEnvService extends GinEnvGrpc.GinEnvImplBase {

    private static final class Session {
        final String id;
        final GinEngine engine;
        GameState state;

        Session(String id, GinEngine engine, GameState state) {
            this.id = id;
            this.engine = engine;
            this.state = state;
        }
    }

    private final Map<String, Session> sessions = new ConcurrentHashMap<>();
    private final Map<String, GameState> snapshots = new ConcurrentHashMap<>();

    @Override
    public void reset(ResetRequest request, StreamObserver<ResetResponse> responseObserver) {
        long seed = request.getSeed() != 0 ? request.getSeed() : new Random().nextLong();

        GinEngine engine = new GinEngine(seed, GinRules.standard());
        GameState state = engine.reset();

        String id = UUID.randomUUID().toString();
        sessions.put(id, new Session(id, engine, state));

        ResetResponse resp = ResetResponse.newBuilder()
                .setSessionId(id)
                .setObs(toObs(state, request.getIncludePrivate()))
                .addAllLegalActions(toLegal(engine, state))
                .build();

        responseObserver.onNext(resp);
        responseObserver.onCompleted();
    }

    @Override
    public void step(StepRequest request, StreamObserver<StepResponse> responseObserver) {
        Session s = require(request.getSessionId());

        // Apply action
        s.engine.step(s.state, fromProto(request.getAction()));

        StepResponse resp = StepResponse.newBuilder()
                .setObs(toObs(s.state, request.getIncludePrivate()))
                .setReward((float) s.state.rewardP0) // P0-perspective; keep consistent with your engine
                .setDone(s.state.done)
                .setInfo(s.state.terminalReason == null ? "" : s.state.terminalReason)
                .addAllLegalActions(toLegal(s.engine, s.state))
                .build();

        responseObserver.onNext(resp);
        responseObserver.onCompleted();
    }

    @Override
    public void getState(GetStateRequest request, StreamObserver<GetStateResponse> responseObserver) {
        Session s = require(request.getSessionId());
        GetStateResponse resp = GetStateResponse.newBuilder()
                .setObs(toObs(s.state, request.getIncludePrivate()))
                .addAllLegalActions(toLegal(s.engine, s.state))
                .build();
        responseObserver.onNext(resp);
        responseObserver.onCompleted();
    }

    @Override
    public void snapshot(SnapshotRequest request, StreamObserver<SnapshotResponse> responseObserver) {
        Session s = require(request.getSessionId());
        String snapshotId = UUID.randomUUID().toString();
        snapshots.put(snapshotId, s.state.copy());
        SnapshotResponse resp = SnapshotResponse.newBuilder()
                .setSnapshotId(com.google.protobuf.ByteString.copyFromUtf8(snapshotId))
                .build();
        responseObserver.onNext(resp);
        responseObserver.onCompleted();
    }

    @Override
    public void restore(RestoreRequest request, StreamObserver<RestoreResponse> responseObserver) {
        Session s = require(request.getSessionId());
        String snapshotId = request.getSnapshotId().toStringUtf8();
        GameState snap = snapshots.get(snapshotId);
        if (snap == null) {
            responseObserver.onError(
                    Status.INVALID_ARGUMENT.withDescription("Unknown snapshot_id: " + snapshotId).asRuntimeException()
            );
            return;
        }
        s.state = snap.copy();
        RestoreResponse resp = RestoreResponse.newBuilder()
                .setObs(toObs(s.state, true))
                .addAllLegalActions(toLegal(s.engine, s.state))
                .build();
        responseObserver.onNext(resp);
        responseObserver.onCompleted();
    }

    @Override
    public void setDeterminization(
            SetDeterminizationRequest request,
            StreamObserver<SetDeterminizationResponse> responseObserver
    ) {
        Session s = require(request.getSessionId());
        Player target = request.getOpponentPlayer() == 0 ? Player.P0 : Player.P1;
        applyDeterminization(s.state, target, request.getOppHandList(), request.getStockOrderList());
        SetDeterminizationResponse resp = SetDeterminizationResponse.newBuilder()
                .setObs(toObs(s.state, true))
                .addAllLegalActions(toLegal(s.engine, s.state))
                .build();
        responseObserver.onNext(resp);
        responseObserver.onCompleted();
    }

    private Session require(String sessionId) {
        Session s = sessions.get(sessionId);
        if (s == null) throw new IllegalArgumentException("Unknown session_id: " + sessionId);
        return s;
    }

    private static List<Action> toLegal(GinEngine engine, GameState state) {
        var legal = engine.legalActions(state);
        List<Action> out = new ArrayList<>(legal.size());
        for (var a : legal) {
            int cardId = (a.cardId() == null) ? -1 : a.cardId(); // <-- fix
            out.add(Action.newBuilder()
                    .setType(ActionType.valueOf(a.type().name()))
                    .setCardId(cardId)
                    .build());
        }
        return out;
    }

    private static void applyDeterminization(
            GameState s,
            Player opponentPlayer,
            List<Integer> oppHand,
            List<Integer> stockOrder
    ) {
        List<Integer> targetHand = (opponentPlayer == Player.P0) ? s.hand0 : s.hand1;
        List<Integer> otherHand = (opponentPlayer == Player.P0) ? s.hand1 : s.hand0;

        Set<Integer> used = new HashSet<>();
        used.addAll(otherHand);
        used.addAll(s.discard);

        for (int card : oppHand) {
            if (card < 0 || card >= 52) {
                throw Status.INVALID_ARGUMENT.withDescription("Invalid card id in opp_hand: " + card).asRuntimeException();
            }
            if (!used.add(card)) {
                throw Status.INVALID_ARGUMENT.withDescription("Duplicate card in opp_hand: " + card).asRuntimeException();
            }
        }

        int expectedStock = 52 - used.size();
        if (stockOrder.size() != expectedStock) {
            throw Status.INVALID_ARGUMENT.withDescription(
                    "stock_order size mismatch. expected=" + expectedStock + " actual=" + stockOrder.size()
            ).asRuntimeException();
        }

        for (int card : stockOrder) {
            if (card < 0 || card >= 52) {
                throw Status.INVALID_ARGUMENT.withDescription("Invalid card id in stock_order: " + card).asRuntimeException();
            }
            if (!used.add(card)) {
                throw Status.INVALID_ARGUMENT.withDescription("Duplicate card in stock_order: " + card).asRuntimeException();
            }
        }

        targetHand.clear();
        targetHand.addAll(oppHand);
        s.stock.clear();
        s.stock.addAll(stockOrder);
    }

    private static com.drew.gin.core.game.Action fromProto(Action a) {
        var t = com.drew.gin.core.game.ActionType.valueOf(a.getType().name());
        int cid = getCid(a, t);

        return switch (t) {
            case DRAW_STOCK -> com.drew.gin.core.game.Action.drawStock();
            case DRAW_DISCARD -> com.drew.gin.core.game.Action.drawDiscard();
            case DISCARD -> com.drew.gin.core.game.Action.discard(cid);
            case KNOCK -> com.drew.gin.core.game.Action.knock(cid);
            case GIN -> com.drew.gin.core.game.Action.gin(cid);
        };
    }

    private static int getCid(Action a, com.drew.gin.core.game.ActionType t) {
        int cid = a.getCardId();

        boolean needsCard = (t == com.drew.gin.core.game.ActionType.DISCARD
                || t == com.drew.gin.core.game.ActionType.KNOCK
                || t == com.drew.gin.core.game.ActionType.GIN);

        if (needsCard && cid < 0) {
            throw Status.INVALID_ARGUMENT
                    .withDescription(t + " requires card_id >= 0")
                    .asRuntimeException();
        }

        return cid;
    }


    private static Observation toObs(GameState s, boolean includePrivate) {
        Observation.Builder b = Observation.newBuilder();

        int p0_deadwood = GinHandEvaluator.minDeadWoodFromIntIds(s.hand0).minDeadwood();
        int p1_deadwood = GinHandEvaluator.minDeadWoodFromIntIds(s.hand1).minDeadwood();

        b.setToAct(s.toAct == Player.P0 ? 0 : 1);
        b.setPhase(s.phase == Phase.NEED_DRAW ? 0 : (s.phase == Phase.NEED_DISCARD ? 1 : 2));
        b.setStockCount(s.stock.size());
        b.setDiscardCount(s.discard.size());
        b.setDiscardTop(s.discard.isEmpty() ? -1 : s.discard.get(s.discard.size() - 1));
        b.setDone(s.done);
        b.setTerminalReason(s.terminalReason == null ? "" : s.terminalReason);
        if (includePrivate) {
            b.setDeadwoodP0(p0_deadwood);
            b.setDeadwoodP1(p1_deadwood);
        } else {
            if (s.toAct == Player.P0) {
                b.setDeadwoodP0(p0_deadwood);
                b.setDeadwoodP1(-1);
            } else {
                b.setDeadwoodP0(-1);
                b.setDeadwoodP1(p1_deadwood);
            }
        }
        b.setTurnCount(s.turnCount);
        b.setDrawCount(s.drawCount);

        boolean[] discardPileMask = new boolean[52];
        for (int i = 0; i < s.discard.size() - 1; i++) {
            int cardId = s.discard.get(i);
            discardPileMask[cardId] = true;
        }
        b.addAllDiscardPile(toMask(discardPileMask));

        Player opponent = s.toAct.other();
        boolean[] oppDiscards = (opponent == Player.P0) ? s.discardsP0 : s.discardsP1;
        boolean[] oppPickups = (opponent == Player.P0) ? s.discardPickupsP0 : s.discardPickupsP1;
        b.addAllOppDiscards(toMask(oppDiscards));
        b.addAllOppDiscardPickups(toMask(oppPickups));




        if (includePrivate) {
            for (int id : s.hand0) b.addHandP0(id);
            for (int id : s.hand1) b.addHandP1(id);
        } else {
            if (s.toAct == Player.P0) for (int id : s.hand0) b.addHandP0(id);
            else for (int id : s.hand1) b.addHandP1(id);
        }

        return b.build();
    }

    private static List<Integer> toMask(boolean[] mask) {
        List<Integer> out = new ArrayList<>(mask.length);
        for (boolean value : mask) {
            out.add(value ? 1 : 0);
        }
        return out;
    }
}
