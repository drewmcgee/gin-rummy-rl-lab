package com.drew.gin.policy;

import com.drew.gin.core.GinHandEvaluator;
import com.drew.gin.core.dto.PolicyObservation;
import com.drew.gin.core.game.GameState;
import com.drew.gin.core.game.Phase;
import com.drew.gin.core.game.Player;

import java.util.ArrayList;
import java.util.List;

public final class PolicyObservationMapper {

    private PolicyObservationMapper() {}

    public static PolicyObservation fromState(GameState s, boolean includePrivate) {
        int p0Deadwood = GinHandEvaluator.minDeadWoodFromIntIds(s.hand0).minDeadwood();
        int p1Deadwood = GinHandEvaluator.minDeadWoodFromIntIds(s.hand1).minDeadwood();

        int toAct = s.toAct == Player.P0 ? 0 : 1;
        int phase = s.phase == Phase.NEED_DRAW ? 0 : (s.phase == Phase.NEED_DISCARD ? 1 : 2);

        int discardTop = s.discard.isEmpty() ? -1 : s.discard.get(s.discard.size() - 1);

        boolean[] discardPileMask = new boolean[52];
        for (int i = 0; i < s.discard.size() - 1; i++) {
            int cardId = s.discard.get(i);
            discardPileMask[cardId] = true;
        }

        Player opponent = s.toAct.other();
        boolean[] oppDiscards = (opponent == Player.P0) ? s.discardsP0 : s.discardsP1;
        boolean[] oppPickups = (opponent == Player.P0) ? s.discardPickupsP0 : s.discardPickupsP1;

        List<Integer> handP0 = new ArrayList<>();
        List<Integer> handP1 = new ArrayList<>();
        if (includePrivate) {
            handP0.addAll(s.hand0);
            handP1.addAll(s.hand1);
        } else {
            if (s.toAct == Player.P0) {
                handP0.addAll(s.hand0);
            } else {
                handP1.addAll(s.hand1);
            }
        }

        int deadwoodP0 = includePrivate || s.toAct == Player.P0 ? p0Deadwood : -1;
        int deadwoodP1 = includePrivate || s.toAct == Player.P1 ? p1Deadwood : -1;

        return new PolicyObservation(
                toAct,
                phase,
                s.stock.size(),
                discardTop,
                s.discard.size(),
                toMask(discardPileMask),
                toMask(oppDiscards),
                toMask(oppPickups),
                s.turnCount,
                s.drawCount,
                handP0,
                handP1,
                s.done,
                s.terminalReason == null ? "" : s.terminalReason,
                deadwoodP0,
                deadwoodP1
        );
    }

    private static List<Integer> toMask(boolean[] mask) {
        List<Integer> out = new ArrayList<>(mask.length);
        for (boolean value : mask) {
            out.add(value ? 1 : 0);
        }
        return out;
    }
}
