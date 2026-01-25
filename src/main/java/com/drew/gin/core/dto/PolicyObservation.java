package com.drew.gin.core.dto;

import java.util.List;

public record PolicyObservation(
        int toAct,
        int phase,
        int stockCount,
        int discardTop,
        int discardCount,
        List<Integer> discardPile,
        List<Integer> oppDiscards,
        List<Integer> oppDiscardPickups,
        int turnCount,
        int drawCount,
        List<Integer> handP0,
        List<Integer> handP1,
        boolean done,
        String terminalReason,
        int deadwoodP0,
        int deadwoodP1
) {}
