package com.drew.gin.core.dto;

import java.util.List;
import java.util.Map;

public record GameView(
        String gameId,
        String phase,
        String toAct,
        boolean done,
        int rewardP0,
        String terminalReason,

        int stockCount,
        CardDto discardTop,
        int discardCount,

        List<CardDto> handP0,
        List<CardDto> handP1,

        List<ActionDto> legalActions,
        Map<String, Object> debug,
        List<ActionDto> botActions,
        String botError,
        String botPolicy
) {}
