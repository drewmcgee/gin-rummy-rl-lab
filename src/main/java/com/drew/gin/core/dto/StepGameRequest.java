package com.drew.gin.core.dto;

import com.drew.gin.core.game.ActionType;

public record StepGameRequest(String type, Integer cardId, boolean debug) {}
