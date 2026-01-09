package com.drew.gin.core.game;

public enum ActionType {
    DRAW_STOCK,
    DRAW_DISCARD,
    DISCARD,   // requires cardId
    KNOCK,     // ends hand if legal
    GIN        // ends hand if legal (deadwood == 0)
}
