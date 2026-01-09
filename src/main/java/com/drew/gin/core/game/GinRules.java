package com.drew.gin.core.game;

public record GinRules(
        int knockThreshold,   // usually 10
        int ginBonus,         // usually 25
        int undercutBonus     // usually 25
) {
    public static GinRules standard() {
        return new GinRules(10, 25, 25);
    }
}
