package com.drew.gin.core.game;

public enum Player {
    P0,
    P1;

    public Player other() {
        return this == P0 ? P1 : P0;
    }
}
