package com.drew.gin.core.game;

import java.util.List;

public record Meld(int mask, int points, List<Integer> cardIndexes) { }
