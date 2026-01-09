package com.drew.gin.core.game;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

public final class Deck {
    private Deck() {}

    public static List<Integer> freshShuffled(Random rng) {
        List<Integer> cards = new ArrayList<>(52);
        for (int id = 0; id < 52; id++) cards.add(id);
        Collections.shuffle(cards, rng);
        return cards;
    }
}
