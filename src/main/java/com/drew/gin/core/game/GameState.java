package com.drew.gin.core.game;

import java.util.ArrayList;
import java.util.List;

public final class GameState {
    public final GinRules rules;
    public Phase phase = Phase.NEED_DRAW;
    public Player toAct = Player.P0;

    public final List<Integer> hand0 = new ArrayList<>(11);
    public final List<Integer> hand1 = new ArrayList<>(11);

    // stock: top at end (pop from end)
    public final List<Integer> stock = new ArrayList<>(52);
    // discard pile: top at end
    public final List<Integer> discard = new ArrayList<>(52);

    // Public history masks (indexed by card id)
    public final boolean[] discardsP0 = new boolean[52];
    public final boolean[] discardsP1 = new boolean[52];
    public final boolean[] discardPickupsP0 = new boolean[52];
    public final boolean[] discardPickupsP1 = new boolean[52];

    // Turn/draw counters
    public int turnCount = 0;
    public int drawCount = 0;

    // terminal info
    public boolean done = false;
    public int rewardP0 = 0; // from P0 perspective for single-hand score (P1 = -rewardP0)
    public String terminalReason = "";

    // bookkeeping: after a draw, you must discard
    public boolean drewThisTurn = false;

    public GameState(GinRules rules) {
        this.rules = rules;
    }

    public List<Integer> hand(Player p) {
        return p == Player.P0 ? hand0 : hand1;
    }
}
