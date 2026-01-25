package com.drew.gin.core.game;

import com.drew.gin.core.GinHandEvaluator;
import com.drew.gin.core.dto.MinDeadwoodRequest;
import com.drew.gin.core.dto.MinDeadwoodResponse;

import java.util.*;

public final class GinEngine {

    private final Random rng;
    private final GinRules rules;

    public GinEngine(long seed, GinRules rules) {
        this.rng = new Random(seed);
        this.rules = rules;
    }

    public GameState reset() {
        GameState s = new GameState(rules);

        List<Integer> deck = Deck.freshShuffled(rng);

        // deal 10 each
        for (int i = 0; i < 10; i++) s.hand0.add(deck.remove(deck.size() - 1));
        for (int i = 0; i < 10; i++) s.hand1.add(deck.remove(deck.size() - 1));

        // upcard to discard
        s.discard.add(deck.remove(deck.size() - 1));

        // remaining is stock
        s.stock.addAll(deck);

        s.phase = Phase.NEED_DRAW;
        s.toAct = Player.P0;
        s.drewThisTurn = false;
        return s;
    }

    public List<Action> legalActions(GameState s) {
        if (s.done || s.phase == Phase.HAND_OVER) return List.of();

        List<Action> acts = new ArrayList<>();
        List<Integer> hand = s.hand(s.toAct);

        if (s.phase == Phase.NEED_DRAW) {
            if (!s.stock.isEmpty()) acts.add(Action.drawStock());
            if (!s.discard.isEmpty()) acts.add(Action.drawDiscard());
            return acts;
        }

        if (s.phase == Phase.NEED_DISCARD) {
            if (hand.size() != 11) throw new IllegalStateException("Expected 11 cards in NEED_DISCARD");

            for (int cardId : hand) {
                acts.add(Action.discard(cardId));

                int dwAfter = deadwoodAfterDiscard(hand, cardId);
                if (dwAfter <= s.rules.knockThreshold()) {
                    acts.add(Action.knock(cardId));
                }
                if (dwAfter == 0) {
                    acts.add(Action.gin(cardId));
                }
            }
            return acts;
        }

        return acts;
    }

    public void step(GameState s, Action a) {
        if (s.done) throw new IllegalStateException("Game is done");
        if (!legalContains(s, a)) throw new IllegalArgumentException("Illegal action: " + a);

        switch (a.type()) {
            case DRAW_STOCK -> doDrawStock(s);
            case DRAW_DISCARD -> doDrawDiscard(s);
            case DISCARD -> doDiscard(s, requireCard(a));
            case KNOCK -> doKnock(s, requireCard(a));
            case GIN -> doGin(s, requireCard(a));
            default -> throw new IllegalStateException("Unhandled: " + a);
        }
    }

    private boolean legalContains(GameState s, Action a) {
        return legalActions(s).stream().anyMatch(x ->
                x.type() == a.type() && Objects.equals(x.cardId(), a.cardId()));
    }

    private boolean canEndNow(GameState s, ActionType t) {
        if (s.done) return false;
        // only after you have discarded (10 cards) and it's your turn to act
        if (s.phase != Phase.NEED_DRAW) return false;
        List<Integer> hand = s.hand(s.toAct);
        if (hand.size() != 10) return false;

        int dw = evalDeadwood(hand).minDeadwood();
        return (t == ActionType.GIN) ? (dw == 0) : (dw <= s.rules.knockThreshold());
    }

    private void doDrawStock(GameState s) {
        if (s.stock.isEmpty()) {
            throw new IllegalStateException("Attempting to draw from empty stock pile.");
        }
        int card = s.stock.remove(s.stock.size() - 1);
        s.hand(s.toAct).add(card);
        s.phase = Phase.NEED_DISCARD;
        s.drawCount++;
    }

    private void doDrawDiscard(GameState s) {
        if (s.discard.isEmpty()) throw new IllegalStateException("Attempting to draw from empty discard pile.");
        if (s.stock.isEmpty()) throw new IllegalStateException("Stock Empty. Attempting to draw from discard but stock is already empty game should be over already.");
        int card = s.discard.remove(s.discard.size() - 1);
        s.hand(s.toAct).add(card);
        s.phase = Phase.NEED_DISCARD;
        recordDiscardPickup(s, s.toAct, card);
        s.drawCount++;
    }

    private void doDiscard(GameState s, int cardId) {
        List<Integer> hand = s.hand(s.toAct);
        if (hand.size() != 11) throw new IllegalStateException("Must have 11 to discard");

        boolean removed = hand.remove((Integer) cardId);
        if (!removed) throw new IllegalArgumentException("Card not in hand: " + cardId);

        s.discard.add(cardId);
        recordDiscard(s, s.toAct, cardId);
        s.turnCount++;

        if (s.stock.isEmpty()) {
            endByStockExhaustion(s);
            return;
        }

        // end turn
        s.toAct = s.toAct.other();
        s.phase = Phase.NEED_DRAW;
    }

    private void doKnock(GameState s, int discardCardId) {
        Player knocker = s.toAct;
        Player other = knocker.other();

        List<Integer> hand = s.hand(knocker);
        if (hand.size() != 11) throw new IllegalStateException("Must have 11 to knock");

        // discard (ends the turn AND the hand)
        boolean removed = hand.remove((Integer) discardCardId);
        if (!removed) throw new IllegalArgumentException("Card not in hand: " + discardCardId);
        s.discard.add(discardCardId);
        recordDiscard(s, knocker, discardCardId);
        s.turnCount++;

        int kd = evalDeadwood(hand).minDeadwood();
        if (kd > s.rules.knockThreshold()) throw new IllegalStateException("Not eligible to knock");

        int od = evalDeadwood(s.hand(other)).minDeadwood();

        // Phase 1: no layoff
        int scoreForKnocker;
        boolean undercut = od <= kd;
        if (undercut) {
            // undercut: opponent wins diff + bonus
            scoreForKnocker = (od - kd) - s.rules.undercutBonus(); // negative
        } else {
            scoreForKnocker = (od - kd); // positive
        }

        endHand(s, undercut ? "KNOCK_UNDERCUT" : "KNOCK", scoreFromP0Perspective(knocker, scoreForKnocker));
    }


    private void doGin(GameState s, int discardCardId) {
        Player ginner = s.toAct;
        Player other = ginner.other();

        List<Integer> hand = s.hand(ginner);
        if (hand.size() != 11) throw new IllegalStateException("Must have 11 to gin");

        boolean removed = hand.remove((Integer) discardCardId);
        if (!removed) throw new IllegalArgumentException("Card not in hand: " + discardCardId);
        s.discard.add(discardCardId);
        recordDiscard(s, ginner, discardCardId);
        s.turnCount++;

        int gd = evalDeadwood(hand).minDeadwood();
        if (gd != 0) throw new IllegalStateException("Not gin");

        int od = evalDeadwood(s.hand(other)).minDeadwood();
        int scoreForGinner = od + s.rules.ginBonus();

        endHand(s, "GIN", scoreFromP0Perspective(ginner, scoreForGinner));
    }


    private void passTurn(GameState s) {
        s.toAct = s.toAct.other();
        s.phase = Phase.NEED_DRAW;
    }

    private void endByStockExhaustion(GameState s) {
        // Very simple: compare deadwood, winner gets difference (no bonuses).
        int d0 = evalDeadwood(s.hand0).minDeadwood();
        int d1 = evalDeadwood(s.hand1).minDeadwood();
        int score = (d1 - d0); // positive means P0 better (lower deadwood)
        endHand(s, "STOCK_EMPTY", score);
    }

    private void endHand(GameState s, String reason, int rewardP0) {
        s.done = true;
        s.phase = Phase.HAND_OVER;
        s.terminalReason = reason;
        s.rewardP0 = rewardP0;
    }

    private void recordDiscard(GameState s, Player p, int cardId) {
        if (p == Player.P0) {
            s.discardsP0[cardId] = true;
        } else {
            s.discardsP1[cardId] = true;
        }
    }

    private void recordDiscardPickup(GameState s, Player p, int cardId) {
        if (p == Player.P0) {
            s.discardPickupsP0[cardId] = true;
        } else {
            s.discardPickupsP1[cardId] = true;
        }
    }

    private int scoreFromP0Perspective(Player scorer, int scoreForScorer) {
        return scorer == Player.P0 ? scoreForScorer : -scoreForScorer;
    }

    private static int requireCard(Action a) {
        if (a.cardId() == null) throw new IllegalArgumentException("cardId required");
        return a.cardId();
    }

    private static MinDeadwoodResponse evalDeadwood(List<Integer> handIds) {
        List<String> cards = new ArrayList<>(handIds.size());
        for (int id : handIds) cards.add(Card.toString(id));
        return GinHandEvaluator.minDeadwood(new MinDeadwoodRequest(cards));
    }

    private static int deadwoodAfterDiscard(List<Integer> hand11, int discardCardId) {
        ArrayList<Integer> tmp = new ArrayList<>(hand11);
        boolean removed = tmp.remove((Integer) discardCardId);
        if (!removed) throw new IllegalStateException("Card not in hand");
        return evalDeadwood(tmp).minDeadwood();
    }
}
