package com.drew.gin.core.game;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

public class GinEngineSmokeTest {

    @Test
    void reset_dealsCorrectly() {
        GinEngine eng = new GinEngine(123L, GinRules.standard());
        GameState s = eng.reset();

        assertEquals(10, s.hand0.size());
        assertEquals(10, s.hand1.size());
        assertEquals(1, s.discard.size());
        assertEquals(31, s.stock.size()); // 52 - 10 - 10 - 1
        assertEquals(Phase.NEED_DRAW, s.phase);
        assertEquals(Player.P0, s.toAct);
        assertFalse(s.done);
    }

    @Test
    void drawThenDiscard_endsTurn_andEnforcesHandSizes() {
        GinEngine eng = new GinEngine(7L, GinRules.standard());
        GameState s = eng.reset();

        // P0 draws stock -> must discard
        eng.step(s, Action.drawStock());
        assertEquals(Phase.NEED_DISCARD, s.phase);
        assertEquals(Player.P0, s.toAct);
        assertEquals(11, s.hand0.size());

        // discard one card -> turn ends and swaps to P1
        int discardCard = s.hand0.get(0);
        eng.step(s, Action.discard(discardCard));

        assertEquals(10, s.hand0.size());
        assertEquals(Player.P1, s.toAct);
        assertEquals(Phase.NEED_DRAW, s.phase);
        assertEquals(discardCard, s.discard.get(s.discard.size() - 1));
        assertFalse(s.done);
    }

    @Test
    void gin_isDiscardAction_andEndsHand() {
        GinEngine eng = new GinEngine(1L, GinRules.standard());
        GameState s = new GameState(GinRules.standard());

        // Start P0 in NEED_DISCARD with 11 cards.
        // Make it so discarding "KC" leaves 10 cards that are all in a single run => deadwood 0.
        // Hand after discarding KC: AC..10C
        s.hand0.addAll(ids("AC","2C","3C","4C","5C","6C","7C","8C","9C","10C","KC"));
        s.hand1.addAll(ids("AS","KD","QH","10H","9S","8D","7S","6H","5D","4S"));

        s.stock.add(Card.fromString("2D").id);
        s.discard.add(Card.fromString("JH").id);

        s.phase = Phase.NEED_DISCARD;
        s.toAct = Player.P0;

        int discard = Card.fromString("KC").id;
        eng.step(s, Action.gin(discard));

        assertTrue(s.done);
        assertEquals(Phase.HAND_OVER, s.phase);
        assertEquals("GIN", s.terminalReason);
        assertTrue(s.rewardP0 > 0);
    }

    private static List<Integer> ids(String... cards) {
        return java.util.Arrays.stream(cards)
                .map(Card::fromString)
                .map(c -> c.id)
                .toList();
    }

    @Test
    void knock_isDiscardAction_andEndsHand_whenEligible() {
        GinEngine eng = new GinEngine(1L, GinRules.standard());
        GameState s = new GameState(GinRules.standard());

        // P0 has 11 cards and is in NEED_DISCARD.
        // After discarding 8S, remaining 10 cards form melds:
        // 2C3C4C run (0 deadwood), 7D7H7S set (0), 9H10H JH QH run (0)
        // plus AS (1 deadwood) and 5D (5 deadwood) => total 6 <= 10 => knock eligible.
        s.hand0.addAll(ids(
                "2C","3C","4C",
                        "7D","7H","7S",
                        "9H","10H","JH",
                        "AS", "8S" // discard this
        ));

        // Opponent hand (doesn't matter for legality; just to compute score)
        s.hand1.addAll(ids("KD","KC","QS","QH","9D","9C","6S","6D","3H","2D"));

        s.discard.add(Card.fromString("5H").id);
        s.stock.add(Card.fromString("AD").id);

        s.phase = Phase.NEED_DISCARD;
        s.toAct = Player.P0;

        int discard = Card.fromString("8S").id;

        // Must be legal
        assertTrue(eng.legalActions(s).contains(Action.knock(discard)));

        eng.step(s, Action.knock(discard));

        assertTrue(s.done);
        assertEquals(Phase.HAND_OVER, s.phase);
        assertEquals("KNOCK", s.terminalReason);

        // Reward sign check: could be +/- depending on opponent deadwood,
        // but it must be a finite value and game should be over.
        assertNotEquals(0.0f, (float) s.rewardP0, "Reward should not be NaN/zero by accident");
    }

    @Test
    void undercut_whenOpponentDeadwoodIsLessOrEqual_knockerLosesPlusBonus() {
        GinRules rules = GinRules.standard(); // knockThreshold=10, undercutBonus=25
        GinEngine eng = new GinEngine(1L, rules);
        GameState s = new GameState(rules);

        // P0 has 11 cards in NEED_DISCARD.
        // After discarding 8S, remaining 10 cards:
        // Melds: 2C3C4C (run), 7D7H7S (set), 9H10H JH (run) => 9 cards melded
        // Deadwood: QD (10) => kd = 10 (eligible to knock, but vulnerable to undercut)
        s.hand0.addAll(ids(
                "2C","3C","4C",
                "7D","7H","7S",
                "9H","10H","JH",
                "QD",
                "8S" // discard this to knock
        ));

        // P1 deadwood = 0 (two 5-card runs)
        s.hand1.addAll(ids(
                "AC","2C","3C","4C","5C",
                "AD","2D","3D","4D","5D"
        ));

        s.discard.add(Card.fromString("KH").id);
        s.stock.add(Card.fromString("KS").id);

        s.phase = Phase.NEED_DISCARD;
        s.toAct = Player.P0;

        int discard = Card.fromString("8S").id;

        // Should be legal: kd after discard = 10
        assertTrue(eng.legalActions(s).contains(Action.knock(discard)));

        eng.step(s, Action.knock(discard));

        assertTrue(s.done);
        assertEquals("KNOCK_UNDERCUT", s.terminalReason);

        // undercut: (od - kd) - undercutBonus = (0 - 10) - 25 = -35
        assertEquals(-35, s.rewardP0);
    }


}
