package com.drew.gin.core.game;

import java.util.Locale;

public final class Card {
    // id: suit*13 + rank, rank: 0..12 (A..K), suit: 0..3 (C,D,H,S)
    public final int id;
    public final int rank;
    public final int suit;

    private Card(int id, int rank, int suit) {
        this.id = id;
        this.rank = rank;
        this.suit = suit;
    }

    public static Card fromString(String s) {
        if (s == null) throw new IllegalArgumentException("Card is null");
        s = s.trim().toUpperCase(Locale.ROOT);
        if (s.length() < 2 || s.length() > 3) throw new IllegalArgumentException("Bad card: " + s);

        char suitCh = s.charAt(s.length() - 1);
        int suit = switch (suitCh) {
            case 'C' -> 0;
            case 'D' -> 1;
            case 'H' -> 2;
            case 'S' -> 3;
            default -> throw new IllegalArgumentException("Bad suit in card: " + s);
        };

        String r = s.substring(0, s.length() - 1);
        int rank = switch (r) {
            case "A" -> 0;
            case "2" -> 1;
            case "3" -> 2;
            case "4" -> 3;
            case "5" -> 4;
            case "6" -> 5;
            case "7" -> 6;
            case "8" -> 7;
            case "9" -> 8;
            case "10" -> 9;
            case "J" -> 10;
            case "Q" -> 11;
            case "K" -> 12;
            default -> throw new IllegalArgumentException("Bad rank in card: " + s);
        };

        int id = suit * 13 + rank;
        return new Card(id, rank, suit);
    }

    public static String toString(int id) {
        int suit = id / 13;
        int rank = id % 13;
        String r = switch (rank) {
            case 0 -> "A";
            case 1 -> "2";
            case 2 -> "3";
            case 3 -> "4";
            case 4 -> "5";
            case 5 -> "6";
            case 6 -> "7";
            case 7 -> "8";
            case 8 -> "9";
            case 9 -> "10";
            case 10 -> "J";
            case 11 -> "Q";
            case 12 -> "K";
            default -> throw new IllegalStateException();
        };
        char s = switch (suit) {
            case 0 -> 'C';
            case 1 -> 'D';
            case 2 -> 'H';
            case 3 -> 'S';
            default -> throw new IllegalStateException();
        };
        return r + s;
    }

    public static int deadwoodValueRank(int rank) {
        // A=1, 2..10 = pip, J/Q/K=10
        if (rank == 0) return 1;
        if (rank >= 9) return 10;
        return rank + 1;
    }
}
