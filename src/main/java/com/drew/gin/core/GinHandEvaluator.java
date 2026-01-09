package com.drew.gin.core;

import com.drew.gin.core.dto.MinDeadwoodRequest;
import com.drew.gin.core.dto.MinDeadwoodResponse;
import com.drew.gin.core.game.Card;
import com.drew.gin.core.game.Meld;

import java.util.*;

public final class GinHandEvaluator {

    private GinHandEvaluator() {}

    public static MinDeadwoodResponse minDeadWoodFromIntIds(List<Integer> cards) {
        List<String> stringIds = cards.stream().map(Card::toString).toList();
        MinDeadwoodRequest req = new MinDeadwoodRequest(stringIds);
        return minDeadwood(req);
    }

    public static MinDeadwoodResponse minDeadwood(MinDeadwoodRequest req) {
        List<String> in = req.cards();
        if (in == null || in.size() < 10 || in.size() > 11) {
            throw new IllegalArgumentException("cards must be length 10 or 11");
        }

        int n = in.size();
        int[] ids = new int[n];
        int[] ranks = new int[n];
        int[] suits = new int[n];

        Set<Integer> seen = new HashSet<>();
        int total = 0;

        for (int i = 0; i < n; i++) {
            Card c = Card.fromString(in.get(i));
            if (!seen.add(c.id)) throw new IllegalArgumentException("Duplicate card: " + in.get(i));
            ids[i] = c.id;
            ranks[i] = c.rank;
            suits[i] = c.suit;
            total += Card.deadwoodValueRank(c.rank);
        }

        List<Meld> melds = enumerateMelds(ranks, suits);

        // DP over subsets of cards (n <= 11 => 2^n <= 2048)
        int fullMask = (1 << n) - 1;
        int[] dp = new int[1 << n];
        int[] parentMask = new int[1 << n];
        int[] parentMeldIdx = new int[1 << n];
        Arrays.fill(parentMeldIdx, -1);

        for (int mask = 0; mask <= fullMask; mask++) {
            int best = dp[mask];

            for (int mi = 0; mi < melds.size(); mi++) {
                Meld m = melds.get(mi);
                if ((mask & m.mask()) != 0) continue; // overlap
                int nm = mask | m.mask();
                int cand = best + m.points();
                if (cand > dp[nm]) {
                    dp[nm] = cand;
                    parentMask[nm] = mask;
                    parentMeldIdx[nm] = mi;
                }
            }
        }

        int pointsMelded = dp[fullMask];
        int minDeadwood = total - pointsMelded;

        // Reconstruct chosen meld set
        List<List<String>> chosen = new ArrayList<>();
        int cur = fullMask;
        while (cur != 0 && parentMeldIdx[cur] != -1) {
            int mi = parentMeldIdx[cur];
            Meld m = melds.get(mi);
            List<String> meldCards = new ArrayList<>();
            for (int idx : m.cardIndexes()) {
                meldCards.add(Card.toString(ids[idx]));
            }
            chosen.add(meldCards);
            cur = parentMask[cur];
        }
        Collections.reverse(chosen);

        return new MinDeadwoodResponse(minDeadwood, pointsMelded, chosen);
    }

    private static List<Meld> enumerateMelds(int[] ranks, int[] suits) {
        int n = ranks.length;
        List<Meld> melds = new ArrayList<>();

        // ---- Sets: same rank, size 3 or 4 ----
        Map<Integer, List<Integer>> byRank = new HashMap<>();
        for (int i = 0; i < n; i++) byRank.computeIfAbsent(ranks[i], _k -> new ArrayList<>()).add(i);

        for (var e : byRank.entrySet()) {
            List<Integer> idxs = e.getValue();
            if (idxs.size() >= 3) {
                // all 3-combinations
                for (int a = 0; a < idxs.size(); a++) {
                    for (int b = a + 1; b < idxs.size(); b++) {
                        for (int c = b + 1; c < idxs.size(); c++) {
                            List<Integer> cards = List.of(idxs.get(a), idxs.get(b), idxs.get(c));
                            melds.add(makeMeld(cards, ranks));
                        }
                    }
                }
                // 4-set if exists
                if (idxs.size() == 4) {
                    melds.add(makeMeld(List.of(idxs.get(0), idxs.get(1), idxs.get(2), idxs.get(3)), ranks));
                }
            }
        }

        // ---- Runs: same suit, consecutive ranks, length >= 3 ----
        Map<Integer, List<Integer>> bySuit = new HashMap<>();
        for (int i = 0; i < n; i++) bySuit.computeIfAbsent(suits[i], _k -> new ArrayList<>()).add(i);

        for (var e : bySuit.entrySet()) {
            List<Integer> idxs = e.getValue();
            idxs.sort(Comparator.comparingInt(i -> ranks[i]));

            // If duplicate ranks in same suit exist (shouldn't), skip weirdness
            // Build all maximal consecutive segments and then all sub-runs length>=3
            for (int start = 0; start < idxs.size(); start++) {
                int prevRank = ranks[idxs.get(start)];
                List<Integer> segment = new ArrayList<>();
                segment.add(idxs.get(start));

                for (int j = start + 1; j < idxs.size(); j++) {
                    int r = ranks[idxs.get(j)];
                    if (r == prevRank + 1) {
                        segment.add(idxs.get(j));
                        prevRank = r;
                    } else if (r == prevRank) {
                        // same rank in same suit shouldn't happen in a valid deck
                    } else {
                        // segment ended
                        addAllSubRuns(segment, melds, ranks);
                        segment.clear();
                        segment.add(idxs.get(j));
                        prevRank = r;
                    }
                }
                addAllSubRuns(segment, melds, ranks);
            }
        }

        // Deduplicate identical meld masks (can happen via segment loops)
        Map<Integer, Meld> unique = new HashMap<>();
        for (Meld m : melds) unique.putIfAbsent(m.mask(), m);
        return new ArrayList<>(unique.values());
    }

    private static void addAllSubRuns(List<Integer> seg, List<Meld> out, int[] ranks) {
        if (seg.size() < 3) return;
        // seg is consecutive ranks in same suit
        for (int i = 0; i < seg.size(); i++) {
            for (int j = i + 2; j < seg.size(); j++) {
                List<Integer> run = seg.subList(i, j + 1);
                out.add(makeMeld(new ArrayList<>(run), ranks));
            }
        }
    }

    private static Meld makeMeld(List<Integer> cardIndexes, int[] ranks) {
        int mask = 0;
        int points = 0;
        for (int idx : cardIndexes) {
            mask |= (1 << idx);
            points += Card.deadwoodValueRank(ranks[idx]);
        }
        return new Meld(mask, points, List.copyOf(cardIndexes));
    }
}
