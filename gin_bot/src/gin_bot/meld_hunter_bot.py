from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

from gin_bot import ginrl_pb2 as pb

N_CARDS = 52
CARD_RANKS = [i % 13 for i in range(N_CARDS)]
CARD_SUITS = [i // 13 for i in range(N_CARDS)]


def _rank_value(rank: int) -> int:
    if rank == 0:
        return 1
    if 1 <= rank <= 9:
        return rank + 1
    return 10


def _hand_ids(obs: pb.Observation) -> List[int]:
    if int(obs.to_act) == 0:
        return [int(c) for c in list(obs.hand_p0)]
    return [int(c) for c in list(obs.hand_p1)]


def _hand_mask(ids: List[int]) -> int:
    m = 0
    for cid in ids:
        if 0 <= cid < N_CARDS:
            m |= 1 << cid
    return m


def _precompute_melds() -> List[Tuple[int, int]]:
    melds: List[Tuple[int, int]] = []

    # Sets (3 or 4 of same rank)
    for r in range(13):
        cards = [c for c in range(N_CARDS) if CARD_RANKS[c] == r]
        if len(cards) != 4:
            continue
        base = 0
        for c in cards:
            base |= (1 << c)

        from itertools import combinations

        for combo in combinations(cards, 3):
            mask = 0
            points = 0
            for c in combo:
                mask |= (1 << c)
                points += _rank_value(CARD_RANKS[c])
            melds.append((mask, points))

        points4 = sum(_rank_value(CARD_RANKS[c]) for c in cards)
        melds.append((base, points4))

    # Runs (same suit, length >= 3)
    for suit in range(4):
        suit_cards = [c for c in range(N_CARDS) if CARD_SUITS[c] == suit]
        by_rank = {CARD_RANKS[c]: c for c in suit_cards}
        for start in range(13):
            for end in range(start + 2, 13):
                ok = True
                mask = 0
                points = 0
                for r in range(start, end + 1):
                    if r not in by_rank:
                        ok = False
                        break
                    c = by_rank[r]
                    mask |= (1 << c)
                    points += _rank_value(CARD_RANKS[c])
                if ok:
                    melds.append((mask, points))

    # Remove duplicates
    seen: Dict[int, int] = {}
    for mask, pts in melds:
        seen[mask] = max(seen.get(mask, 0), pts)
    return list(seen.items())


_MELDS = _precompute_melds()


@lru_cache(maxsize=200_000)
def _best_meld_points(hand_mask: int) -> int:
    if hand_mask == 0:
        return 0
    best = 0
    for meld_mask, points in _MELDS:
        if (meld_mask & hand_mask) == meld_mask:
            rem = hand_mask ^ meld_mask
            cand = points + _best_meld_points(rem)
            if cand > best:
                best = cand
    return best


@lru_cache(maxsize=200_000)
def _best_melded_count(hand_mask: int) -> Tuple[int, int]:
    if hand_mask == 0:
        return 0, 0
    best_melded = 0
    best_melds = 0
    for meld_mask, _points in _MELDS:
        if (meld_mask & hand_mask) == meld_mask:
            rem = hand_mask ^ meld_mask
            melded_rem, melds_rem = _best_melded_count(rem)
            melded = melded_rem + int(meld_mask.bit_count())
            melds = melds_rem + 1
            if melded > best_melded or (melded == best_melded and melds > best_melds):
                best_melded = melded
                best_melds = melds
    return best_melded, best_melds


def _structure_stats(ids: List[int]) -> Tuple[int, int, int, int, int, float, float]:
    cards = [cid for cid in ids if 0 <= cid < N_CARDS]
    if not cards:
        return 0, 0, 0, 0, 0, 0.0, 0.0

    rank_counts = [0] * 13
    suit_rank = [[False] * 13 for _ in range(4)]
    for cid in cards:
        r = CARD_RANKS[cid]
        s = CARD_SUITS[cid]
        rank_counts[r] += 1
        suit_rank[s][r] = True

    pair_count = sum(1 for c in rank_counts if c == 2)
    run2_count = 0
    for s in range(4):
        for r in range(12):
            if suit_rank[s][r] and suit_rank[s][r + 1]:
                run2_count += 1

    hand_mask = _hand_mask(cards)
    melded_count, num_melds = _best_melded_count(hand_mask)

    flex_cards = 0
    singleton_penalty = 0.0
    for cid in cards:
        r = CARD_RANKS[cid]
        s = CARD_SUITS[cid]
        run2_neighbors = 0
        if r > 0 and suit_rank[s][r - 1]:
            run2_neighbors += 1
        if r < 12 and suit_rank[s][r + 1]:
            run2_neighbors += 1

        has_pair = rank_counts[r] >= 2
        in_meld = False
        if rank_counts[r] >= 3:
            in_meld = True
        if not in_meld:
            left2 = r >= 2 and suit_rank[s][r - 1] and suit_rank[s][r - 2]
            middle = r >= 1 and r < 12 and suit_rank[s][r - 1] and suit_rank[s][r + 1]
            right2 = r < 11 and suit_rank[s][r + 1] and suit_rank[s][r + 2]
            in_meld = left2 or middle or right2

        potential_count = (1 if has_pair else 0) + run2_neighbors
        if potential_count >= 2:
            flex_cards += 1

        if not in_meld and not has_pair and run2_neighbors == 0:
            singleton_penalty += float(_rank_value(r)) / 10.0

    phi = (
        1.0 * melded_count
        + 0.6 * num_melds
        + 0.4 * pair_count
        + 0.4 * run2_count
        + 0.5 * flex_cards
        - 0.6 * singleton_penalty
    )
    return melded_count, num_melds, pair_count, run2_count, flex_cards, singleton_penalty, phi


def _min_deadwood(ids: List[int]) -> int:
    total = sum(_rank_value(CARD_RANKS[cid]) for cid in ids if 0 <= cid < N_CARDS)
    mask = _hand_mask(ids)
    best_meld_points = _best_meld_points(mask)
    return total - best_meld_points


def _hand_score(ids: List[int]) -> float:
    min_dw = _min_deadwood(ids)
    melded_count, num_melds, pair_count, run2_count, flex_cards, singleton_penalty, phi = _structure_stats(ids)
    return (
        -10.0 * min_dw
        + 6.0 * melded_count
        + 3.0 * num_melds
        + 2.0 * pair_count
        + 2.0 * run2_count
        + 1.5 * flex_cards
        + 4.0 * phi
        - 2.0 * singleton_penalty
    )


def _by_type(legal: List[pb.Action]) -> Dict[int, List[pb.Action]]:
    out: Dict[int, List[pb.Action]] = {}
    for a in legal:
        out.setdefault(a.type, []).append(a)
    return out


def _best_discard_action(hand_ids: List[int], discard_actions: List[pb.Action]) -> pb.Action:
    best = None
    best_score = -1e9
    best_deadwood = 10_000
    for a in discard_actions:
        cid = int(a.card_id)
        if cid not in hand_ids:
            continue
        next_hand = [c for c in hand_ids if c != cid]
        score = _hand_score(next_hand)
        dw = _min_deadwood(next_hand)
        if score > best_score or (score == best_score and dw < best_deadwood):
            best_score = score
            best_deadwood = dw
            best = a
    return best if best is not None else discard_actions[0]


def pick_action_meld_hunter(obs: pb.Observation, legal: List[pb.Action]) -> pb.Action:
    by_type = _by_type(legal)

    if pb.GIN in by_type:
        return by_type[pb.GIN][0]

    hand_ids = _hand_ids(obs)

    # Draw decision: prefer discard when it improves hand score meaningfully.
    if pb.DRAW_STOCK in by_type or pb.DRAW_DISCARD in by_type:
        if pb.DRAW_DISCARD in by_type and int(obs.discard_top) >= 0:
            discard_top = int(obs.discard_top)
            hand_with_top = hand_ids + [discard_top]

            current_score = _hand_score(hand_ids)
            best_after_draw = None
            if len(hand_with_top) == 11:
                discard_actions = [pb.Action(type=pb.DISCARD, card_id=cid) for cid in hand_with_top]
                best_after_draw = _best_discard_action(hand_with_top, discard_actions)
                next_hand = [c for c in hand_with_top if c != int(best_after_draw.card_id)]
                draw_score = _hand_score(next_hand)
            else:
                draw_score = _hand_score(hand_with_top)

            if draw_score >= current_score + 4.0:
                return by_type[pb.DRAW_DISCARD][0]

        if pb.DRAW_STOCK in by_type:
            return by_type[pb.DRAW_STOCK][0]
        return by_type[pb.DRAW_DISCARD][0]

    discards = by_type.get(pb.DISCARD, [])
    knocks = by_type.get(pb.KNOCK, [])
    gins = by_type.get(pb.GIN, [])

    # Prefer gin if available.
    if gins:
        return gins[0]

    # Only knock when deadwood is very low to set undercut traps.
    if knocks:
        best_knock = None
        best_dw = 10_000
        for a in knocks:
            cid = int(a.card_id)
            if cid not in hand_ids:
                continue
            next_hand = [c for c in hand_ids if c != cid]
            dw = _min_deadwood(next_hand)
            if dw < best_dw:
                best_dw = dw
                best_knock = a
        if best_knock is not None and best_dw <= 4:
            return best_knock

    if discards:
        return _best_discard_action(hand_ids, discards)

    return legal[0]
