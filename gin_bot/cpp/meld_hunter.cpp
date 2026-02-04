#include "meld_hunter.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>

#include "open_spiel/games/gin_rummy/gin_rummy.h"
#include "open_spiel/games/gin_rummy/gin_rummy_utils.h"

namespace gin_bot {
namespace {

constexpr int kNumCards = 52;
constexpr int kNumRanks = 13;
constexpr int kNumSuits = 4;

int RankValue(int rank) {
  if (rank == 0) {
    return 1;
  }
  if (rank >= 1 && rank <= 9) {
    return rank + 1;
  }
  return 10;
}

int CardRank(int card) { return card % kNumRanks; }
int CardSuit(int card) { return card / kNumRanks; }

uint64_t HandMask(const std::vector<int>& ids) {
  uint64_t mask = 0;
  for (int cid : ids) {
    if (cid >= 0 && cid < kNumCards) {
      mask |= (uint64_t{1} << cid);
    }
  }
  return mask;
}

std::vector<std::pair<uint64_t, int>>& Melds() {
  static std::vector<std::pair<uint64_t, int>> melds;
  if (!melds.empty()) {
    return melds;
  }
  // Sets.
  for (int r = 0; r < kNumRanks; ++r) {
    std::vector<int> cards;
    for (int c = 0; c < kNumCards; ++c) {
      if (CardRank(c) == r) {
        cards.push_back(c);
      }
    }
    if (cards.size() != 4) {
      continue;
    }
    uint64_t base = 0;
    for (int c : cards) {
      base |= (uint64_t{1} << c);
    }
    for (size_t i = 0; i < cards.size(); ++i) {
      for (size_t j = i + 1; j < cards.size(); ++j) {
        for (size_t k = j + 1; k < cards.size(); ++k) {
          uint64_t mask = 0;
          int points = 0;
          for (int c : {cards[i], cards[j], cards[k]}) {
            mask |= (uint64_t{1} << c);
            points += RankValue(CardRank(c));
          }
          melds.push_back({mask, points});
        }
      }
    }
    int points4 = 0;
    for (int c : cards) {
      points4 += RankValue(CardRank(c));
    }
    melds.push_back({base, points4});
  }

  // Runs (same suit, length >= 3).
  for (int suit = 0; suit < kNumSuits; ++suit) {
    int by_rank[kNumRanks];
    std::fill(by_rank, by_rank + kNumRanks, -1);
    for (int c = 0; c < kNumCards; ++c) {
      if (CardSuit(c) == suit) {
        by_rank[CardRank(c)] = c;
      }
    }
    for (int start = 0; start < kNumRanks; ++start) {
      for (int end = start + 2; end < kNumRanks; ++end) {
        bool ok = true;
        uint64_t mask = 0;
        int points = 0;
        for (int r = start; r <= end; ++r) {
          if (by_rank[r] < 0) {
            ok = false;
            break;
          }
          int c = by_rank[r];
          mask |= (uint64_t{1} << c);
          points += RankValue(CardRank(c));
        }
        if (ok) {
          melds.push_back({mask, points});
        }
      }
    }
  }

  // Dedup by mask.
  std::unordered_map<uint64_t, int> best;
  for (const auto& meld : melds) {
    auto it = best.find(meld.first);
    if (it == best.end() || meld.second > it->second) {
      best[meld.first] = meld.second;
    }
  }
  melds.clear();
  melds.reserve(best.size());
  for (const auto& kv : best) {
    melds.push_back({kv.first, kv.second});
  }
  return melds;
}

int BestMeldPoints(uint64_t hand_mask,
                   std::unordered_map<uint64_t, int>& memo) {
  if (hand_mask == 0) {
    return 0;
  }
  auto it = memo.find(hand_mask);
  if (it != memo.end()) {
    return it->second;
  }
  int best = 0;
  for (const auto& meld : Melds()) {
    uint64_t meld_mask = meld.first;
    if ((meld_mask & hand_mask) == meld_mask) {
      uint64_t rem = hand_mask ^ meld_mask;
      int cand = meld.second + BestMeldPoints(rem, memo);
      if (cand > best) {
        best = cand;
      }
    }
  }
  memo[hand_mask] = best;
  return best;
}

std::pair<int, int> BestMeldedCount(uint64_t hand_mask,
                                    std::unordered_map<uint64_t, std::pair<int, int>>& memo) {
  if (hand_mask == 0) {
    return {0, 0};
  }
  auto it = memo.find(hand_mask);
  if (it != memo.end()) {
    return it->second;
  }
  int best_melded = 0;
  int best_melds = 0;
  for (const auto& meld : Melds()) {
    uint64_t meld_mask = meld.first;
    if ((meld_mask & hand_mask) == meld_mask) {
      uint64_t rem = hand_mask ^ meld_mask;
      auto rem_pair = BestMeldedCount(rem, memo);
      int melded = rem_pair.first + static_cast<int>(__builtin_popcountll(meld_mask));
      int melds = rem_pair.second + 1;
      if (melded > best_melded ||
          (melded == best_melded && melds > best_melds)) {
        best_melded = melded;
        best_melds = melds;
      }
    }
  }
  memo[hand_mask] = {best_melded, best_melds};
  return {best_melded, best_melds};
}

int MinDeadwood(const std::vector<int>& ids) {
  int total = 0;
  for (int cid : ids) {
    total += RankValue(CardRank(cid));
  }
  uint64_t mask = HandMask(ids);
  static thread_local std::unordered_map<uint64_t, int> memo;
  int best = BestMeldPoints(mask, memo);
  return total - best;
}

double HandScore(const std::vector<int>& ids) {
  int rank_counts[kNumRanks] = {0};
  bool suit_rank[kNumSuits][kNumRanks] = {};
  for (int cid : ids) {
    if (cid < 0 || cid >= kNumCards) {
      continue;
    }
    int r = CardRank(cid);
    int s = CardSuit(cid);
    rank_counts[r] += 1;
    suit_rank[s][r] = true;
  }

  int pair_count = 0;
  for (int c : rank_counts) {
    if (c == 2) {
      pair_count += 1;
    }
  }
  int run2_count = 0;
  for (int s = 0; s < kNumSuits; ++s) {
    for (int r = 0; r < kNumRanks - 1; ++r) {
      if (suit_rank[s][r] && suit_rank[s][r + 1]) {
        run2_count += 1;
      }
    }
  }

  uint64_t mask = HandMask(ids);
  static thread_local std::unordered_map<uint64_t, std::pair<int, int>> memo_melded;
  auto melded_pair = BestMeldedCount(mask, memo_melded);
  int melded_count = melded_pair.first;
  int num_melds = melded_pair.second;

  int flex_cards = 0;
  double singleton_penalty = 0.0;
  for (int cid : ids) {
    int r = CardRank(cid);
    int s = CardSuit(cid);
    int run2_neighbors = 0;
    if (r > 0 && suit_rank[s][r - 1]) {
      run2_neighbors += 1;
    }
    if (r < kNumRanks - 1 && suit_rank[s][r + 1]) {
      run2_neighbors += 1;
    }

    bool has_pair = rank_counts[r] >= 2;
    bool in_meld = rank_counts[r] >= 3;
    if (!in_meld) {
      bool left2 = r >= 2 && suit_rank[s][r - 1] && suit_rank[s][r - 2];
      bool middle = r >= 1 && r < kNumRanks - 1 && suit_rank[s][r - 1] && suit_rank[s][r + 1];
      bool right2 = r < kNumRanks - 2 && suit_rank[s][r + 1] && suit_rank[s][r + 2];
      in_meld = left2 || middle || right2;
    }

    int potential = (has_pair ? 1 : 0) + run2_neighbors;
    if (potential >= 2) {
      flex_cards += 1;
    }
    if (!in_meld && !has_pair && run2_neighbors == 0) {
      singleton_penalty += static_cast<double>(RankValue(r)) / 10.0;
    }
  }

  double phi = (1.0 * melded_count +
                0.6 * num_melds +
                0.4 * pair_count +
                0.4 * run2_count +
                0.5 * flex_cards -
                0.6 * singleton_penalty);

  int min_dw = MinDeadwood(ids);
  return (-10.0 * min_dw +
          6.0 * melded_count +
          3.0 * num_melds +
          2.0 * pair_count +
          2.0 * run2_count +
          1.5 * flex_cards +
          4.0 * phi -
          2.0 * singleton_penalty);
}

open_spiel::Action BestDiscardAction(const std::vector<int>& hand_ids,
                                     const std::vector<open_spiel::Action>& discard_actions) {
  double best_score = -1e9;
  int best_deadwood = 1e9;
  open_spiel::Action best = discard_actions.front();
  for (auto action : discard_actions) {
    if (std::find(hand_ids.begin(), hand_ids.end(), action) == hand_ids.end()) {
      continue;
    }
    std::vector<int> next_hand;
    next_hand.reserve(hand_ids.size());
    for (int c : hand_ids) {
      if (c != action) {
        next_hand.push_back(c);
      }
    }
    double score = HandScore(next_hand);
    int dw = MinDeadwood(next_hand);
    if (score > best_score || (score == best_score && dw < best_deadwood)) {
      best_score = score;
      best_deadwood = dw;
      best = action;
    }
  }
  return best;
}

bool HasAction(const std::vector<open_spiel::Action>& actions, open_spiel::Action target) {
  return std::find(actions.begin(), actions.end(), target) != actions.end();
}

}  // namespace

open_spiel::Action PickMeldHunterAction(
    const open_spiel::gin_rummy::GinRummyState& state,
    const std::vector<open_spiel::Action>& legal_actions,
    int player) {
  using open_spiel::gin_rummy::kDrawStockAction;
  using open_spiel::gin_rummy::kDrawUpcardAction;
  using open_spiel::gin_rummy::kKnockAction;
  using open_spiel::gin_rummy::kPassAction;
  using open_spiel::gin_rummy::kMeldActionBase;

  const auto hands = state.Hands();
  std::vector<int> hand_ids = hands[player];

  bool can_draw_stock = HasAction(legal_actions, kDrawStockAction);
  bool can_draw_up = HasAction(legal_actions, kDrawUpcardAction);

  if (can_draw_stock || can_draw_up) {
    if (can_draw_up && state.Upcard().has_value()) {
      int discard_top = state.Upcard().value();
      std::vector<int> with_top = hand_ids;
      with_top.push_back(discard_top);
      double current_score = HandScore(hand_ids);
      double draw_score = HandScore(with_top);
      if (with_top.size() == 11) {
        std::vector<open_spiel::Action> fake_discards;
        for (int c : with_top) {
          fake_discards.push_back(c);
        }
        open_spiel::Action best_discard = BestDiscardAction(with_top, fake_discards);
        std::vector<int> next_hand;
        next_hand.reserve(with_top.size() - 1);
        for (int c : with_top) {
          if (c != best_discard) {
            next_hand.push_back(c);
          }
        }
        draw_score = HandScore(next_hand);
      }
      if (draw_score >= current_score + 4.0) {
        return kDrawUpcardAction;
      }
    }
    if (can_draw_stock) {
      return kDrawStockAction;
    }
    return kDrawUpcardAction;
  }

  bool can_knock = HasAction(legal_actions, kKnockAction);
  if (can_knock) {
    int best_dw = 1000000;
    for (int cid : hand_ids) {
      std::vector<int> next_hand;
      next_hand.reserve(hand_ids.size() - 1);
      for (int c : hand_ids) {
        if (c != cid) {
          next_hand.push_back(c);
        }
      }
      int dw = MinDeadwood(next_hand);
      if (dw < best_dw) {
        best_dw = dw;
      }
    }
    if (best_dw <= 4) {
      return kKnockAction;
    }
  }

  std::vector<open_spiel::Action> discards;
  for (auto action : legal_actions) {
    if (action >= 0 && action < kNumCards) {
      discards.push_back(action);
    }
  }
  if (!discards.empty()) {
    return BestDiscardAction(hand_ids, discards);
  }

  for (auto action : legal_actions) {
    if (action == kPassAction) {
      return action;
    }
    if (action >= kMeldActionBase) {
      return action;
    }
  }

  return legal_actions.empty() ? 0 : legal_actions.front();
}

}  // namespace gin_bot
