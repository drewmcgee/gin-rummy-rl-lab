#ifndef GIN_BOT_MELD_HUNTER_H_
#define GIN_BOT_MELD_HUNTER_H_

#include <vector>

#include "open_spiel/games/gin_rummy/gin_rummy.h"

namespace gin_bot {

open_spiel::Action PickMeldHunterAction(
    const open_spiel::gin_rummy::GinRummyState& state,
    const std::vector<open_spiel::Action>& legal_actions,
    int player);

}  // namespace gin_bot

#endif  // GIN_BOT_MELD_HUNTER_H_
