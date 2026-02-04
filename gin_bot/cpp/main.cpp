#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <torch/script.h>

#include "meld_hunter.h"
#include "open_spiel/games/gin_rummy/gin_rummy.h"
#include "open_spiel/spiel.h"

namespace {

std::vector<float> GetObservation(const open_spiel::State& state, int player) {
  return state.ObservationTensor(player);
}

std::vector<float> MaskedLogits(const std::vector<float>& logits,
                                const std::vector<open_spiel::Action>& legal) {
  std::vector<float> out(logits.size(), -1e9f);
  for (auto action : legal) {
    if (action >= 0 && static_cast<size_t>(action) < logits.size()) {
      out[action] = logits[action];
    }
  }
  return out;
}

open_spiel::Action ArgmaxMasked(const std::vector<float>& masked_logits) {
  float best = -1e30f;
  int best_idx = -1;
  for (size_t i = 0; i < masked_logits.size(); ++i) {
    if (masked_logits[i] > best) {
      best = masked_logits[i];
      best_idx = static_cast<int>(i);
    }
  }
  return best_idx;
}

open_spiel::Action SelectModelAction(torch::jit::script::Module& model,
                                     const open_spiel::State& state,
                                     int player,
                                     const std::vector<open_spiel::Action>& legal) {
  std::vector<float> obs = GetObservation(state, player);
  auto input = torch::from_blob(obs.data(), {1, static_cast<long>(obs.size())}).clone();
  std::vector<torch::jit::IValue> inputs;
  inputs.push_back(input);
  auto output = model.forward(inputs).toTuple();
  auto logits = output->elements()[0].toTensor().squeeze(0);
  std::vector<float> logits_vec(logits.data_ptr<float>(),
                                logits.data_ptr<float>() + logits.numel());
  std::vector<open_spiel::Action> filtered;
  filtered.reserve(legal.size());
  for (auto action : legal) {
    if (action >= 0 && static_cast<size_t>(action) < logits_vec.size()) {
      filtered.push_back(action);
    }
  }
  if (filtered.empty()) {
    return legal.empty() ? 0 : legal.front();
  }
  std::vector<float> masked = MaskedLogits(logits_vec, filtered);
  return ArgmaxMasked(masked);
}

open_spiel::Action SelectPolicyAction(const std::string& policy,
                                      torch::jit::script::Module* model,
                                      const open_spiel::State& state,
                                      int player,
                                      const std::vector<open_spiel::Action>& legal,
                                      std::mt19937& rng) {
  if (policy == "meld_hunter") {
    const auto* gin_state =
        dynamic_cast<const open_spiel::gin_rummy::GinRummyState*>(&state);
    if (gin_state != nullptr) {
      return gin_bot::PickMeldHunterAction(*gin_state, legal, player);
    }
  } else if (policy == "model" && model != nullptr) {
    return SelectModelAction(*model, state, player, legal);
  }
  std::uniform_int_distribution<size_t> dist(0, legal.size() - 1);
  return legal[dist(rng)];
}

open_spiel::Action SampleChance(std::mt19937& rng,
                                const std::vector<std::pair<open_spiel::Action, double>>& outcomes) {
  std::uniform_real_distribution<double> dist(0.0, 1.0);
  double r = dist(rng);
  double acc = 0.0;
  for (const auto& [action, prob] : outcomes) {
    acc += prob;
    if (r <= acc) {
      return action;
    }
  }
  return outcomes.back().first;
}

float Rollout(std::unique_ptr<open_spiel::State> state,
              std::mt19937& rng,
              int max_steps,
              int player_id,
              const std::string& rollout_policy_self,
              const std::string& rollout_policy_opp,
              torch::jit::script::Module* model) {
  int steps = 0;
  while (!state->IsTerminal() && steps < max_steps) {
    if (state->IsChanceNode()) {
      auto outcomes = state->ChanceOutcomes();
      state->ApplyAction(SampleChance(rng, outcomes));
    } else {
      int player = state->CurrentPlayer();
      auto legal = state->LegalActions(player);
      const std::string& policy = (player == player_id) ? rollout_policy_self
                                                        : rollout_policy_opp;
      state->ApplyAction(SelectPolicyAction(policy, model, *state, player, legal, rng));
    }
    steps++;
  }
  auto returns = state->Returns();
  return returns.empty() ? 0.0f : static_cast<float>(returns[0]);
}

open_spiel::Action RandomAction(std::mt19937& rng,
                                const std::vector<open_spiel::Action>& legal) {
  std::uniform_int_distribution<size_t> dist(0, legal.size() - 1);
  return legal[dist(rng)];
}

}  // namespace

struct Options {
  std::string model_path;
  int games = 100;
  int top_n = 3;
  int determinization_m = 32;
  int max_rollout_steps = 200;
  int seed = 7;
  std::string player_policy = "pimc";
  std::string opponent_policy = "random";
  std::string rollout_policy = "random";
  std::string rollout_policy_self;
  std::string rollout_policy_opp;
};

Options ParseArgs(int argc, char** argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      opts.model_path = argv[++i];
    } else if (arg == "--games" && i + 1 < argc) {
      opts.games = std::stoi(argv[++i]);
    } else if (arg == "--top_n" && i + 1 < argc) {
      opts.top_n = std::stoi(argv[++i]);
    } else if (arg == "--det_m" && i + 1 < argc) {
      opts.determinization_m = std::stoi(argv[++i]);
    } else if (arg == "--max_steps" && i + 1 < argc) {
      opts.max_rollout_steps = std::stoi(argv[++i]);
    } else if (arg == "--seed" && i + 1 < argc) {
      opts.seed = std::stoi(argv[++i]);
    } else if (arg == "--player_policy" && i + 1 < argc) {
      opts.player_policy = argv[++i];
    } else if (arg == "--opponent_policy" && i + 1 < argc) {
      opts.opponent_policy = argv[++i];
    } else if (arg == "--rollout_policy" && i + 1 < argc) {
      opts.rollout_policy = argv[++i];
    } else if (arg == "--rollout_policy_self" && i + 1 < argc) {
      opts.rollout_policy_self = argv[++i];
    } else if (arg == "--rollout_policy_opp" && i + 1 < argc) {
      opts.rollout_policy_opp = argv[++i];
    } else if (opts.model_path.empty() && arg.rfind("--", 0) != 0) {
      opts.model_path = arg;
    } else {
      std::cerr << "Unknown arg: " << arg << "\n";
    }
  }
  return opts;
}

int main(int argc, char** argv) {
  Options opts = ParseArgs(argc, argv);
  if (opts.rollout_policy_self.empty()) {
    opts.rollout_policy_self = opts.rollout_policy;
  }
  if (opts.rollout_policy_opp.empty()) {
    opts.rollout_policy_opp = opts.rollout_policy;
  }

  bool needs_model = (opts.player_policy == "pimc" ||
                      opts.rollout_policy_self == "model" ||
                      opts.rollout_policy_opp == "model");
  if (needs_model && opts.model_path.empty()) {
    std::cerr << "Usage: openspiel_pimc_bot --model <torchscript.pt> "
                 "[--games N] [--top_n N] [--det_m N] [--max_steps N] [--seed N] "
                 "[--player_policy pimc|meld_hunter|random] "
                 "[--opponent_policy random|meld_hunter] "
                 "[--rollout_policy random|meld_hunter|model] "
                 "[--rollout_policy_self random|meld_hunter|model] "
                 "[--rollout_policy_opp random|meld_hunter|model]\n";
    return 1;
  }
  std::string model_path = opts.model_path;

  torch::jit::script::Module model;
  if (needs_model) {
    try {
      model = torch::jit::load(model_path);
    } catch (const c10::Error& e) {
      std::cerr << "Failed to load model: " << e.what() << "\n";
      return 1;
    }
    model.eval();
  }

  std::mt19937 rng(opts.seed);
  auto game = open_spiel::LoadGame("gin_rummy");

  const int player_id = 0;
  torch::NoGradGuard no_grad;

  double sum = 0.0;
  double sum_sq = 0.0;
  int wins = 0;
  int losses = 0;
  int ties = 0;
  auto total_start = std::chrono::steady_clock::now();

  for (int g = 1; g <= opts.games; ++g) {
    auto state = game->NewInitialState();
    int steps = 0;
    auto start = std::chrono::steady_clock::now();

    while (!state->IsTerminal()) {
      if (state->IsChanceNode()) {
        state->ApplyAction(SampleChance(rng, state->ChanceOutcomes()));
        steps++;
        continue;
      }
      int player = state->CurrentPlayer();
      auto legal = state->LegalActions(player);

      if (player != player_id) {
        if (opts.opponent_policy == "meld_hunter") {
          const auto* gin_state =
              dynamic_cast<const open_spiel::gin_rummy::GinRummyState*>(state.get());
          if (gin_state != nullptr) {
            state->ApplyAction(gin_bot::PickMeldHunterAction(*gin_state, legal, player));
          } else {
            state->ApplyAction(RandomAction(rng, legal));
          }
        } else {
          state->ApplyAction(RandomAction(rng, legal));
        }
        steps++;
        continue;
      }

      open_spiel::Action action = -1;
      if (opts.player_policy == "meld_hunter") {
        const auto* gin_state =
            dynamic_cast<const open_spiel::gin_rummy::GinRummyState*>(state.get());
        if (gin_state != nullptr) {
          action = gin_bot::PickMeldHunterAction(*gin_state, legal, player_id);
        } else {
          action = RandomAction(rng, legal);
        }
      } else if (opts.player_policy == "random") {
        action = RandomAction(rng, legal);
      } else {
        std::vector<float> obs = GetObservation(*state, player_id);
        auto input = torch::from_blob(obs.data(), {1, static_cast<long>(obs.size())}).clone();
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(input);
        auto output = model.forward(inputs).toTuple();
        auto logits = output->elements()[0].toTensor().squeeze(0);
        std::vector<float> logits_vec(logits.data_ptr<float>(),
                                      logits.data_ptr<float>() + logits.numel());

      std::vector<float> masked = MaskedLogits(logits_vec, legal);
      std::vector<int> cand;
      cand.reserve(legal.size());
      for (auto action_id : legal) {
        if (action_id >= 0 && static_cast<size_t>(action_id) < logits_vec.size()) {
          cand.push_back(action_id);
        }
      }
      if (cand.empty()) {
        open_spiel::Action fallback =
            SelectPolicyAction("meld_hunter",
                               needs_model ? &model : nullptr,
                               *state,
                               player_id,
                               legal,
                               rng);
        state->ApplyAction(fallback);
        steps++;
        continue;
      }
      std::sort(cand.begin(), cand.end(),
                [&](int a, int b) {
                  float va = (a >= 0 && static_cast<size_t>(a) < masked.size()) ? masked[a] : -1e9f;
                  float vb = (b >= 0 && static_cast<size_t>(b) < masked.size()) ? masked[b] : -1e9f;
                  return va > vb;
                });
        if (cand.size() > static_cast<size_t>(opts.top_n)) {
          cand.resize(opts.top_n);
        }

        float best_value = -1e30f;
        int best_action = cand.front();
        for (int action_id : cand) {
          float acc = 0.0f;
          for (int i = 0; i < opts.determinization_m; ++i) {
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            auto det = state->ResampleFromInfostate(
                player_id, [&]() { return dist(rng); });
            det->ApplyAction(action_id);
            acc += Rollout(std::move(det),
                           rng,
                           opts.max_rollout_steps,
                           player_id,
                           opts.rollout_policy_self,
                           opts.rollout_policy_opp,
                           needs_model ? &model : nullptr);
          }
          float mean = acc / static_cast<float>(opts.determinization_m);
          if (mean > best_value) {
            best_value = mean;
            best_action = action_id;
          }
        }
        action = best_action;
      }

      state->ApplyAction(action);
      steps++;
    }

    auto end = std::chrono::steady_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    auto returns = state->Returns();
    double r0 = returns.empty() ? 0.0 : returns[0];
    sum += r0;
    sum_sq += r0 * r0;
    if (r0 > 0) {
      wins++;
    } else if (r0 < 0) {
      losses++;
    } else {
      ties++;
    }
    std::cout << "[pimc_cpp] game=" << g << "/" << opts.games
              << " return_p0=" << r0
              << " steps=" << steps
              << " ms=" << ms << "\n";
  }
  auto total_end = std::chrono::steady_clock::now();
  double mean = sum / static_cast<double>(opts.games);
  double var = (sum_sq / static_cast<double>(opts.games)) - (mean * mean);
  double std = var > 0.0 ? std::sqrt(var) : 0.0;
  auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(total_end - total_start).count();
  std::cout << "[pimc_cpp summary] games=" << opts.games
            << " mean=" << mean
            << " std=" << std
            << " win%=" << (100.0 * wins / static_cast<double>(opts.games))
            << " loss%=" << (100.0 * losses / static_cast<double>(opts.games))
            << " tie%=" << (100.0 * ties / static_cast<double>(opts.games))
            << " total_ms=" << total_ms
            << "\n";
  return 0;
}
