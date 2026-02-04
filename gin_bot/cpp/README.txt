OpenSpiel C++ PIMC Bot (TorchScript)
====================================

Requirements
------------
- OpenSpiel source checkout with C++ build outputs.
- LibTorch installed locally.

Setup
-----
1) Clone OpenSpiel source into `third_party/open_spiel`:
   - If network is blocked, copy a local checkout into `third_party/open_spiel`.

2) Build OpenSpiel C++ library:
   - mkdir -p third_party/open_spiel/build
   - cd third_party/open_spiel/build
   - cmake .. -DCMAKE_BUILD_TYPE=Release
   - cmake --build . -j

3) Export TorchScript:
   python -m gin_bot.export_torchscript \
     --checkpoint gin_bot/checkpoints/experiments/2026_01_28_openspiel_644_distill/2026_01_28_openspiel_644_distill_os_native_soft.pt \
     --out gin_bot/checkpoints/experiments/2026_01_28_openspiel_644_distill/os_native_soft.torchscript.pt \
     --obs_dim 644 \
     --n_actions 56 \
     --model_hidden 512 \
     --model_layers 3

Build
-----
From `gin_bot/cpp`:
  mkdir -p build
  cd build
  cmake .. -DOPEN_SPIEL_DIR=../../third_party/open_spiel -DCMAKE_PREFIX_PATH=/path/to/libtorch
  cmake --build . -j

Run
---
  ./openspiel_pimc_bot ../../checkpoints/experiments/2026_01_28_openspiel_644_distill/os_native_soft.torchscript.pt \
    --games 100 --top_n 3 --det_m 32 --max_steps 200 --seed 7 \
    --player_policy pimc --opponent_policy meld_hunter --rollout_policy meld_hunter

Mixed rollout example (model for self, meld_hunter for opponent):
  ./openspiel_pimc_bot ../../checkpoints/experiments/2026_01_28_openspiel_644_distill/os_native_soft.torchscript.pt \
    --games 100 --top_n 3 --det_m 32 --max_steps 200 --seed 7 \
    --player_policy pimc --opponent_policy meld_hunter \
    --rollout_policy_self model --rollout_policy_opp meld_hunter

Timing note (10 games, top_n=3, M=32, max_steps=200, meld_hunter opponent):
- C++ PIMC: [pimc_cpp summary] games=10 mean=9.9 std=45.7962 win%=60 loss%=40 tie%=0 total_ms=28113
  real 28.72 / user 28.32 / sys 0.12
- Python OpenSpiel PIMC: [eval summary] opp=meld games=10 mean=-59.80 std=7.39 p0_win%=0.0 p1_win%=100.0 ties=0
  real 32.98 / user 32.29 / sys 0.26
