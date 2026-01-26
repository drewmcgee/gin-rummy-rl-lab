# gin-server

Gin Rummy experimentation stack with:

- a Spring Boot Java server for Gin Rummy game state, REST APIs, and a gRPC environment service
- Python RL agents and training scripts for PPO, behavior cloning, belief modeling, and PIMC-style evaluation
- C++/LibTorch utilities for higher-throughput rollout and inference experiments

The project is intended for imperfect-information reinforcement learning experiments, not as a packaged production service.

## Layout

```text
src/main/java/          Java game engine, API, and gRPC service
src/main/proto/         gRPC proto definition
pyclient/               small generated Python client helpers
gin_bot/                Python training, evaluation, and agent code
gin_bot/cpp/            C++/LibTorch rollout/inference experiments
```

Large local dependencies, checkpoints, virtual environments, and generated build outputs are intentionally ignored.

## Java Server

Run tests:

```bash
./mvnw test
```

Run the server:

```bash
./mvnw spring-boot:run
```

By default the gRPC service listens on port `9090`.

## Python Bot

Install the Python package in a local environment:

```bash
cd gin_bot
python -m pip install -e .
```

The Python code expects the Java gRPC environment to be running for training and evaluation flows that use the server-backed environment.
