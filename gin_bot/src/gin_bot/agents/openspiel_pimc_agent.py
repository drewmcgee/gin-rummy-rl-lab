from __future__ import annotations

import random
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from gin_bot.envs.openspiel_env import (
    build_model_obs_from_state,
    legal_mask_from_openspiel,
    meld_hunter_action_from_openspiel,
    model_action_to_openspiel_with_pass,
)
from gin_bot.meld_hunter_bot import _min_deadwood


class OpenSpielPIMCAgent:
    def __init__(
        self,
        ppo_model: torch.nn.Module,
        *,
        device: str,
        game,
        player_id: int = 0,
        top_n: int = 8,
        determinization_m: int = 16,
        rollout_policy: str = "random",
        rollout_policy_self: Optional[str] = None,
        rollout_policy_opp: Optional[str] = None,
        reward_mode: str = "fixed_outcome",
        max_rollout_steps: int = 200,
        seed: Optional[int] = None,
        bc_model: Optional[torch.nn.Module] = None,
        debug: bool = False,
        force_include_gin: bool = False,
        knock_max_deadwood: int = -1,
        obs_key: str = "obs",
        action_space: str = "ours",
        mcts_sims: int = 64,
        mcts_rollouts: int = 8,
        mcts_uct_c: float = 1.4,
        mcts_seed: int = 0,
        mcts_max_memory_mb: int = 2048,
        ismcts_sims: int = 64,
        ismcts_rollouts: int = 8,
        ismcts_uct_c: float = 1.4,
        ismcts_seed: int = 0,
        ismcts_max_world_samples: int = -1,
        leaf_depth: int = 0,
        leaf_value: str = "value",
        leaf_rollout_prob: float = 0.0,
        branch_depth: int = 0,
        branch_top_n: int = 2,
        belief_model: Optional[torch.nn.Module] = None,
        belief_resample_factor: int = 1,
        belief_temperature: float = 1.0,
    ):
        self.ppo_model = ppo_model
        self.bc_model = bc_model
        self.device = device
        self.player_id = player_id
        self.top_n = top_n
        self.determinization_m = determinization_m
        self.rollout_policy = rollout_policy
        self.rollout_policy_self = rollout_policy_self or rollout_policy
        self.rollout_policy_opp = rollout_policy_opp or rollout_policy
        self.reward_mode = reward_mode
        self.max_rollout_steps = max_rollout_steps
        self.rng = random.Random(seed)
        self.debug = debug
        self.force_include_gin = force_include_gin
        self.knock_max_deadwood = knock_max_deadwood
        self.obs_key = obs_key
        self.action_space = action_space
        self.game = game
        self.mcts_bot = None
        self.ismcts_bot = None
        self.leaf_depth = int(leaf_depth)
        self.leaf_value = str(leaf_value)
        self.leaf_rollout_prob = float(leaf_rollout_prob)
        self.branch_depth = int(branch_depth)
        self.branch_top_n = int(branch_top_n)
        self.belief_model = belief_model
        self.belief_resample_factor = max(1, int(belief_resample_factor))
        self.belief_temperature = float(belief_temperature)
        if self.belief_model is not None:
            self.belief_model.eval()

        import pyspiel  # type: ignore
        evaluator = pyspiel.RandomRolloutEvaluator(mcts_rollouts, int(mcts_seed))
        if self.rollout_policy == "mcts":
            self.mcts_bot = pyspiel.MCTSBot(
                self.game,
                evaluator,
                float(mcts_uct_c),
                int(mcts_sims),
                int(mcts_max_memory_mb),
                False,
                int(mcts_seed),
                False,
                pyspiel.ChildSelectionPolicy.UCT,
            )
        if self.rollout_policy == "ismcts":
            evaluator = pyspiel.RandomRolloutEvaluator(ismcts_rollouts, int(ismcts_seed))
            self.ismcts_bot = pyspiel.ISMCTSBot(
                int(ismcts_seed),
                evaluator,
                float(ismcts_uct_c),
                int(ismcts_sims),
                int(ismcts_max_world_samples),
                pyspiel.ISMCTSFinalPolicyType.NORMALIZED_VISIT_COUNT,
                False,
                False,
            )

    def _candidate_actions(
        self,
        obs_vec: np.ndarray,
        legal_actions: Sequence[int],
        hand_ids: Sequence[int],
    ) -> List[int]:
        obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.ppo_model(obs_t)
        logits = logits.squeeze(0)
        if self.action_space == "openspiel":
            mask_np = np.zeros(56, dtype=np.bool_)
            for a in legal_actions:
                if 0 <= a <= 55:
                    mask_np[a] = True
        else:
            mask_np = legal_mask_from_openspiel(legal_actions)
        mask_t = torch.tensor(mask_np, dtype=torch.bool, device=self.device)
        neg_inf = torch.finfo(logits.dtype).min
        masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=self.device, dtype=logits.dtype))
        probs = torch.softmax(masked_logits, dim=-1).cpu().numpy()

        legal_idxs = [i for i, v in enumerate(mask_np) if v]
        legal_probs = [(i, probs[i]) for i in legal_idxs]
        legal_probs.sort(key=lambda x: x[1], reverse=True)
        cand = [i for i, _ in legal_probs[: self.top_n]]

        if self.knock_max_deadwood >= 0:
            deadwood = int(_min_deadwood(list(hand_ids)))
            if deadwood > self.knock_max_deadwood:
                cand = [i for i in cand if not (54 <= i < 158)]

        if self.force_include_gin and self.action_space != "openspiel":
            for idx in range(106, 158):
                if idx not in cand:
                    cand.append(idx)
                    break

        return cand

    def _candidate_actions_from_state(self, state, player_id: int) -> List[int]:
        legal = list(state.legal_actions())
        if self.obs_key == "obs_644":
            obs_vec = np.array(state.observation_tensor(player_id), dtype=np.float32)
            hand_ids = state.hands()[player_id]
        else:
            obs_vec = build_model_obs_from_state(
                state,
                player_id,
                np.zeros(52, dtype=np.float32),
                np.zeros(52, dtype=np.float32),
                0,
                0,
            )
            hand_ids = state.hands()[player_id]
        return self._candidate_actions(obs_vec, legal, hand_ids)

    def _rollout_action(
        self,
        state,
        player_id: int,
    ) -> int:
        legal = list(state.legal_actions())
        policy = self.rollout_policy_self if player_id == self.player_id else self.rollout_policy_opp
        if policy == "random":
            return self.rng.choice(legal)
        if policy == "meld_hunter":
            return meld_hunter_action_from_openspiel(
                state,
                player_id,
                legal,
                np.zeros(52, dtype=np.float32),
                np.zeros(52, dtype=np.float32),
                0,
                0,
            )
        if policy == "mcts" and self.mcts_bot is not None:
            return int(self.mcts_bot.step(state.clone()))
        if policy == "ismcts" and self.ismcts_bot is not None:
            return int(self.ismcts_bot.step(state.clone()))

        model = self.ppo_model if policy == "ppo" else self.bc_model
        if model is None:
            return self.rng.choice(legal)

        if self.obs_key == "obs_644":
            obs_vec = np.array(state.observation_tensor(player_id), dtype=np.float32)
        else:
            obs_vec = build_model_obs_from_state(
                state,
                player_id,
                np.zeros(52, dtype=np.float32),
                np.zeros(52, dtype=np.float32),
                0,
                0,
            )
        obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(obs_t)
        logits = logits.squeeze(0)
        if self.action_space == "openspiel":
            mask_np = np.zeros(56, dtype=np.bool_)
            for a in legal:
                if 0 <= a <= 55:
                    mask_np[a] = True
        else:
            mask_np = legal_mask_from_openspiel(legal)
        if not mask_np.any():
            return self.rng.choice(legal)
        mask_t = torch.tensor(mask_np, dtype=torch.bool, device=self.device)
        neg_inf = torch.finfo(logits.dtype).min
        masked_logits = torch.where(mask_t, logits, torch.tensor(neg_inf, device=self.device, dtype=logits.dtype))
        act_idx = int(torch.argmax(masked_logits).item())
        if self.action_space == "openspiel":
            return act_idx if act_idx in legal else self.rng.choice(legal)
        return model_action_to_openspiel_with_pass(act_idx, legal)

    def _reward_from_returns(self, returns: Sequence[float]) -> float:
        score = float(returns[self.player_id])
        if self.reward_mode == "score":
            return score
        if score == 0:
            return 0.0
        return 1.0 if score > 0 else -1.0

    def _value_from_model(self, state, player_id: int) -> float:
        if self.obs_key == "obs_644":
            obs_vec = np.array(state.observation_tensor(player_id), dtype=np.float32)
        else:
            obs_vec = build_model_obs_from_state(
                state,
                player_id,
                np.zeros(52, dtype=np.float32),
                np.zeros(52, dtype=np.float32),
                0,
                0,
            )
        obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            _logits, values = self.ppo_model(obs_t)
        return float(values.squeeze(0).item())

    def _rollout_to_terminal(self, sim_state) -> float:
        steps = 0
        while not sim_state.is_terminal() and steps < self.max_rollout_steps:
            if sim_state.is_chance_node():
                outcomes = sim_state.chance_outcomes()
                sim_state.apply_action(self.rng.choice(outcomes)[0])
                continue
            action = self._rollout_action(sim_state, sim_state.current_player())
            sim_state.apply_action(action)
            steps += 1
        return self._reward_from_returns(sim_state.returns())

    def _evaluate_leaf(self, sim_state, player_id: int) -> float:
        if self.leaf_rollout_prob > 0.0 and self.rng.random() < self.leaf_rollout_prob:
            return self._rollout_to_terminal(sim_state)
        if self.leaf_value == "value":
            return self._value_from_model(sim_state, player_id)
        return self._rollout_to_terminal(sim_state)

    def _simulate_with_leaf(self, sim_state, player_id: int) -> float:
        depth = max(self.leaf_depth, 0)
        steps = 0
        while not sim_state.is_terminal() and depth > 0 and steps < self.max_rollout_steps:
            if sim_state.is_chance_node():
                outcomes = sim_state.chance_outcomes()
                sim_state.apply_action(self.rng.choice(outcomes)[0])
                continue
            action = self._rollout_action(sim_state, sim_state.current_player())
            sim_state.apply_action(action)
            depth -= 1
            steps += 1
        if sim_state.is_terminal():
            return self._reward_from_returns(sim_state.returns())
        return self._evaluate_leaf(sim_state, player_id)

    def _branching_value(self, sim_state, depth: int, player_id: int) -> float:
        if sim_state.is_terminal():
            return self._reward_from_returns(sim_state.returns())
        if depth <= 0:
            return self._simulate_with_leaf(sim_state, player_id)
        if sim_state.is_chance_node():
            outcomes = sim_state.chance_outcomes()
            sim_state.apply_action(self.rng.choice(outcomes)[0])
            return self._branching_value(sim_state, depth, player_id)

        actor = sim_state.current_player()
        cand = self._candidate_actions_from_state(sim_state, actor)
        if not cand:
            legal = list(sim_state.legal_actions())
            sim_state.apply_action(self.rng.choice(legal))
            return self._branching_value(sim_state, depth - 1, player_id)

        cand = cand[: max(self.branch_top_n, 1)]
        values: List[float] = []
        for idx in cand:
            next_state = sim_state.clone()
            sim_legal = list(next_state.legal_actions())
            if self.action_space == "openspiel":
                action = idx
            else:
                action = model_action_to_openspiel_with_pass(idx, sim_legal)
            if action not in sim_legal:
                values.append(-1.0)
                continue
            next_state.apply_action(action)
            values.append(self._branching_value(next_state, depth - 1, player_id))
        return float(np.mean(values)) if values else -1.0

    def _belief_probs(self, root_state, player_id: int, env) -> np.ndarray:
        obs_vec = np.array(root_state.observation_tensor(player_id), dtype=np.float32)
        obs_t = torch.tensor(obs_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.belief_model(obs_t)
            probs = torch.sigmoid(logits).cpu().numpy().squeeze(0)
        # Clamp impossible cards to 0 and known pickups to 1.
        known_pickups = env.pickups_p1 if player_id == 0 else env.pickups_p0
        impossible = np.zeros_like(probs)
        for cid in root_state.hands()[player_id]:
            impossible[int(cid)] = 1.0
        for cid in root_state.discard_pile():
            impossible[int(cid)] = 1.0
        upcard = root_state.upcard()
        if upcard is not None and upcard >= 0:
            impossible[int(upcard)] = 1.0
        probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
        probs = probs * (1.0 - impossible)
        probs = np.where(known_pickups > 0.5, 1.0, probs)
        return probs

    def _sample_determinizations(self, root_state, player_id: int, env) -> List:
        if self.belief_model is None:
            return [
                root_state.resample_from_infostate(player_id, self.rng.random)
                for _ in range(self.determinization_m)
            ]

        probs = self._belief_probs(root_state, player_id, env)
        opp_id = 1 - player_id
        sample_count = self.determinization_m * self.belief_resample_factor
        det_states = [
            root_state.resample_from_infostate(player_id, self.rng.random)
            for _ in range(sample_count)
        ]
        log_weights = []
        for det_state in det_states:
            hand = det_state.hands()[opp_id]
            logp = 0.0
            for cid in hand:
                logp += float(np.log(probs[int(cid)]))
            log_weights.append(logp)
        log_weights = np.array(log_weights, dtype=np.float64)
        log_weights -= np.max(log_weights)
        weights = np.exp(log_weights / max(self.belief_temperature, 1e-6))
        if np.all(weights == 0):
            weights = np.ones_like(weights)
        weights /= weights.sum()
        rng = np.random.default_rng(self.rng.randint(0, 2**31 - 1))
        idx = rng.choice(len(det_states), size=self.determinization_m, replace=True, p=weights)
        return [det_states[i] for i in idx]

    def select_action(self, env, player_id: int) -> Tuple[int, int, List[int], List[float]]:
        start = time.time()
        root_state = env.state
        legal = list(root_state.legal_actions())

        if self.obs_key == "obs_644":
            obs_vec = np.array(root_state.observation_tensor(player_id), dtype=np.float32)
            hand_ids = root_state.hands()[player_id]
        else:
            obs_vec = build_model_obs_from_state(
                root_state,
                player_id,
                env.discards_p1 if player_id == 0 else env.discards_p0,
                env.pickups_p1 if player_id == 0 else env.pickups_p0,
                env.turn_count,
                env.draw_count,
            )
            hand_ids = root_state.hands()[player_id]
        cand = self._candidate_actions(obs_vec, legal, hand_ids)
        if not cand:
            fallback = self.rng.choice(legal)
            return fallback, -1, [], []

        determinizations = self._sample_determinizations(root_state, player_id, env)

        best_idx = cand[0]
        best_value = -1e9
        cand_values: List[float] = []
        for idx in cand:
            values = []
            for det_state in determinizations:
                sim_state = det_state.clone()
                sim_legal = list(sim_state.legal_actions())
                if self.action_space == "openspiel":
                    action = idx
                else:
                    action = model_action_to_openspiel_with_pass(idx, sim_legal)
                if action not in sim_legal:
                    values.append(-1.0)
                    continue
                sim_state.apply_action(action)
                while sim_state.is_chance_node():
                    outcomes = sim_state.chance_outcomes()
                    sim_state.apply_action(self.rng.choice(outcomes)[0])
                if self.branch_depth > 0:
                    values.append(self._branching_value(sim_state, self.branch_depth, player_id))
                elif self.leaf_depth > 0 or self.leaf_value == "value":
                    values.append(self._simulate_with_leaf(sim_state, player_id))
                else:
                    values.append(self._rollout_to_terminal(sim_state))
            mean_value = float(np.mean(values)) if values else -1e9
            cand_values.append(mean_value)
            if mean_value > best_value:
                best_value = mean_value
                best_idx = idx

        if self.action_space == "openspiel":
            chosen = best_idx if best_idx in legal else self.rng.choice(legal)
        else:
            chosen = model_action_to_openspiel_with_pass(best_idx, legal)
        if self.debug:
            elapsed = (time.time() - start) * 1000.0
            print(f"[openspiel_pimc] cand={len(cand)} M={self.determinization_m} value={best_value:.3f} ms={elapsed:.1f}")
        return chosen, best_idx, cand, cand_values
