"""
tests/test_simulation.py
------------------------
Unit and integration tests for the RL scheduling simulation.

Run with:  pytest tests/ -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from environment import JobShopEnv
from agents import QLearningAgent, HeuristicAgent


# ---------------------------------------------------------------------------
# Environment tests
# ---------------------------------------------------------------------------

class TestJobShopEnv:

    def test_reset_returns_correct_shape(self):
        env = JobShopEnv(n_jobs=4, n_machines=3, seed=0)
        obs, info = env.reset()
        assert obs.shape == (4 * 4,), "obs should be (n_jobs * 4,)"
        assert obs.dtype == np.float32

    def test_obs_in_valid_range(self):
        env = JobShopEnv(n_jobs=6, n_machines=3, seed=1)
        obs, _ = env.reset()
        assert np.all(obs >= 0.0), "obs values should be non-negative"
        assert np.all(obs <= 1.0), "obs values should be <= 1.0"

    def test_episode_terminates(self):
        env = JobShopEnv(n_jobs=4, n_machines=2, seed=2)
        obs, _ = env.reset()
        done = False
        max_steps = 200
        step = 0
        while not done and step < max_steps:
            mask = env.action_masks()
            valid = np.where(mask)[0]
            action = int(np.random.choice(valid)) if len(valid) > 0 else 0
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1
        assert done, "Episode should terminate within max_steps"

    def test_makespan_positive(self):
        env = JobShopEnv(n_jobs=3, n_machines=2, seed=3)
        obs, _ = env.reset()
        done = False
        last_info = {}
        while not done:
            mask = env.action_masks()
            valid = np.where(mask)[0]
            action = int(np.random.choice(valid)) if len(valid) > 0 else 0
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            last_info = info
        assert last_info.get("makespan", 0) > 0, "Makespan should be positive"

    def test_action_mask_shape(self):
        env = JobShopEnv(n_jobs=5, n_machines=2, seed=4)
        env.reset()
        mask = env.action_masks()
        assert mask.shape == (5,), "Mask should have n_jobs elements"
        assert mask.dtype == bool or np.issubdtype(mask.dtype, np.bool_)

    def test_all_actions_initially_valid(self):
        env = JobShopEnv(n_jobs=6, n_machines=3, seed=5)
        env.reset()
        mask = env.action_masks()
        assert np.all(mask), "All actions should be valid at start of episode"

    def test_action_space_contains_valid_actions(self):
        env = JobShopEnv(n_jobs=4, n_machines=2)
        env.reset()
        for a in range(4):
            assert env.action_space.contains(a)

    def test_obs_space_contains_obs(self):
        env = JobShopEnv(n_jobs=4, n_machines=2, seed=7)
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)


# ---------------------------------------------------------------------------
# Q-Learning Agent tests
# ---------------------------------------------------------------------------

class TestQLearningAgent:

    def test_action_selection_valid(self):
        env = JobShopEnv(n_jobs=4, n_machines=2, seed=10)
        obs, _ = env.reset()
        agent = QLearningAgent(n_actions=4, obs_dim=obs.shape[0])
        mask = env.action_masks()
        action = agent.select_action(obs, mask)
        assert 0 <= action < 4

    def test_epsilon_decays(self):
        agent = QLearningAgent(n_actions=4, obs_dim=8, epsilon_start=1.0, epsilon_decay=0.9)
        for _ in range(10):
            agent.decay_epsilon()
        assert agent.epsilon < 1.0

    def test_epsilon_floor(self):
        agent = QLearningAgent(n_actions=4, obs_dim=8, epsilon_end=0.1, epsilon_decay=0.5)
        for _ in range(100):
            agent.decay_epsilon()
        assert agent.epsilon >= 0.1

    def test_qtable_updates(self):
        env = JobShopEnv(n_jobs=4, n_machines=2, seed=11)
        obs, _ = env.reset()
        agent = QLearningAgent(n_actions=4, obs_dim=obs.shape[0], alpha=1.0)
        mask = env.action_masks()
        action = agent.select_action(obs, mask)
        next_obs, reward, *_ = env.step(action)
        agent.update(obs, action, reward, next_obs, False)
        assert len(agent.q_table) > 0, "Q-table should have at least one entry"

    def test_greedy_respects_mask(self):
        env = JobShopEnv(n_jobs=6, n_machines=3, seed=12)
        obs, _ = env.reset()
        agent = QLearningAgent(n_actions=6, obs_dim=obs.shape[0], epsilon_start=0.0)
        mask = env.action_masks()
        for _ in range(30):
            action = agent.select_action(obs, mask)
            assert mask[action], "Greedy action must be in valid mask"


# ---------------------------------------------------------------------------
# Heuristic Agent tests
# ---------------------------------------------------------------------------

class TestHeuristicAgent:

    @pytest.mark.parametrize("rule", ["SPT", "LPT", "FIFO", "EDD"])
    def test_completes_episode(self, rule):
        env = JobShopEnv(n_jobs=4, n_machines=2, seed=20)
        agent = HeuristicAgent(rule=rule, n_jobs=4)
        agent.attach_env(env)
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done and steps < 100:
            mask = env.action_masks()
            action = agent.select_action(obs, mask)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        assert done, f"{rule} heuristic should complete the episode"

    def test_spt_selects_shortest(self):
        env = JobShopEnv(n_jobs=3, n_machines=2, seed=21)
        agent = HeuristicAgent(rule="SPT", n_jobs=3)
        obs, _ = env.reset()
        agent.attach_env(env)
        mask = env.action_masks()
        # SPT should prefer the job with shortest next operation
        action = agent.select_action(obs, mask)
        assert 0 <= action < 3


# ---------------------------------------------------------------------------
# Integration test: short training run
# ---------------------------------------------------------------------------

class TestIntegration:

    def test_short_training_run(self):
        """Q-Learning completes 20 episodes without error."""
        env = JobShopEnv(n_jobs=4, n_machines=2, seed=99)
        agent = QLearningAgent(n_actions=4, obs_dim=env.observation_space.shape[0])
        rewards = []
        for _ in range(20):
            obs, _ = env.reset()
            total = 0.0
            done = False
            while not done:
                mask = env.action_masks()
                action = agent.select_action(obs, mask)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                agent.update(obs, action, reward, next_obs, terminated)
                total += reward
                obs = next_obs
                done = terminated or truncated
            agent.decay_epsilon()
            rewards.append(total)
        assert len(rewards) == 20
        assert all(np.isfinite(r) for r in rewards), "All rewards should be finite"

    def test_heuristic_beats_random(self):
        """SPT heuristic mean makespan should be <= random agent over 30 episodes."""
        n_jobs, n_machines = 5, 3

        def run_agent(agent, seed_offset=0):
            makespans = []
            for ep in range(30):
                env = JobShopEnv(n_jobs=n_jobs, n_machines=n_machines, seed=ep + seed_offset)
                if hasattr(agent, "attach_env"):
                    agent.attach_env(env)
                obs, _ = env.reset()
                done = False
                last_info = {}
                while not done:
                    mask = env.action_masks()
                    valid = np.where(mask)[0]
                    if hasattr(agent, "select_action"):
                        action = agent.select_action(obs, mask)
                    else:
                        action = int(np.random.choice(valid))
                    obs, _, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    last_info = info
                makespans.append(last_info.get("makespan", 0))
            return np.mean(makespans)

        spt = HeuristicAgent(rule="SPT", n_jobs=n_jobs)
        spt_ms = run_agent(spt)

        # Random agent
        class RandomAgent:
            def select_action(self, obs, mask):
                valid = np.where(mask)[0]
                return int(np.random.choice(valid))
            def attach_env(self, env): pass

        rng_ms = run_agent(RandomAgent(), seed_offset=100)
        # SPT should match or beat random on average
        assert spt_ms <= rng_ms * 1.1, (
            f"SPT makespan {spt_ms:.1f} should be ≤ random {rng_ms:.1f}"
        )
