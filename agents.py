"""
agents.py
---------
Three scheduling agents — grounded in Rahman et al. (2025).

Agents implemented
──────────────────
1. QLearningAgent   — tabular Q-Learning with discretised state bins.
                      Paper ref: Table 3 [74], [72]: Q-learning for
                      adaptive control in nonlinear manufacturing processes
                      and multi-agent scheduling for robotic assembly lines.

2. DQNAgent         — Deep Q-Network with experience replay and
                      target network.
                      Paper ref: Table 3 [117]: PDQN for smart conveyor
                      control; Section 3.1 DRL agents trained in DT
                      environments for robotic grasping [91].

3. HeuristicAgent   — Dispatching-rule baselines (SPT / LPT / FIFO / EDD).
                      Paper ref: Table 3 [75]: bagging/boosting for
                      dispatching rule selection; used as comparison
                      baseline throughout the paper.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Literal

import numpy as np

# ---------------------------------------------------------------------------
# Optional PyTorch import — DQN only
# ---------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ===========================================================================
# 1. Tabular Q-Learning Agent
# ===========================================================================

class QLearningAgent:
    """
    Tabular Q-Learning with observation discretisation.

    State space is compressed into integer bins so a dictionary Q-table
    stays tractable.  Epsilon-greedy exploration with linear decay.

    Rahman et al. (2025) Table 3 [72][74]:
      - Q-learning for independent decision-making under partial
        observability in manufacturing processes.
      - Multi-agent RL for dynamic planning in robotic assembly lines.
    """

    def __init__(
        self,
        n_actions: int,
        obs_dim: int,
        n_bins: int = 5,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
    ):
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.n_bins = n_bins
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Q-table: state_key → array[n_actions]
        self.q_table: dict[tuple, np.ndarray] = {}

    # ------------------------------------------------------------------

    def _discretise(self, obs: np.ndarray) -> tuple:
        bins = np.linspace(0.0, 1.0, self.n_bins + 1)
        return tuple(int(np.digitize(v, bins) - 1) for v in obs)

    def _get_q(self, state_key: tuple) -> np.ndarray:
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.n_actions)
        return self.q_table[state_key]

    # ------------------------------------------------------------------

    def select_action(
        self, obs: np.ndarray, mask: np.ndarray | None = None
    ) -> int:
        if random.random() < self.epsilon:
            valid = np.where(mask)[0] if mask is not None else np.arange(self.n_actions)
            return int(random.choice(valid))

        key = self._discretise(obs)
        q = self._get_q(key).copy()
        if mask is not None:
            q[~mask] = -np.inf
        return int(np.argmax(q))

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ):
        key = self._discretise(obs)
        next_key = self._discretise(next_obs)
        q = self._get_q(key)
        q_next = self._get_q(next_key)

        target = reward + (0.0 if done else self.gamma * np.max(q_next))
        q[action] += self.alpha * (target - q[action])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    @property
    def name(self) -> str:
        return "Q-Learning"


# ===========================================================================
# 2. DQN Agent
# ===========================================================================

if _TORCH_AVAILABLE:

    class _QNetwork(nn.Module):
        def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, n_actions),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


class DQNAgent:
    """
    Deep Q-Network with experience replay and target network.

    Rahman et al. (2025) Table 3 [117]: PDQN (Profit-sharing DQN)
    for smart conveyor control — faster convergence, better robustness.
    Section 3.1 [91]: DRL agents trained in DT environments.
    """

    def __init__(
        self,
        n_actions: int,
        obs_dim: int,
        hidden: int = 128,
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10_000,
        batch_size: int = 64,
        target_update_freq: int = 50,
    ):
        if not _TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for DQNAgent. pip install torch")

        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self._step = 0

        self.online = _QNetwork(obs_dim, n_actions, hidden)
        self.target = _QNetwork(obs_dim, n_actions, hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimiser = optim.Adam(self.online.parameters(), lr=lr)
        self.buffer: deque = deque(maxlen=buffer_size)

    # ------------------------------------------------------------------

    def select_action(
        self, obs: np.ndarray, mask: np.ndarray | None = None
    ) -> int:
        if random.random() < self.epsilon:
            valid = np.where(mask)[0] if mask is not None else np.arange(self.n_actions)
            return int(random.choice(valid))

        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0)
            q = self.online(t).squeeze(0).numpy()
        if mask is not None:
            q[~mask] = -np.inf
        return int(np.argmax(q))

    def store(self, obs, action, reward, next_obs, done):
        self.buffer.append((obs, action, reward, next_obs, done))

    def update(self, obs, action, reward, next_obs, done):
        self.store(obs, action, reward, next_obs, done)
        if len(self.buffer) < self.batch_size:
            return

        batch = random.sample(self.buffer, self.batch_size)
        s, a, r, ns, d = zip(*batch)

        s  = torch.FloatTensor(np.array(s))
        a  = torch.LongTensor(a).unsqueeze(1)
        r  = torch.FloatTensor(r).unsqueeze(1)
        ns = torch.FloatTensor(np.array(ns))
        d  = torch.FloatTensor(d).unsqueeze(1)

        q_val = self.online(s).gather(1, a)
        with torch.no_grad():
            q_next = self.target(ns).max(1, keepdim=True)[0]
        target = r + self.gamma * q_next * (1 - d)

        loss = nn.MSELoss()(q_val, target)
        self.optimiser.zero_grad()
        loss.backward()
        self.optimiser.step()

        self._step += 1
        if self._step % self.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    @property
    def name(self) -> str:
        return "DQN"


# ===========================================================================
# 3. Heuristic Baseline Agents
# ===========================================================================

class HeuristicAgent:
    """
    Classic dispatching rules used as baselines.

    Dispatching rules:
      SPT  — Shortest Processing Time first
      LPT  — Longest Processing Time first
      FIFO — First-In First-Out (job index order)
      EDD  — Earliest Due Date first

    Rahman et al. (2025) Table 3 [75]: ensemble methods for dispatching
    rule selection in flexible job shops; these rules serve as the
    comparison baseline that RL agents aim to outperform.
    """

    def __init__(
        self,
        rule: Literal["SPT", "LPT", "FIFO", "EDD"] = "SPT",
        n_jobs: int = 6,
    ):
        self.rule = rule
        self.n_jobs = n_jobs
        # set by the training loop to give heuristics access to env state
        self._env = None

    def attach_env(self, env):
        self._env = env

    def select_action(
        self, obs: np.ndarray, mask: np.ndarray | None = None
    ) -> int:
        valid = np.where(mask)[0] if mask is not None else np.arange(self.n_jobs)
        if len(valid) == 0:
            return 0

        env = self._env
        if env is None or self.rule == "FIFO":
            return int(valid[0])

        scores = []
        for j in valid:
            ops = env._ops_done[j]
            if ops < env.n_machines:
                proc = env._job_proc_times[j, ops]
            else:
                proc = 0.0
            due  = env._due_dates[j]
            scores.append((j, proc, due))

        if self.rule == "SPT":
            return int(min(scores, key=lambda x: x[1])[0])
        elif self.rule == "LPT":
            return int(max(scores, key=lambda x: x[1])[0])
        elif self.rule == "EDD":
            return int(min(scores, key=lambda x: x[2])[0])
        return int(valid[0])

    def update(self, *args, **kwargs):
        pass  # no learning

    def decay_epsilon(self):
        pass  # no exploration

    @property
    def name(self) -> str:
        return f"Heuristic-{self.rule}"
