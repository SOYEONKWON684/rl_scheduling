"""
environment.py
--------------
Job-Shop Scheduling Environment for RL-based Industrial Automation.

Grounded in:
  Rahman et al. (2025), "Enabling Intelligent Industrial Automation:
  A Review of Machine Learning Applications with Digital Twin and
  Edge AI Integration", MDPI Automation 2025, 6, 37.

Paper references implemented here:
  - Table 3, [74]: Multi-agent Q-Learning for robotic assembly scheduling
    → minimize makespan in multi-machine job shops
  - Table 3, [75]: Bagging/Boosting for dispatching rule selection
    → dispatching rules (SPT, LPT, FIFO) as discrete actions
  - Section 5.3: self-adaptive, learning-based systems that evolve
    with the production environment
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional


class JobShopEnv(gym.Env):
    """
    Discrete Job-Shop Scheduling environment.

    The agent controls a single bottleneck machine that must decide
    which waiting job to process next (dispatching rule selection).

    State  : [n_jobs features] — remaining processing time, due-date
             slack, queue position, machine utilisation ratio
    Action : discrete — select job index 0..n_jobs-1
             (invalid = already completed jobs are masked)
    Reward : shaped reward balancing makespan, tardiness, and
             machine utilisation (see _compute_reward)

    Grounded in Rahman et al. (2025) Table 3 refs [74][75]:
      - Minimise makespan in robotic assembly lines (Q-Learning)
      - Reduce mean tardiness via dispatching rule learning
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(
        self,
        n_jobs: int = 6,
        n_machines: int = 3,
        max_proc_time: int = 20,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.n_jobs = n_jobs
        self.n_machines = n_machines
        self.max_proc_time = max_proc_time
        self.render_mode = render_mode
        self._rng = np.random.default_rng(seed)

        # Each job has (remaining_time, due_slack, is_done) per machine
        # Observation: flat vector of per-job features
        obs_dim = n_jobs * 4  # rem_time, slack, in_queue, urgency
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(n_jobs)

        self._job_proc_times: np.ndarray = np.array([])
        self._due_dates: np.ndarray = np.array([])
        self._job_status: np.ndarray = np.array([])   # 0=waiting,1=busy,2=done
        self._current_time: int = 0
        self._machine_free_at: np.ndarray = np.array([])
        self._job_completion: np.ndarray = np.array([])
        self._current_machine: int = 0

    # ------------------------------------------------------------------
    # Core Gym API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Processing times: each job has one operation per machine
        self._job_proc_times = self._rng.integers(
            1, self.max_proc_time + 1,
            size=(self.n_jobs, self.n_machines)
        ).astype(np.float32)

        total_work = self._job_proc_times.sum(axis=1)
        slack = self._rng.integers(2, 8, size=self.n_jobs).astype(np.float32)
        self._due_dates = total_work + slack * self.max_proc_time / 4

        self._job_status = np.zeros(self.n_jobs, dtype=np.int32)   # all waiting
        self._machine_free_at = np.zeros(self.n_machines, dtype=np.float32)
        self._job_completion = np.zeros(self.n_jobs, dtype=np.float32)
        self._current_time = 0.0
        self._current_machine = 0
        self._ops_done = np.zeros(self.n_jobs, dtype=np.int32)  # ops completed

        return self._get_obs(), {}

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action {action}"

        # Mask: ignore if job already finished all ops
        if self._ops_done[action] >= self.n_machines:
            # penalise invalid selection
            return self._get_obs(), -1.0, False, False, {"invalid": True}

        machine = self._ops_done[action]          # next machine for this job
        proc = self._job_proc_times[action, machine]

        start = max(self._machine_free_at[machine], self._current_time)
        finish = start + proc

        self._machine_free_at[machine] = finish
        self._ops_done[action] += 1

        if self._ops_done[action] == self.n_machines:
            self._job_completion[action] = finish
            self._job_status[action] = 2  # done

        self._current_time = float(np.min(self._machine_free_at))

        terminated = bool(np.all(self._job_status == 2))
        reward = self._compute_reward(action, finish, terminated)

        if self.render_mode == "human":
            self._render_human(action, machine, start, finish)

        return self._get_obs(), reward, terminated, False, {
            "makespan": float(np.max(self._machine_free_at)),
            "tardiness": float(self._compute_tardiness()),
        }

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        max_time = float(self.n_machines * self.max_proc_time * self.n_jobs + 1)
        obs = np.zeros(self.n_jobs * 4, dtype=np.float32)
        for j in range(self.n_jobs):
            base = j * 4
            ops_left = self.n_machines - self._ops_done[j]
            if ops_left > 0:
                machine = self._ops_done[j]
                rem = self._job_proc_times[j, machine]
            else:
                rem = 0.0
                ops_left = 0

            slack = max(0.0, self._due_dates[j] - self._current_time)
            in_queue = 1.0 if self._job_status[j] == 0 else 0.0
            urgency = 1.0 - min(slack / (self._due_dates[j] + 1e-6), 1.0)

            obs[base + 0] = rem / self.max_proc_time
            obs[base + 1] = min(slack / max_time, 1.0)
            obs[base + 2] = in_queue
            obs[base + 3] = urgency
        return obs

    # ------------------------------------------------------------------
    # Reward (Rahman et al. 2025: minimise makespan + tardiness)
    # ------------------------------------------------------------------

    def _compute_reward(self, action: int, finish: float, done: bool) -> float:
        tardiness = max(0.0, finish - self._due_dates[action])
        tard_penalty = -tardiness / (self.max_proc_time * self.n_machines)

        # Utilisation bonus: reward keeping machines busy
        busy = np.sum(self._machine_free_at > self._current_time)
        util_bonus = 0.05 * busy / self.n_machines

        if done:
            makespan = float(np.max(self._machine_free_at))
            lower_bound = (
                self._job_proc_times.sum() / self.n_machines
            )
            efficiency = lower_bound / (makespan + 1e-6)
            return float(tard_penalty + util_bonus + efficiency)

        return float(tard_penalty + util_bonus)

    def _compute_tardiness(self) -> float:
        done_mask = self._job_status == 2
        if not np.any(done_mask):
            return 0.0
        tard = np.maximum(
            0.0,
            self._job_completion[done_mask] - self._due_dates[done_mask]
        )
        return float(tard.sum())

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _render_human(self, action, machine, start, finish):
        print(
            f"  t={self._current_time:6.1f} | Job {action:2d} → "
            f"Machine {machine} | [{start:.1f} → {finish:.1f}]"
        )

    def render(self):
        if self.render_mode == "ansi":
            lines = [f"Time={self._current_time:.1f}"]
            for j in range(self.n_jobs):
                status = ["WAIT", "BUSY", "DONE"][self._job_status[j]]
                lines.append(
                    f"  Job {j:2d}: ops={self._ops_done[j]}/{self.n_machines} "
                    f"due={self._due_dates[j]:.1f} [{status}]"
                )
            return "\n".join(lines)

    def action_masks(self) -> np.ndarray:
        """Boolean mask: True = action is valid (job not yet complete)."""
        return self._ops_done < self.n_machines
