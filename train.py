"""
train.py
--------
Training loop for RL-based job-shop scheduling.

Trains QLearningAgent and DQNAgent (if PyTorch available) against
HeuristicAgent baselines (SPT, EDD, FIFO) and saves results to
results/training_results.json for visualisation.

Usage
-----
    python src/train.py                     # default 800 episodes
    python src/train.py --episodes 1500     # custom episode count
    python src/train.py --jobs 8 --machines 4
    python src/train.py --no-dqn            # skip DQN (no PyTorch needed)

Paper grounding (Rahman et al. 2025)
-------------------------------------
Table 3 [46]:  PPO-based RL reduced breakdowns 80 %, cut maintenance
               costs 19 % — demonstrates RL superiority over static rules.
Table 3 [74]:  Multi-agent Q-Learning for dynamic robotic assembly
               scheduling → improved makespan efficiency.
Section 5.3:   "Generalizable and Explainable ML Architectures" —
               models must transfer across tasks; baselines make this
               measurable.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from environment import JobShopEnv
from agents import QLearningAgent, HeuristicAgent

try:
    from agents import DQNAgent
    _DQN_OK = True
except ImportError:
    _DQN_OK = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _moving_average(data: list[float], window: int = 20) -> list[float]:
    arr = np.array(data, dtype=float)
    if len(arr) < window:
        return list(arr)
    return list(np.convolve(arr, np.ones(window) / window, mode="valid"))


def run_episode(env: JobShopEnv, agent, train: bool = True) -> dict:
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0

    # Give heuristics a reference to env state
    if hasattr(agent, "attach_env"):
        agent.attach_env(env)

    while True:
        mask = env.action_masks()
        action = agent.select_action(obs, mask)
        next_obs, reward, terminated, truncated, info = env.step(action)

        if train:
            agent.update(obs, action, reward, next_obs, terminated or truncated)

        total_reward += reward
        steps += 1
        obs = next_obs

        if terminated or truncated:
            break

    if train:
        agent.decay_epsilon()

    return {
        "reward": total_reward,
        "makespan": info.get("makespan", 0.0),
        "tardiness": info.get("tardiness", 0.0),
        "steps": steps,
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(
    n_episodes: int = 800,
    n_jobs: int = 6,
    n_machines: int = 3,
    seed: int = 42,
    use_dqn: bool = True,
    verbose: bool = True,
) -> dict:

    env = JobShopEnv(n_jobs=n_jobs, n_machines=n_machines, seed=seed)
    obs_dim = env.observation_space.shape[0]

    # RL agents
    qlearn = QLearningAgent(
        n_actions=n_jobs, obs_dim=obs_dim,
        n_bins=6, alpha=0.1, gamma=0.95,
        epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.997,
    )

    agents = [qlearn]

    if use_dqn and _DQN_OK:
        dqn = DQNAgent(
            n_actions=n_jobs, obs_dim=obs_dim,
            hidden=128, lr=1e-3, gamma=0.95,
            epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.997,
            buffer_size=10_000, batch_size=64, target_update_freq=50,
        )
        agents.append(dqn)

    # Heuristic baselines — evaluated every eval_freq episodes (no training)
    heuristics = [
        HeuristicAgent(rule="SPT",  n_jobs=n_jobs),
        HeuristicAgent(rule="EDD",  n_jobs=n_jobs),
        HeuristicAgent(rule="FIFO", n_jobs=n_jobs),
    ]

    eval_freq = 50
    history: dict[str, list] = {a.name: [] for a in agents + heuristics}

    t0 = time.time()

    for ep in range(1, n_episodes + 1):
        # Train RL agents
        for agent in agents:
            result = run_episode(env, agent, train=True)
            history[agent.name].append(result)

        # Evaluate baselines periodically (no training, same env seed)
        if ep % eval_freq == 0:
            for h in heuristics:
                result = run_episode(
                    JobShopEnv(n_jobs=n_jobs, n_machines=n_machines, seed=ep),
                    h, train=False
                )
                history[h.name].append(result)

            if verbose:
                elapsed = time.time() - t0
                eps_str = " | ".join(
                    f"{a.name} ε={getattr(a, 'epsilon', 0):.3f}"
                    for a in agents
                )
                rewards = " | ".join(
                    f"{a.name}: {history[a.name][-1]['reward']:+.2f}"
                    for a in agents
                )
                print(f"Ep {ep:4d}/{n_episodes} [{elapsed:5.1f}s]  {rewards}  [{eps_str}]")

    # Compute summary statistics
    summary = {}
    for name, episodes in history.items():
        if episodes:
            rewards   = [e["reward"]   for e in episodes]
            makespans = [e["makespan"] for e in episodes]
            tardiness = [e["tardiness"] for e in episodes]
            summary[name] = {
                "mean_reward":    float(np.mean(rewards)),
                "std_reward":     float(np.std(rewards)),
                "mean_makespan":  float(np.mean(makespans)),
                "mean_tardiness": float(np.mean(tardiness)),
                "final_20_reward": float(np.mean(rewards[-20:])) if len(rewards) >= 20 else float(np.mean(rewards)),
            }

    return {
        "history": history,
        "summary": summary,
        "config": {
            "n_episodes": n_episodes,
            "n_jobs": n_jobs,
            "n_machines": n_machines,
            "seed": seed,
        },
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="RL Job-Shop Scheduling — Rahman et al. (2025)")
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--jobs",     type=int, default=6)
    parser.add_argument("--machines", type=int, default=3)
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--no-dqn",  action="store_true")
    parser.add_argument("--quiet",   action="store_true")
    args = parser.parse_args()

    print("=" * 65)
    print("  RL-Based Job-Shop Scheduling Simulation")
    print("  Grounded in Rahman et al. (2025), MDPI Automation 6, 37")
    print("=" * 65)
    print(f"  Jobs={args.jobs}  Machines={args.machines}  "
          f"Episodes={args.episodes}  Seed={args.seed}")
    print()

    results = train(
        n_episodes=args.episodes,
        n_jobs=args.jobs,
        n_machines=args.machines,
        seed=args.seed,
        use_dqn=not args.no_dqn,
        verbose=not args.quiet,
    )

    # Save results
    out_dir = Path(__file__).parent.parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "training_results.json"

    # Convert numpy types for JSON serialisation
    def _jsonify(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=_jsonify)

    print()
    print("=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)
    for name, stats in results["summary"].items():
        print(f"  {name:<22s}  mean_reward={stats['mean_reward']:+7.3f}  "
              f"mean_makespan={stats['mean_makespan']:7.1f}  "
              f"final_20_reward={stats['final_20_reward']:+7.3f}")
    print()
    print(f"  Full results saved → {out_path}")


if __name__ == "__main__":
    main()
