"""
visualize.py
------------
Generate training curves and comparison charts from results/training_results.json.

Produces four figures saved to results/:
  1. reward_curves.png      — smoothed episode rewards for all agents
  2. makespan_comparison.png — final-quarter makespan distribution (box plot)
  3. tardiness_comparison.png — tardiness box plot
  4. learning_progress.png  — side-by-side reward + epsilon decay

Usage
-----
    python src/visualize.py                        # reads results/training_results.json
    python src/visualize.py --input path/to/x.json

Paper grounding (Rahman et al. 2025)
-------------------------------------
Section 1.2, Figure 1: bibliographic trend analysis shows sharp rise in
QC and PO studies from 2021 onward — visualisation is key to communicating
experimental results.
Table 3 [75]: reduced mean tardiness and flow time are the primary KPIs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

COLORS = {
    "Q-Learning":      "#2196F3",
    "DQN":             "#FF5722",
    "Heuristic-SPT":   "#4CAF50",
    "Heuristic-EDD":   "#FF9800",
    "Heuristic-FIFO":  "#9C27B0",
}

def _color(name: str) -> str:
    return COLORS.get(name, "#607D8B")

def _smooth(values: list[float], window: int = 30) -> np.ndarray:
    arr = np.array(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")

def _extract(history: dict, key: str) -> dict[str, list[float]]:
    return {name: [e[key] for e in eps] for name, eps in history.items() if eps}


# ---------------------------------------------------------------------------
# Plot 1: Reward learning curves
# ---------------------------------------------------------------------------

def plot_reward_curves(history: dict, out_path: Path):
    fig, ax = plt.subplots(figsize=(10, 5))

    for name, episodes in history.items():
        if not episodes:
            continue
        rewards = [e["reward"] for e in episodes]
        x = np.arange(len(rewards))
        ax.plot(x, rewards, alpha=0.15, color=_color(name), linewidth=0.8)
        sm = _smooth(rewards, window=30)
        x_sm = np.arange(len(sm))
        ax.plot(x_sm, sm, label=name, color=_color(name), linewidth=2.2)

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Episode Reward", fontsize=12)
    ax.set_title(
        "RL vs Heuristic Scheduling — Reward Learning Curves\n"
        "(Rahman et al. 2025, Table 3 refs [74][75])",
        fontsize=12,
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path / "reward_curves.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path / 'reward_curves.png'}")


# ---------------------------------------------------------------------------
# Plot 2: Makespan comparison (box plot, last 25 % of episodes)
# ---------------------------------------------------------------------------

def plot_makespan(history: dict, out_path: Path):
    makespans = _extract(history, "makespan")
    names, data = [], []
    for name, vals in makespans.items():
        if vals:
            q = max(1, len(vals) // 4)
            names.append(name)
            data.append(vals[-q:])

    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, patch_artist=True, notch=False)
    for patch, name in zip(bp["boxes"], names):
        patch.set_facecolor(_color(name))
        patch.set_alpha(0.75)

    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Makespan (time units)", fontsize=12)
    ax.set_title(
        "Makespan Distribution — Last 25 % of Episodes\n"
        "(Lower = better scheduling efficiency)",
        fontsize=12,
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path / "makespan_comparison.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path / 'makespan_comparison.png'}")


# ---------------------------------------------------------------------------
# Plot 3: Tardiness comparison
# ---------------------------------------------------------------------------

def plot_tardiness(history: dict, out_path: Path):
    tard = _extract(history, "tardiness")
    names, data = [], []
    for name, vals in tard.items():
        if vals:
            q = max(1, len(vals) // 4)
            names.append(name)
            data.append(vals[-q:])

    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, patch_artist=True, notch=False)
    for patch, name in zip(bp["boxes"], names):
        patch.set_facecolor(_color(name))
        patch.set_alpha(0.75)

    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Total Tardiness (time units)", fontsize=12)
    ax.set_title(
        "Tardiness Distribution — Last 25 % of Episodes\n"
        "(Lower = fewer deadline violations)",
        fontsize=12,
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path / "tardiness_comparison.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path / 'tardiness_comparison.png'}")


# ---------------------------------------------------------------------------
# Plot 4: Learning progress (reward + agent comparison bar)
# ---------------------------------------------------------------------------

def plot_learning_progress(history: dict, summary: dict, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: smoothed reward for RL agents only
    ax = axes[0]
    for name, episodes in history.items():
        if "Heuristic" in name or not episodes:
            continue
        rewards = [e["reward"] for e in episodes]
        sm = _smooth(rewards, 40)
        ax.plot(np.arange(len(sm)), sm, label=name, color=_color(name), lw=2.2)
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel("Smoothed Reward", fontsize=11)
    ax.set_title("RL Agent Learning Progress", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Right: final-20-episode mean reward for all agents
    ax = axes[1]
    names = list(summary.keys())
    final_r = [summary[n]["final_20_reward"] for n in names]
    colors  = [_color(n) for n in names]
    bars = ax.bar(names, final_r, color=colors, alpha=0.82, edgecolor="white")
    for bar, val in zip(bars, final_r):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01 * abs(bar.get_height()),
            f"{val:.2f}", ha="center", va="bottom", fontsize=9,
        )
    ax.set_ylabel("Mean Reward (last 20 eps)", fontsize=11)
    ax.set_title("Final Performance Comparison", fontsize=11)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "RL-Based Scheduling — Rahman et al. (2025) MDPI Automation",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path / "learning_progress.png", dpi=150)
    plt.close(fig)
    print(f"  Saved → {out_path / 'learning_progress.png'}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(Path(__file__).parent.parent / "results" / "training_results.json"),
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        print(f"[ERROR] Results file not found: {in_path}")
        print("  Run `python src/train.py` first.")
        return

    with open(in_path) as f:
        data = json.load(f)

    out_path = in_path.parent
    print(f"\nGenerating plots from {in_path} → {out_path}/\n")

    plot_reward_curves(data["history"], out_path)
    plot_makespan(data["history"], out_path)
    plot_tardiness(data["history"], out_path)
    plot_learning_progress(data["history"], data["summary"], out_path)

    print("\nDone. Open results/*.png to view charts.")


if __name__ == "__main__":
    main()
