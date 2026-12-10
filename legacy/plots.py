"""
Generate the figures for the paper / course slides.

Produces three PNGs in results/:
  1. learning_curves.png -- eval reward vs training timesteps (DQN vs PPO)
  2. comparison_bar.png  -- mean +/- std reward for LQR, DQN, PPO
  3. trajectories.png    -- pole angle over time for each controller

Run:  python -m legacy.plots  (after train.py and evaluate.py)
"""

import os
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

# Consistent colors across all figures
COLORS = {"LQR": "#2c3e50", "DQN": "#e67e22", "PPO": "#2980b9"}

plt.rcParams.update({
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 130,
})


def plot_learning_curves():
    curves = np.load(os.path.join(RESULTS_DIR, "learning_curves.npy"),
                     allow_pickle=True).item()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo in ("DQN", "PPO"):
        c = curves[algo]
        ax.plot(c["timesteps"], c["mean_rewards"], marker="o", markersize=4,
                label=algo, color=COLORS[algo])
    ax.axhline(500, ls="--", color="gray", lw=1, label="max (500)")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Mean evaluation reward")
    ax.set_title("Sample efficiency: DQN vs PPO on CartPole-v1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "learning_curves.png"))
    plt.close(fig)


def plot_comparison_bar():
    metrics = np.load(os.path.join(RESULTS_DIR, "metrics.npy"),
                      allow_pickle=True).item()
    names = ["LQR", "DQN", "PPO"]
    means = [metrics[n]["mean"] for n in names]
    stds = [metrics[n]["std"] for n in names]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(names, means, yerr=stds, capsize=6,
                  color=[COLORS[n] for n in names], alpha=0.9)
    ax.axhline(500, ls="--", color="gray", lw=1)
    ax.set_ylabel("Mean episode reward (50 episodes)")
    ax.set_title("Controller comparison on CartPole-v1")
    ax.set_ylim(0, 540)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 8,
                f"{m:.0f}", ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "comparison_bar.png"))
    plt.close(fig)


def plot_trajectories():
    trajectories = np.load(os.path.join(RESULTS_DIR, "trajectories.npy"),
                           allow_pickle=True).item()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, traj in trajectories.items():
        theta_deg = np.degrees(traj[:, 2])          # pole angle in degrees
        t = np.arange(len(theta_deg)) * 0.02         # tau = 0.02 s per step
        ax.plot(t, theta_deg, label=name, color=COLORS[name], lw=1.6)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pole angle (degrees)")
    ax.set_title("Control quality: pole angle over time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "trajectories.png"))
    plt.close(fig)


def main():
    plot_learning_curves()
    plot_comparison_bar()
    plot_trajectories()
    print("Saved 3 figures to results/")


if __name__ == "__main__":
    main()
