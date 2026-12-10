"""Figure for E3: per-seed final reward spread (DQN vs PPO). Run after e3 seeds."""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
COLORS = {"DQN": "#e67e22", "PPO": "#2980b9"}
plt.rcParams.update({"font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 130})


def main():
    d = json.load(open(os.path.join(RESULTS_DIR, "e3_partial.json")))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for i, algo in enumerate(("DQN", "PPO")):
        finals = [v["final"] for v in d[algo].values()]
        x = np.full(len(finals), i) + np.random.uniform(-0.05, 0.05, len(finals))
        ax.scatter(x, finals, s=70, color=COLORS[algo], alpha=0.8, zorder=3,
                   edgecolor="white")
        ax.hlines(np.mean(finals), i - 0.2, i + 0.2, color=COLORS[algo], lw=2.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["DQN", "PPO"])
    ax.set_ylabel("Final evaluation reward")
    ax.set_ylim(0, 540)
    ax.set_title("E3 - Run-to-run variance across 5 seeds\n(dots = seeds, bar = mean)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "e3_seed_variance.png"))
    plt.close(fig)
    print("Saved e3_seed_variance.png")


if __name__ == "__main__":
    main()
