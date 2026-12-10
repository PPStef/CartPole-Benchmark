"""
Publication figures for the paper, built from results/multiseed.json.

Conventions: no plot titles (captions carry the message), one fixed colour per
controller (colour-blind-safe, validated), plus a distinct marker and line
style per controller so the figures stay readable in grayscale print. Learned
agents are drawn as the mean over 5 seeds with a +/-1 std band; the LQR is
deterministic and drawn as a single line.

Run:  python -m src.figures
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(ROOT, "figures")
ORDER = ["LQR", "LQR_R1", "DQN", "PPO"]
LABEL = {"LQR": "LQR (R=0.1)", "LQR_R1": "LQR (R=1)", "DQN": "DQN", "PPO": "PPO"}
# both LQR designs share the LQR hue; they differ by line style, marker and hatch
COLOR = {"LQR": "#2a78d6", "LQR_R1": "#2a78d6", "DQN": "#eb6834", "PPO": "#1baf7a"}
MARK = {"LQR": "s", "LQR_R1": "D", "DQN": "^", "PPO": "o"}
LINE = {"LQR": "-", "LQR_R1": ":", "DQN": "--", "PPO": "-."}
HATCH = {"LQR": None, "LQR_R1": "////", "DQN": None, "PPO": None}
HOLLOW = {"LQR_R1"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "figure.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.4,
    "legend.frameon": False,
})
COL_W, FULL_W = 3.4, 7.0


def load():
    return json.load(open(os.path.join(ROOT, "multiseed.json")))


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def seed_bars(ax, d, key, ylabel, fmt="{:.2f}"):
    """Bar = mean across seeds; dots = individual seeds (LQR: single value)."""
    rng = np.random.default_rng(0)
    for i, c in enumerate(ORDER):
        s = d["controllers"][c]["nominal"][key]
        ax.bar(i, s["mean"], width=0.62, color=COLOR[c], alpha=0.35,
               edgecolor=COLOR[c], linewidth=1.0, hatch=HATCH[c])
        vals = np.asarray(s["per_seed"])
        if len(vals) > 1:
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=14,
                       marker=MARK[c], color=COLOR[c], edgecolor="white",
                       linewidth=0.5, zorder=3)
        ax.annotate(fmt.format(s["mean"]), (i, s["max"]), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=7, color=INK)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LABEL[c].replace(" (", "\n(") for c in ORDER])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def fig_learning(d):
    t = np.asarray(d["training"]["PPO"]["timesteps"]) / 1e3
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for c in ("DQN", "PPO"):
        cur = np.asarray(d["training"][c]["curves"])
        m, s = cur.mean(0), cur.std(0, ddof=1)   # sample SD across seeds
        ax.plot(t, m, LINE[c], color=COLOR[c], label=f"{c} (mean of 5 seeds)")
        ax.fill_between(t, np.clip(m - s, 0, 500), np.clip(m + s, 0, 500),
                        color=COLOR[c], alpha=0.15, linewidth=0)
    ax.axhline(475, color=MUTED, lw=0.8, ls=":")
    ax.text(t[0], 480, "solve threshold (475)", fontsize=7, color=MUTED, va="bottom")
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Evaluation return")
    ax.set_ylim(0, 520)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    save(fig, "fig_learning.png")


def fig_nominal(d):
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    seed_bars(ax, d, "return", "Mean return (50 episodes)", fmt="{:.0f}")
    ax.set_ylim(0, 570)
    save(fig, "fig_nominal.png")


def fig_quality(d):
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.0))
    seed_bars(axes[0], d, "rms_theta_deg", "RMS pole angle (deg)")
    seed_bars(axes[1], d, "rms_x_m", "RMS cart position (m)")
    seed_bars(axes[2], d, "chattering", "Chattering index")
    for ax, lab in zip(axes, "abc"):
        ax.set_title(f"({lab})", fontsize=8, loc="left", color=INK)
    axes[2].set_ylim(0, 1.15)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_quality.png")


def sweep(ax, d, key, xlabel):
    x = d["grid"][key]
    for c in ORDER:
        s = d["controllers"][c][key]
        m = np.asarray(s["mean"])
        ax.plot(x, m, LINE[c], marker=MARK[c], markersize=3.5, color=COLOR[c],
                markerfacecolor="white" if c in HOLLOW else COLOR[c], label=LABEL[c])
        if c in ("DQN", "PPO"):
            ax.fill_between(x, np.asarray(s["min"]), np.asarray(s["max"]),
                            color=COLOR[c], alpha=0.10, linewidth=0)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, 520)


def fig_mismatch(d):
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.1), sharey=True)
    for ax, key, lab, letter in zip(axes, ("mass_pole", "mass_cart", "length"),
                                    ("Pole-mass scale", "Cart-mass scale", "Pole-length scale"),
                                    "abc"):
        sweep(ax, d, key, lab)
        ax.axvline(1.0, color=MUTED, lw=0.7, ls=":")
        ax.set_title(f"({letter})", fontsize=8, loc="left", color=INK)
    axes[0].set_ylabel("Mean return")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.0)
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig_mismatch.png")


def fig_noise(d):
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    sweep(ax, d, "noise", "Observation-noise standard deviation")
    ax.set_ylabel("Mean return")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    save(fig, "fig_noise.png")


def fig_disturbance(d):
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    sweep(ax, d, "impulse", r"Impulse magnitude on $\dot{\theta}$ (rad/s)")
    ax.set_ylabel("Mean return")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    save(fig, "fig_disturbance.png")


def median_seed(d, algo):
    vals = d["controllers"][algo]["nominal"]["return"]["per_seed"]
    order = np.argsort(vals)
    return int(d["seeds"][order[len(order) // 2]])


def fig_trajectory(d, seed=20_000, steps=500):
    import gymnasium as gym                      # needed only for this figure
    from stable_baselines3 import DQN, PPO
    from src.lqr_baseline import LQRController
    pols = {"LQR": LQRController()}
    for algo, cls in (("DQN", DQN), ("PPO", PPO)):
        s = median_seed(d, algo)
        pols[algo] = cls.load(os.path.join(ROOT, "seeds", f"{algo.lower()}_s{s}"), device="cpu")
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    for c in ("LQR", "DQN", "PPO"):
        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=seed)
        th = [obs[2]]
        for _ in range(steps):
            a, _ = pols[c].predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(int(a))
            th.append(obs[2])
            if term or trunc:
                break
        t = np.arange(len(th)) * 0.02
        ax.plot(t, np.degrees(th), LINE[c], color=COLOR[c], lw=1.0, label=LABEL[c])
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pole angle (deg)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3)
    save(fig, "fig_trajectory.png")


# --- extensions: each paradigm with its own robustness tool -------------------
EXT = ["LQR_R1", "LQG_fixed", "PPO", "PPO_240k", "PPO_DR", "PPO_DR_240k"]
EXT_LABEL = {"LQR_R1": "LQR (R=1)", "LQG_fixed": "LQG (R=1 + Kalman filter)",
             "PPO": "PPO", "PPO_240k": "PPO, 4x budget",
             "PPO_DR": "PPO-DR (randomized)", "PPO_DR_240k": "PPO-DR, 4x budget"}
# classical designs in blue/violet; PPO in greens and PPO-DR in magentas, each
# light and broken for the common budget, dark and solid for the 4x budget
EXT_COLOR = {"LQR_R1": "#2a78d6", "LQG_fixed": "#6250d6", "PPO": "#1baf7a",
             "PPO_240k": "#0b6b4a", "PPO_DR": "#d45fa6", "PPO_DR_240k": "#8c1f63"}
EXT_MARK = {"LQR_R1": "D", "LQG_fixed": "s", "PPO": "o", "PPO_240k": "o",
            "PPO_DR": "v", "PPO_DR_240k": "v"}
EXT_LINE = {"LQR_R1": ":", "LQG_fixed": "-", "PPO": "-.", "PPO_240k": "-",
            "PPO_DR": "--", "PPO_DR_240k": "-"}
EXT_HOLLOW = {"LQR_R1", "PPO", "PPO_DR"}


def fig_extensions(d, keep=False):
    """Each paradigm with and without its robustness tool, at two budgets."""
    panels = (("noise", "Observation-noise SD"), ("length", "Pole-length scale"),
              ("impulse", r"Impulse on $\dot{\theta}$ (rad/s)"))
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.2), sharey=True)
    for ax, (key, xlabel), letter in zip(axes, panels, "abc"):
        x = d["grid"][key]
        for c in EXT:
            if c not in d["controllers"]:
                continue
            s = d["controllers"][c][key]
            ax.plot(x, s["mean"], EXT_LINE[c], marker=EXT_MARK[c], markersize=3.5,
                    color=EXT_COLOR[c], lw=1.2,
                    markerfacecolor="white" if c in EXT_HOLLOW else EXT_COLOR[c],
                    label=EXT_LABEL[c])
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 525)
        ax.set_title(f"({letter})", fontsize=8, loc="left", color=INK)
    axes[1].axvline(1.0, color=MUTED, lw=0.7, ls=":", zorder=0)
    axes[0].set_ylabel("Mean return")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6)
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.6, handlelength=2.6)
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig_extensions.png"))
    if keep:
        return fig
    plt.close(fig)


FIGS = {"learning": fig_learning, "nominal": fig_nominal, "quality": fig_quality,
        "mismatch": fig_mismatch, "noise": fig_noise, "disturbance": fig_disturbance,
        "trajectory": fig_trajectory, "extensions": fig_extensions}


def main():
    """python -m src.figures [name ...]   (no names: draw all seven figures)"""
    import sys
    d = load()
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n](d)
    print("Saved to results/figures/:", ", ".join(names))


if __name__ == "__main__":
    main()
