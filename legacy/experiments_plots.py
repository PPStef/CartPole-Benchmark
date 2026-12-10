"""Generate figures for experiments E4-E7. Run after src.experiments."""

import os
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
COLORS = {"LQR": "#2c3e50", "DQN": "#e67e22", "PPO": "#2980b9"}
plt.rcParams.update({"font.size": 11, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 130})
import csv


def plot_e4():
    rows = {}
    with open(os.path.join(RESULTS_DIR, "e4_control_quality.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["controller"]] = r
    names = ["LQR", "DQN", "PPO"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, key, ylabel, title in [
        (axes[0], "rms_angle_deg", "RMS pole angle (deg)", "Regulation of pole angle"),
        (axes[1], "rms_cart_pos_m", "RMS cart position (m)", "Regulation of cart position"),
    ]:
        vals = [float(rows[n][key]) for n in names]
        bars = ax.bar(names, vals, color=[COLORS[n] for n in names], alpha=0.9)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{v:.2f}", ha="center", va="bottom", fontsize=10)
    fig.suptitle("E4 - Control quality (lower = tighter regulation)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "e4_control_quality.png"))
    plt.close(fig)


def plot_e5():
    res = np.load(os.path.join(RESULTS_DIR, "e5_model_mismatch.npy"),
                  allow_pickle=True).item()
    scales = res["scales"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, kind, title in [(axes[0], "mass", "Pole mass scaling"),
                            (axes[1], "length", "Pole length scaling")]:
        for name in ("LQR", "DQN", "PPO"):
            ax.plot(scales, res[kind][name], marker="o", label=name,
                    color=COLORS[name], lw=1.8)
        ax.axvline(1.0, ls=":", color="gray", lw=1)
        ax.set_xlabel("Scale factor (1.0 = nominal)")
        ax.set_ylabel("Mean reward")
        ax.set_title(title)
        ax.set_ylim(0, 540)
        ax.legend()
    fig.suptitle("E5 - Robustness to model mismatch")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "e5_model_mismatch.png"))
    plt.close(fig)


def plot_e6():
    res = np.load(os.path.join(RESULTS_DIR, "e6_obs_noise.npy"),
                  allow_pickle=True).item()
    levels = res["levels"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in ("LQR", "DQN", "PPO"):
        ax.plot(levels, res["reward"][name], marker="o", label=name,
                color=COLORS[name], lw=1.8)
    ax.set_xlabel("Observation noise std")
    ax.set_ylabel("Mean reward")
    ax.set_title("E6 - Robustness to sensor noise")
    ax.set_ylim(0, 540)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "e6_obs_noise.png"))
    plt.close(fig)


def plot_e7():
    res = np.load(os.path.join(RESULTS_DIR, "e7_disturbance.npy"),
                  allow_pickle=True).item()
    imp = res["impulses"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in ("LQR", "DQN", "PPO"):
        ax.plot(imp, res["reward"][name], marker="o", label=name,
                color=COLORS[name], lw=1.8)
    ax.set_xlabel("Impulse magnitude (kick to pole angular velocity)")
    ax.set_ylabel("Mean reward")
    ax.set_title("E7 - Robustness to external disturbances")
    ax.set_ylim(0, 540)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "e7_disturbance.png"))
    plt.close(fig)


def main():
    plot_e4(); plot_e5(); plot_e6(); plot_e7()
    print("Saved E4-E7 figures.")


if __name__ == "__main__":
    main()
