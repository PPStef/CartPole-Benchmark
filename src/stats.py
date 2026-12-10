"""
Across-seed summary statistics, shared by eval_all.py and runnable on its own.

Dispersion across seeds is the SAMPLE standard deviation (ddof=1), the usual
choice when five training seeds are treated as a sample of possible runs.

Run on its own to recompute every summary in results/multiseed.json from the
per-seed values already stored there (no simulation, no torch/gymnasium):

    python -m src.stats
"""

import os
import json
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
DDOF = 1
SWEEPS = ("mass_pole", "mass_cart", "length", "noise", "impulse")
STRESS = {"length3": ("length", 3.0), "length4": ("length", 4.0),
          "noise02": ("noise", 0.2), "noise03": ("noise", 0.3),
          "impulse10": ("impulse", 1.0), "impulse15": ("impulse", 1.5)}


def sd(v):
    v = np.asarray(v, dtype=float)
    return float(v.std(ddof=DDOF)) if v.size > 1 else 0.0


def agg(values):
    v = np.asarray(values, dtype=float)
    return {"per_seed": v.round(3).tolist(), "mean": float(v.mean()), "std": sd(v),
            "min": float(v.min()), "max": float(v.max())}


def agg_sweep(arr):
    """arr: seeds x grid points."""
    arr = np.asarray(arr, dtype=float)
    std = arr.std(0, ddof=DDOF) if arr.shape[0] > 1 else np.zeros(arr.shape[1])
    return {"mean": arr.mean(0).round(2).tolist(), "std": std.round(2).tolist(),
            "min": arr.min(0).round(2).tolist(), "max": arr.max(0).round(2).tolist(),
            "per_seed": arr.round(1).tolist()}


def rl_stress(summary):
    g = summary["grid"]
    out = {}
    for algo in ("DQN", "PPO", "PPO_DR", "PPO_240k", "PPO_DR_240k"):
        if algo not in summary["controllers"]:
            continue
        c = summary["controllers"][algo]
        out[algo] = {}
        for k, (kind, v) in STRESS.items():
            i = g[kind].index(v)
            per = [row[i] for row in c[kind]["per_seed"]]
            out[algo][k] = {"mean": float(np.mean(per)), "std": sd(per)}
    return out


def restat(summary):
    """Recompute every across-seed summary from the stored per-seed values."""
    for name, c in summary["controllers"].items():
        for k in c["nominal"]:
            c["nominal"][k] = agg(c["nominal"][k]["per_seed"])
        for p in SWEEPS:
            c[p] = agg_sweep(c[p]["per_seed"])
    for algo, t in summary["training"].items():
        solved = [x for x in t["time_to_solve"] if x is not None]
        t["solve_mean"] = float(np.mean(solved)) if solved else None
        t["solve_std"] = sd(solved) if solved else None
    summary["rl_stress"] = rl_stress(summary)
    summary["dispersion"] = "sample standard deviation across seeds (ddof=1)"
    return summary


def main():
    path = os.path.join(ROOT, "multiseed.json")
    summary = restat(json.load(open(path)))
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print("Recomputed across-seed summaries (sample SD) in results/multiseed.json")


if __name__ == "__main__":
    main()
