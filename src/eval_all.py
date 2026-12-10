"""
Evaluate LQR and every trained DQN/PPO seed under one common protocol.

For each controller instance (the LQR, and each of the 5 seeds of DQN and PPO)
we run the same 50 evaluation episodes (fixed initial-state seeds) under:

  nominal          -> return + control-quality metrics
  model mismatch   -> pole mass, cart mass and pole length scaled at test time
  sensor noise     -> zero-mean Gaussian noise added to the observed state
  disturbances     -> periodic impulsive kicks to the pole angular velocity

Episodes are stepped in a batch (one policy call per time step for all live
episodes), which makes the full sweep cheap. Per-seed means are aggregated into
mean / std / min / max across seeds and written to results/multiseed.json.
An LQR weight-sensitivity study is included for fairness (is the LQR's failure
at large mismatch just a tuning artefact?).

Run:  python -m src.eval_all      (after src.train_seeds for both algorithms)
"""

import os
import json
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import DQN, PPO

from src.lqr_baseline import LQRController
from src.lqg import LQGPolicy
from src.stats import agg, restat, rl_stress  # sample SD (ddof=1) across seeds

torch.set_num_threads(2)

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
SEED_DIR = os.path.join(ROOT, "seeds")
SEEDS = [0, 1, 2, 3, 4]
N_EP = 50
EVAL_SEED0 = 20_000
TAU = 0.02

GRID = {
    "mass_pole": [0.5, 0.7, 1.0, 1.5, 2.0, 3.0],
    "mass_cart": [0.5, 0.7, 1.0, 1.5, 2.0, 3.0],
    "length": [0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
    "noise": [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3],
    "impulse": [0.0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
}
IMPULSE_PERIOD = 50  # one kick per second


# --- environments and policies ---------------------------------------------

def make_env(mass_pole=1.0, mass_cart=1.0, length=1.0):
    env = gym.make("CartPole-v1")
    u = env.unwrapped
    u.masspole = 0.1 * mass_pole
    u.masscart = 1.0 * mass_cart
    u.length = 0.5 * length
    u.total_mass = u.masspole + u.masscart
    u.polemass_length = u.masspole * u.length
    return env


def lqr_policy(ctrl):
    K = ctrl.K.ravel()
    return lambda obs: ((-(obs @ K)) >= 0).astype(int)


def sb3_policy(model):
    return lambda obs: np.asarray(model.predict(obs, deterministic=True)[0]).astype(int)


LQR_Q = np.diag([1.0, 1.0, 10.0, 1.0])
LQR_VARIANTS = {"LQR": 0.1, "LQR_R1": 1.0}      # nominal design; design with less weight on the cart states


def lqr_controllers():
    return {name: [(name, lqr_policy(LQRController(Q=LQR_Q, R=np.array([[r]]))))]
            for name, r in LQR_VARIANTS.items()}


LEARNERS = (("DQN", DQN), ("PPO", PPO), ("PPO_DR", PPO),
            ("PPO_240k", PPO), ("PPO_DR_240k", PPO))       # last two: budget study


def learner_controllers(names=("DQN", "PPO", "PPO_DR")):
    out = {}
    for algo, cls in LEARNERS:
        if algo not in names:
            continue
        paths = [os.path.join(SEED_DIR, f"{algo.lower()}_s{s}") for s in SEEDS]
        if not all(os.path.exists(p + ".zip") for p in paths):
            continue                       # e.g. PPO_DR not trained yet
        out[algo] = [(f"{algo}_s{s}", sb3_policy(cls.load(p, device="cpu")))
                     for s, p in zip(SEEDS, paths)]
    return out


def controllers():
    out = lqr_controllers()
    out.update(learner_controllers(("DQN", "PPO")))   # PPO_DR: see add_extensions
    return out


# --- batched rollout ---------------------------------------------------------

def rollout(policy, env_kw=None, noise=0.0, impulse=0.0, record=False):
    env_kw = env_kw or {}
    envs = [make_env(**env_kw) for _ in range(N_EP)]
    obs = np.stack([e.reset(seed=EVAL_SEED0 + i)[0] for i, e in enumerate(envs)]).astype(np.float64)
    noise_rng = [np.random.default_rng(EVAL_SEED0 + i) for i in range(N_EP)]
    kick_rng = [np.random.default_rng(50_000 + EVAL_SEED0 + i) for i in range(N_EP)]
    alive = np.ones(N_EP, bool)
    length = np.zeros(N_EP, int)
    states = [[obs[i].copy()] for i in range(N_EP)] if record else None
    actions = [[] for _ in range(N_EP)] if record else None
    stateful = getattr(policy, "stateful", False)     # e.g. LQG keeps a filter state
    if stateful:
        policy.reset(N_EP)

    while alive.any():
        idx = np.where(alive)[0]
        o = obs[idx].copy()
        if noise > 0:
            o += np.stack([noise_rng[i].normal(0.0, noise, 4) for i in idx])
        acts = policy(o.astype(np.float32), idx) if stateful else policy(o.astype(np.float32))
        for a, i in zip(np.atleast_1d(acts), idx):
            s, _, term, trunc, _ = envs[i].step(int(a))
            length[i] += 1
            if impulse > 0 and length[i] % IMPULSE_PERIOD == 0 and not (term or trunc):
                st = np.array(envs[i].unwrapped.state, dtype=np.float64)
                st[3] += impulse * kick_rng[i].choice([-1.0, 1.0])
                envs[i].unwrapped.state = st
                s = st
            obs[i] = s
            if record:
                states[i].append(np.asarray(s, dtype=np.float64).copy())
                actions[i].append(int(a))
            if term or trunc:
                alive[i] = False
    return length, states, actions


def quality(states, actions):
    """Per-episode regulation metrics, normalized per time step so that
    episodes of different length are comparable."""
    rms_t, rms_x, mae_t, chat = [], [], [], []
    for st, ac in zip(states, actions):
        st = np.asarray(st)
        th = st[:, 2]
        rms_t.append(np.degrees(np.sqrt(np.mean(th ** 2))))
        rms_x.append(np.sqrt(np.mean(st[:, 0] ** 2)))
        mae_t.append(np.degrees(np.mean(np.abs(th))))          # IAE / T
        chat.append(np.mean(np.abs(np.diff(ac))) if len(ac) > 1 else 0.0)
    return {"rms_theta_deg": float(np.mean(rms_t)),
            "rms_x_m": float(np.mean(rms_x)),
            "mae_theta_deg": float(np.mean(mae_t)),
            "chattering": float(np.mean(chat))}


# --- aggregation -------------------------------------------------------------

def evaluate_instance(policy):
    res = {}
    length, st, ac = rollout(policy, record=True)
    res["nominal"] = {"return": float(length.mean()),
                      "return_std_ep": float(length.std()),
                      "success_rate": float(np.mean(length >= 500)),
                      **quality(st, ac)}
    for p in ("mass_pole", "mass_cart", "length"):
        res[p] = [float(rollout(policy, env_kw={p: s})[0].mean()) for s in GRID[p]]
    res["noise"] = [float(rollout(policy, noise=n)[0].mean()) for n in GRID["noise"]]
    res["impulse"] = [float(rollout(policy, impulse=i)[0].mean()) for i in GRID["impulse"]]
    return res


STRESS = {"length3": ("length", 3.0), "length4": ("length", 4.0),
          "noise02": ("noise", 0.2), "noise03": ("noise", 0.3),
          "impulse10": ("impulse", 1.0), "impulse15": ("impulse", 1.5)}


def stress_returns(pol):
    out = {}
    for k, (kind, v) in STRESS.items():
        if kind == "length":
            out[k] = float(rollout(pol, env_kw={"length": v})[0].mean())
        elif kind == "noise":
            out[k] = float(rollout(pol, noise=v)[0].mean())
        else:
            out[k] = float(rollout(pol, impulse=v)[0].mean())
    return out


def lqr_sensitivity():
    """Vary R (main knob) at the nominal Q, and Q_theta at the nominal R."""
    designs = [(10.0, r) for r in (0.01, 0.1, 1.0, 10.0)] + [(1.0, 0.1), (100.0, 0.1)]
    rows = []
    for q_theta, r in designs:
        ctrl = LQRController(Q=np.diag([1.0, 1.0, q_theta, 1.0]), R=np.array([[r]]))
        pol = lqr_policy(ctrl)
        length, st, ac = rollout(pol, record=True)
        rows.append({"q_theta": q_theta, "r": r, "K": np.round(ctrl.K.ravel(), 2).tolist(),
                     "return": float(length.mean()), **quality(st, ac), **stress_returns(pol)})
        print("LQR sens", q_theta, r, {k: round(v) for k, v in rows[-1].items()
                                       if k in STRESS}, flush=True)
    return rows


def lqr_only():
    """Refresh only the LQR entries and the sensitivity table in an existing
    results/multiseed.json (cheap: the LQR needs no training)."""
    path = os.path.join(ROOT, "multiseed.json")
    summary = json.load(open(path))
    for name, insts in lqr_controllers().items():
        res = evaluate_instance(insts[0][1])
        s = {"nominal": {k: agg([v]) for k, v in res["nominal"].items()}}
        for p in ("mass_pole", "mass_cart", "length", "noise", "impulse"):
            arr = np.array([res[p]])
            s[p] = {"mean": arr.mean(0).round(2).tolist(), "std": arr.std(0).round(2).tolist(),
                    "min": arr.min(0).round(2).tolist(), "max": arr.max(0).round(2).tolist(),
                    "per_seed": arr.round(1).tolist()}
        summary["controllers"][name] = s
    summary["lqr_sensitivity"] = lqr_sensitivity()
    summary = restat(summary)
    with open(path, "w") as f:
        json.dump(summary, f, indent=1)
    print("Updated LQR entries in results/multiseed.json")


# --- LQG (LQR + steady-state Kalman filter) ----------------------------------

LQG_R = 1.0                  # the single LQR design used throughout (R = 1)
LQG_FIXED_SIGMA = 0.3        # a single filter designed for the largest noise level


def evaluate_lqg_matched(K):
    """Noise-matched LQG: the filter is designed for the sensor-noise level of
    each test condition (sigma known from the sensor specification). Without
    noise the filter gain is the identity, so the noise-free sweeps reduce to
    the LQR-based law, and are computed with sigma_design = 0."""
    res = evaluate_instance(LQGPolicy(K, 0.0))
    res["noise"] = [float(rollout(LQGPolicy(K, n), noise=n)[0].mean()) for n in GRID["noise"]]
    return res


def lqg_sensitivity(K_by_R):
    """How much do the LQG results at the noisiest levels depend on the filter's
    process-noise level sigma_F and on the LQR weighting?"""
    rows = []
    for r, K in K_by_R.items():
        for sf in (0.3, 1.0, 3.0):
            row = {"r": r, "sigma_f": sf}
            for n in (0.2, 0.3):
                row[f"noise{n}"] = float(rollout(LQGPolicy(K, n, sigma_f=sf), noise=n)[0].mean())
            rows.append(row)
            print("LQG sens", row, flush=True)
    return rows


def summarize_single(res):
    s = {"nominal": {k: agg([v]) for k, v in res["nominal"].items()}}
    for p in ("mass_pole", "mass_cart", "length", "noise", "impulse"):
        arr = np.array([res[p]])
        s[p] = {"mean": arr.mean(0).round(2).tolist(), "std": [0.0] * arr.shape[1],
                "min": arr.min(0).round(2).tolist(), "max": arr.max(0).round(2).tolist(),
                "per_seed": arr.round(1).tolist()}
    return s


def summarize_seeds(inst):
    names = list(inst)
    s = {"nominal": {k: agg([inst[n]["nominal"][k] for n in names])
                     for k in inst[names[0]]["nominal"]}}
    for p in ("mass_pole", "mass_cart", "length", "noise", "impulse"):
        arr = np.array([inst[n][p] for n in names])
        s[p] = {"mean": arr.mean(0).round(2).tolist(), "std": arr.std(0).round(2).tolist(),
                "min": arr.min(0).round(2).tolist(), "max": arr.max(0).round(2).tolist(),
                "per_seed": arr.round(1).tolist()}
    return s


def training_stats(algo):
    curves = [json.load(open(os.path.join(SEED_DIR, f"{algo.lower()}_s{s}_curve.json")))
              for s in SEEDS]
    solves = [c["time_to_solve"] for c in curves]
    solved = [x for x in solves if x is not None]
    return {"time_to_solve": solves, "solve_rate": len(solved) / len(SEEDS),
            "solve_mean": float(np.mean(solved)) if solved else None,
            "solve_std": None, "max_curve": [c["max_curve"] for c in curves],
            "timesteps": curves[0]["timesteps"], "curves": [c["curve"] for c in curves],
            "wallclock_s": [c["wallclock_s"] for c in curves]}


def add_extensions(summary):
    """LQG (noise-matched and fixed) and domain-randomized PPO."""
    K1 = LQRController(Q=LQR_Q, R=np.array([[LQG_R]])).K
    K01 = LQRController(Q=LQR_Q, R=np.array([[0.1]])).K
    summary["controllers"]["LQG"] = summarize_single(evaluate_lqg_matched(K1))
    print("LQG noise:", summary["controllers"]["LQG"]["noise"]["mean"], flush=True)
    summary["controllers"]["LQG_fixed"] = summarize_single(
        evaluate_instance(LQGPolicy(K1, LQG_FIXED_SIGMA)))
    print("LQG_fixed nominal:", summary["controllers"]["LQG_fixed"]["nominal"]["return"]["mean"],
          "noise:", summary["controllers"]["LQG_fixed"]["noise"]["mean"],
          "impulse:", summary["controllers"]["LQG_fixed"]["impulse"]["mean"], flush=True)
    summary["lqg_sensitivity"] = lqg_sensitivity({1.0: K1, 0.1: K01})
    # where does the noise-matched LQG fail? (noise levels beyond the common grid)
    summary["lqg_beyond_grid"] = {str(n): float(rollout(LQGPolicy(K1, n), noise=n)[0].mean())
                                  for n in (0.4, 0.5, 0.7, 1.0)}
    print("LQG beyond grid:", summary["lqg_beyond_grid"], flush=True)
    for algo, insts in learner_controllers(("PPO_DR", "PPO_240k", "PPO_DR_240k")).items():
        inst = {}
        for name, pol in insts:
            inst[name] = evaluate_instance(pol)
            print(name, "nominal", inst[name]["nominal"]["return"], flush=True)
        summary["controllers"][algo] = summarize_seeds(inst)
        summary["training"][algo] = training_stats(algo)
    summary["lqg_design"] = {"lqr_R": LQG_R, "sigma_f": 1.0, "fixed_sigma": LQG_FIXED_SIGMA}
    return summary



def main():
    import sys
    if "--lqr-only" in sys.argv:
        lqr_only()
        return
    if "--extensions" in sys.argv:          # add LQG and PPO_DR to an existing JSON
        path = os.path.join(ROOT, "multiseed.json")
        summary = restat(add_extensions(json.load(open(path))))
        with open(path, "w") as f:
            json.dump(summary, f, indent=1)
        print("Added LQG and PPO_DR to results/multiseed.json")
        return
    ctrls = controllers()
    raw = {}
    for algo, insts in ctrls.items():
        raw[algo] = {}
        for name, pol in insts:
            raw[algo][name] = evaluate_instance(pol)
            n = raw[algo][name]["nominal"]
            print(f"{name}: return {n['return']:.1f}, RMS th {n['rms_theta_deg']:.2f}, "
                  f"RMS x {n['rms_x_m']:.3f}, chatter {n['chattering']:.2f}", flush=True)

    summary = {"grid": GRID, "n_episodes": N_EP, "seeds": SEEDS, "controllers": {}}
    for algo, inst in raw.items():
        names = list(inst)
        s = {"nominal": {k: agg([inst[n]["nominal"][k] for n in names])
                         for k in inst[names[0]]["nominal"]}}
        for p in ("mass_pole", "mass_cart", "length", "noise", "impulse"):
            arr = np.array([inst[n][p] for n in names])
            s[p] = {"mean": arr.mean(0).round(2).tolist(), "std": arr.std(0).round(2).tolist(),
                    "min": arr.min(0).round(2).tolist(), "max": arr.max(0).round(2).tolist(),
                    "per_seed": arr.round(1).tolist()}
        summary["controllers"][algo] = s

    # training-side statistics from the curves
    train = {}
    for algo in ("DQN", "PPO"):
        curves = [json.load(open(os.path.join(SEED_DIR, f"{algo.lower()}_s{s}_curve.json")))
                  for s in SEEDS]
        solves = [c["time_to_solve"] for c in curves]
        solved = [x for x in solves if x is not None]
        train[algo] = {"time_to_solve": solves,
                       "solve_rate": len(solved) / len(SEEDS),
                       "solve_mean": float(np.mean(solved)) if solved else None,
                       "solve_std": float(np.std(solved)) if solved else None,
                       "max_curve": [c["max_curve"] for c in curves],
                       "timesteps": curves[0]["timesteps"],
                       "curves": [c["curve"] for c in curves],
                       "wallclock_s": [c["wallclock_s"] for c in curves]}
    summary["training"] = train
    summary["lqr_sensitivity"] = lqr_sensitivity()
    summary = add_extensions(summary)
    summary = restat(summary)   # across-seed summaries with the sample SD

    with open(os.path.join(ROOT, "multiseed.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("Saved results/multiseed.json")


if __name__ == "__main__":
    main()
