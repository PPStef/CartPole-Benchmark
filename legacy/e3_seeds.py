"""
E3 - Run-to-run variance across random seeds.

A single training run proves little: RL is stochastic, and DQN in particular is
notorious for seed sensitivity. Here we retrain DQN and PPO across several seeds
and report, for each, the distribution of:

  * final evaluation reward
  * timesteps-to-solve (first eval where mean reward >= SOLVE_THRESHOLD)

This turns "our agent got 495" into a defensible statistical statement and
exposes PPO's much lower variance versus DQN.

Run:  python -m legacy.e3_seeds
"""

import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
SEEDS = [0, 1, 2, 3, 4]
SOLVE_THRESHOLD = 475.0
BUDGET = {"DQN": 60_000, "PPO": 40_000}


class Curve(BaseCallback):
    def __init__(self, eval_env, eval_freq=2000, n=10):
        super().__init__()
        self.eval_env, self.eval_freq, self.n = eval_env, eval_freq, n
        self.ts, self.rw = [], []

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            m, _ = evaluate_policy(self.model, self.eval_env,
                                   n_eval_episodes=self.n, deterministic=True)
            self.ts.append(self.num_timesteps)
            self.rw.append(m)
        return True


def build(algo, seed):
    env = gym.make("CartPole-v1")
    if algo == "DQN":
        return DQN("MlpPolicy", env, seed=seed, verbose=0,
                   learning_rate=2.3e-3, batch_size=64, buffer_size=100_000,
                   learning_starts=1000, gamma=0.99, target_update_interval=10,
                   train_freq=256, gradient_steps=128,
                   exploration_fraction=0.16, exploration_final_eps=0.04,
                   policy_kwargs=dict(net_arch=[256, 256]))
    return PPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=1024,
               batch_size=256, gae_lambda=0.98, gamma=0.999, n_epochs=4,
               ent_coef=0.01)


def timesteps_to_solve(ts, rw):
    for t, r in zip(ts, rw):
        if r >= SOLVE_THRESHOLD:
            return t
    return None  # never solved within budget


PARTIAL = os.path.join(RESULTS_DIR, "e3_partial.json")


def run_one(algo, seed):
    model = build(algo, seed)
    eval_env = gym.make("CartPole-v1")
    cb = Curve(eval_env)
    model.learn(total_timesteps=BUDGET[algo], callback=cb)
    final = float(cb.rw[-1]) if cb.rw else float("nan")
    tts = timesteps_to_solve(cb.ts, cb.rw)
    return final, tts


def aggregate():
    """Combine partial per-seed results into the final summary + npy."""
    import json
    with open(PARTIAL) as f:
        data = json.load(f)
    summary = {}
    for algo in ("DQN", "PPO"):
        entries = data.get(algo, {})
        finals = [v["final"] for v in entries.values()]
        solves = [v["solve"] for v in entries.values()]
        solved = [s for s in solves if s is not None]
        summary[algo] = {
            "finals": finals,
            "final_mean": float(np.mean(finals)) if finals else None,
            "final_std": float(np.std(finals)) if finals else None,
            "solves": solves,
            "solve_mean": float(np.mean(solved)) if solved else None,
            "solve_rate": len(solved) / len(finals) if finals else None,
        }
        s = summary[algo]
        print(f"{algo}: final {s['final_mean']:.0f}+/-{s['final_std']:.0f}, "
              f"solved {s['solve_rate']*100:.0f}%, mean solve@ {s['solve_mean']}")
    np.save(os.path.join(RESULTS_DIR, "e3_seeds.npy"), summary, allow_pickle=True)
    print("Saved e3_seeds.npy")


def main():
    """Usage: python -m legacy.e3_seeds <ALGO> <seed> [seed ...]
             python -m legacy.e3_seeds aggregate"""
    import sys, json
    args = sys.argv[1:]
    if args and args[0] == "aggregate":
        aggregate()
        return

    algo = args[0]
    seeds = [int(s) for s in args[1:]]
    data = {}
    if os.path.exists(PARTIAL):
        with open(PARTIAL) as f:
            data = json.load(f)
    data.setdefault(algo, {})
    for seed in seeds:
        final, tts = run_one(algo, seed)
        data[algo][str(seed)] = {"final": final, "solve": tts}
        print(f"  {algo} seed {seed}: final={final:.0f}, solve@={tts if tts else 'never'}")
        with open(PARTIAL, "w") as f:   # save after each seed
            json.dump(data, f, indent=2)


if __name__ == "__main__":
    main()
