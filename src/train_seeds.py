"""
Train DQN or PPO on CartPole-v1 for several random seeds and save every model.

Each run uses the SAME training budget for both algorithms, saves the final
model to results/seeds/<algo>_s<seed>.zip and its learning curve to
results/seeds/<algo>_s<seed>_curve.json. The curve is a cheap 10-episode
evaluation every EVAL_FREQ steps; the reported performance numbers in the
paper come from a separate, larger evaluation in src/eval_all.py.

PPO_DR is PPO with exactly the same configuration and budget, trained under
domain randomization: at every training episode the pole length, pole mass and
cart mass are redrawn and Gaussian noise of a redrawn standard deviation is
added to the observations (ranges = the robustness ranges tested at
evaluation; impulsive disturbances are NOT randomized, so they test
generalization to an unseen perturbation type). Its learning curve is measured
on the nominal plant, like the others.

Usage:  python -m src.train_seeds DQN 0 1 2 3 4
        python -m src.train_seeds PPO 0 1 2 3 4
        python -m src.train_seeds PPO_DR 0 1 2 3 4
        python -m src.train_seeds PPO_240k 0 1 2 3 4      # 4x budget (budget study)
        python -m src.train_seeds PPO_DR_240k 0 1 2 3 4
"""

import os
import sys
import json
import time

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy

torch.set_num_threads(1)  # small nets: one thread per process is fastest

SEED_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "seeds")
BUDGET = 60_000          # identical for both algorithms
EVAL_FREQ = 2_000
SOLVE_THRESHOLD = 475.0


DR_RANGES = {"length": (0.5, 4.0),      # scale factors, log-uniform
             "mass_pole": (0.5, 3.0),   # uniform
             "mass_cart": (0.5, 3.0),   # uniform
             "noise": (0.0, 0.3)}       # observation-noise SD, uniform


class RandomizedCartPole(gym.Wrapper):
    """Redraws the plant parameters and the observation-noise level at every
    reset; termination still uses the true (noise-free) state."""

    def __init__(self, env, seed):
        super().__init__(env)
        self.rng = np.random.default_rng(1_000 + seed)
        self.sigma = 0.0

    def reset(self, **kwargs):
        u = self.env.unwrapped
        lo, hi = DR_RANGES["length"]
        u.length = 0.5 * float(np.exp(self.rng.uniform(np.log(lo), np.log(hi))))
        u.masspole = 0.1 * float(self.rng.uniform(*DR_RANGES["mass_pole"]))
        u.masscart = 1.0 * float(self.rng.uniform(*DR_RANGES["mass_cart"]))
        u.total_mass = u.masspole + u.masscart
        u.polemass_length = u.masspole * u.length
        self.sigma = float(self.rng.uniform(*DR_RANGES["noise"]))
        obs, info = self.env.reset(**kwargs)
        return self._noisy(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._noisy(obs), r, term, trunc, info

    def _noisy(self, obs):
        if self.sigma <= 0:
            return obs
        return (obs + self.rng.normal(0.0, self.sigma, obs.shape)).astype(np.float32)


def parse(algo):
    """'PPO_DR_240k' -> ('PPO_DR', 240000); 'PPO' -> ('PPO', BUDGET)."""
    if algo.endswith("k") and algo.rsplit("_", 1)[-1][:-1].isdigit():
        base, b = algo.rsplit("_", 1)
        return base, int(b[:-1]) * 1000
    return algo, BUDGET


def build(algo, seed):
    algo, _ = parse(algo)
    env = gym.make("CartPole-v1")
    if algo == "PPO_DR":
        env = RandomizedCartPole(env, seed)
        algo = "PPO"
    if algo == "DQN":
        # RL Zoo hyperparameters for CartPole-v1
        return DQN("MlpPolicy", env, seed=seed, verbose=0,
                   learning_rate=2.3e-3, batch_size=64, buffer_size=100_000,
                   learning_starts=1000, gamma=0.99, target_update_interval=10,
                   train_freq=256, gradient_steps=128,
                   exploration_fraction=0.16, exploration_final_eps=0.04,
                   policy_kwargs=dict(net_arch=[256, 256]))
    if algo == "PPO":
        # fixed configuration, not tuned for this task
        return PPO("MlpPolicy", env, seed=seed, verbose=0, n_steps=1024,
                   batch_size=256, gae_lambda=0.98, gamma=0.999, n_epochs=4,
                   ent_coef=0.01)
    raise ValueError(algo)


class Curve(BaseCallback):
    def __init__(self, seed):
        super().__init__()
        self.eval_env = gym.make("CartPole-v1")
        self.eval_env.reset(seed=10_000 + seed)
        self.ts, self.rw = [], []

    def _on_step(self):
        if self.n_calls % EVAL_FREQ == 0:
            m, _ = evaluate_policy(self.model, self.eval_env,
                                   n_eval_episodes=10, deterministic=True)
            self.ts.append(int(self.num_timesteps))
            self.rw.append(float(m))
        return True


def main():
    algo = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2:]]
    os.makedirs(SEED_DIR, exist_ok=True)
    for seed in seeds:
        t0 = time.time()
        model = build(algo, seed)
        cb = Curve(seed)
        budget = parse(algo)[1]
        model.learn(total_timesteps=budget, callback=cb)
        model.save(os.path.join(SEED_DIR, f"{algo.lower()}_s{seed}"))
        solve = next((t for t, r in zip(cb.ts, cb.rw) if r >= SOLVE_THRESHOLD), None)
        info = {"algo": algo, "seed": seed, "budget": budget,
                "timesteps": cb.ts, "curve": cb.rw,
                "time_to_solve": solve, "max_curve": max(cb.rw),
                "wallclock_s": round(time.time() - t0, 1)}
        with open(os.path.join(SEED_DIR, f"{algo.lower()}_s{seed}_curve.json"), "w") as f:
            json.dump(info, f)
        print(f"{algo} seed {seed}: solve@{solve} max {max(cb.rw):.0f} "
              f"last {cb.rw[-1]:.0f} ({info['wallclock_s']} s)", flush=True)


if __name__ == "__main__":
    main()
