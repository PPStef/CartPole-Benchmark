"""
Evaluate and compare the three controllers on CartPole-v1:

  * LQR  -- classical model-based baseline (no learning)
  * DQN  -- learned value-based agent
  * PPO  -- learned policy-gradient agent

We report, over many fresh episodes, the mean +/- std episode reward (i.e. the
number of steps the pole stays up, capped at 500). We also record one full
state trajectory per controller so we can visualize *control quality* -- how
tightly each keeps the pole angle near zero, not just whether it survives.

Run:  python -m legacy.evaluate
"""

import os
import csv
import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN, PPO

from src.lqr_baseline import LQRController

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
N_EVAL_EPISODES = 50


def run_episodes(policy, n_episodes, seed_offset=0):
    """Run n_episodes, return list of episode rewards."""
    env = gym.make("CartPole-v1")
    rewards = []
    for ep in range(n_episodes):
        state, _ = env.reset(seed=1000 + seed_offset + ep)
        total, done = 0.0, False
        while not done:
            action, _ = policy.predict(state, deterministic=True)
            action = int(action)
            state, reward, term, trunc, _ = env.step(action)
            total += reward
            done = term or trunc
        rewards.append(total)
    return rewards


def record_trajectory(policy, seed=42, max_steps=200):
    """Run one episode, returning the array of states over time.

    Columns of the returned array: [x, x_dot, theta, theta_dot].
    """
    env = gym.make("CartPole-v1")
    state, _ = env.reset(seed=seed)
    traj = [state.copy()]
    for _ in range(max_steps):
        action, _ = policy.predict(state, deterministic=True)
        action = int(action)
        state, _, term, trunc, _ = env.step(action)
        traj.append(state.copy())
        if term or trunc:
            break
    return np.array(traj)


def main():
    # Load controllers
    controllers = {
        "LQR": LQRController(),
        "DQN": DQN.load(os.path.join(RESULTS_DIR, "dqn_cartpole")),
        "PPO": PPO.load(os.path.join(RESULTS_DIR, "ppo_cartpole")),
    }

    # --- Aggregate performance --------------------------------------------
    metrics = {}
    for name, ctrl in controllers.items():
        rewards = run_episodes(ctrl, N_EVAL_EPISODES)
        metrics[name] = {
            "mean": float(np.mean(rewards)),
            "std": float(np.std(rewards)),
            "min": float(np.min(rewards)),
            "max": float(np.max(rewards)),
        }
        print(f"{name}: {metrics[name]['mean']:.1f} +/- {metrics[name]['std']:.1f}")

    # Write metrics to CSV (goes straight into the paper's results table)
    with open(os.path.join(RESULTS_DIR, "metrics.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["controller", "mean_reward", "std_reward",
                         "min_reward", "max_reward"])
        for name, m in metrics.items():
            writer.writerow([name, m["mean"], m["std"], m["min"], m["max"]])

    # --- Representative trajectories ---------------------------------------
    trajectories = {name: record_trajectory(ctrl)
                    for name, ctrl in controllers.items()}
    np.save(os.path.join(RESULTS_DIR, "trajectories.npy"), trajectories,
            allow_pickle=True)
    np.save(os.path.join(RESULTS_DIR, "metrics.npy"), metrics,
            allow_pickle=True)
    print("Saved metrics.csv, metrics.npy and trajectories.npy to results/")


if __name__ == "__main__":
    main()
