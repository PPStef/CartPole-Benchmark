"""
Robustness and control-quality experiments (E4-E7) for the paper.

All four reuse the seed-0 agents already trained in results/ plus the nominal
LQR, and probe them under conditions the plain reward number can't reveal:

  E4  control quality   -- how *tightly* each regulates (not just survival)
  E5  model mismatch    -- vary pole mass / length at test time
  E6  observation noise -- add Gaussian sensor noise
  E7  external impulses  -- kick the pole mid-episode and measure survival

Run:  python -m legacy.experiments
"""

import os
import csv
import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN, PPO

from src.lqr_baseline import LQRController

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
TAU = 0.02  # seconds per step


# --- Environment helpers -----------------------------------------------------

def make_cartpole(mass_scale=1.0, length_scale=1.0):
    """CartPole with optionally perturbed pole mass / length (for E5)."""
    env = gym.make("CartPole-v1")
    u = env.unwrapped
    u.masspole = 0.1 * mass_scale
    u.length = 0.5 * length_scale
    u.total_mass = u.masspole + u.masscart
    u.polemass_length = u.masspole * u.length
    return env


def load_controllers():
    return {
        "LQR": LQRController(),
        "DQN": DQN.load(os.path.join(RESULTS_DIR, "dqn_cartpole")),
        "PPO": PPO.load(os.path.join(RESULTS_DIR, "ppo_cartpole")),
    }


def act(policy, obs):
    a, _ = policy.predict(obs, deterministic=True)
    return int(a)


# --- E4: control quality -----------------------------------------------------

def run_with_log(policy, env, seed, max_steps=500):
    """Run one episode, returning (states[T,4], actions[T], reward)."""
    state, _ = env.reset(seed=seed)
    states, actions, total = [state.copy()], [], 0.0
    for _ in range(max_steps):
        a = act(policy, state)
        state, r, term, trunc, _ = env.step(a)
        states.append(state.copy())
        actions.append(a)
        total += r
        if term or trunc:
            break
    return np.array(states), np.array(actions), total


def control_quality(n_episodes=20):
    """Compute regulation metrics over successful (survived) episodes."""
    controllers = load_controllers()
    rows = []
    for name, ctrl in controllers.items():
        rms_theta, rms_x, iae, chatter, lengths = [], [], [], [], []
        for ep in range(n_episodes):
            env = make_cartpole()
            states, actions, total = run_with_log(ctrl, env, seed=2000 + ep)
            theta = states[:, 2]
            x = states[:, 0]
            rms_theta.append(np.degrees(np.sqrt(np.mean(theta ** 2))))
            rms_x.append(np.sqrt(np.mean(x ** 2)))
            iae.append(np.sum(np.abs(theta)) * TAU)  # IAE of angle (rad*s)
            if len(actions) > 1:
                chatter.append(np.mean(np.abs(np.diff(actions))))
            lengths.append(total)
        rows.append({
            "controller": name,
            "rms_angle_deg": np.mean(rms_theta),
            "rms_cart_pos_m": np.mean(rms_x),
            "iae_angle": np.mean(iae),
            "chattering": np.mean(chatter),
            "mean_length": np.mean(lengths),
        })
        print(f"E4 {name}: RMS angle {rows[-1]['rms_angle_deg']:.2f} deg, "
              f"RMS pos {rows[-1]['rms_cart_pos_m']:.3f} m, "
              f"chatter {rows[-1]['chattering']:.3f}, len {rows[-1]['mean_length']:.0f}")
    _write_csv("e4_control_quality.csv", rows,
               ["controller", "rms_angle_deg", "rms_cart_pos_m",
                "iae_angle", "chattering", "mean_length"])
    return rows


# --- E5: model mismatch ------------------------------------------------------

def _mean_reward(policy, env_factory, n_episodes=20, seed0=3000):
    rewards = []
    for ep in range(n_episodes):
        env = env_factory()
        state, _ = env.reset(seed=seed0 + ep)
        total, done = 0.0, False
        while not done:
            state, r, term, trunc, _ = env.step(act(policy, state))
            total += r
            done = term or trunc
        rewards.append(total)
    return float(np.mean(rewards))


def model_mismatch():
    controllers = load_controllers()
    scales = [0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
    results = {"scales": scales, "mass": {}, "length": {}}
    for name, ctrl in controllers.items():
        results["mass"][name] = [
            _mean_reward(ctrl, lambda s=s: make_cartpole(mass_scale=s))
            for s in scales]
        results["length"][name] = [
            _mean_reward(ctrl, lambda s=s: make_cartpole(length_scale=s))
            for s in scales]
        print(f"E5 {name} mass sweep:   {[f'{v:.0f}' for v in results['mass'][name]]}")
        print(f"E5 {name} length sweep: {[f'{v:.0f}' for v in results['length'][name]]}")
    np.save(os.path.join(RESULTS_DIR, "e5_model_mismatch.npy"), results,
            allow_pickle=True)
    return results


# --- E6: observation noise ---------------------------------------------------

def _mean_reward_noisy(policy, noise_std, n_episodes=20, seed0=4000):
    rewards = []
    for ep in range(n_episodes):
        env = make_cartpole()
        state, _ = env.reset(seed=seed0 + ep)
        total, done = 0.0, False
        rng = np.random.default_rng(seed0 + ep)
        while not done:
            obs = state + rng.normal(0, noise_std, size=4) if noise_std > 0 else state
            state, r, term, trunc, _ = env.step(act(policy, obs))
            total += r
            done = term or trunc
        rewards.append(total)
    return float(np.mean(rewards))


def observation_noise():
    controllers = load_controllers()
    levels = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
    results = {"levels": levels, "reward": {}}
    for name, ctrl in controllers.items():
        results["reward"][name] = [_mean_reward_noisy(ctrl, n) for n in levels]
        print(f"E6 {name}: {[f'{v:.0f}' for v in results['reward'][name]]}")
    np.save(os.path.join(RESULTS_DIR, "e6_obs_noise.npy"), results,
            allow_pickle=True)
    return results


# --- E7: external disturbance (impulses) -------------------------------------

def _mean_reward_disturbed(policy, impulse, period=50, n_episodes=20, seed0=5000):
    rewards = []
    for ep in range(n_episodes):
        env = make_cartpole()
        state, _ = env.reset(seed=seed0 + ep)
        rng = np.random.default_rng(seed0 + ep)
        total, done, t = 0.0, False, 0
        while not done:
            state, r, term, trunc, _ = env.step(act(policy, state))
            total += r
            t += 1
            if impulse > 0 and t % period == 0 and not (term or trunc):
                s = np.array(env.unwrapped.state, dtype=np.float64)
                s[3] += impulse * rng.choice([-1.0, 1.0])  # kick pole ang. velocity
                env.unwrapped.state = s
                state = s.astype(np.float32)
            done = term or trunc
        rewards.append(total)
    return float(np.mean(rewards))


def disturbance():
    controllers = load_controllers()
    impulses = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    results = {"impulses": impulses, "reward": {}}
    for name, ctrl in controllers.items():
        results["reward"][name] = [_mean_reward_disturbed(ctrl, i) for i in impulses]
        print(f"E7 {name}: {[f'{v:.0f}' for v in results['reward'][name]]}")
    np.save(os.path.join(RESULTS_DIR, "e7_disturbance.npy"), results,
            allow_pickle=True)
    return results


# --- utils -------------------------------------------------------------------

def _write_csv(fname, rows, fields):
    with open(os.path.join(RESULTS_DIR, fname), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    print("=== E4: control quality ===");      control_quality()
    print("=== E5: model mismatch ===");       model_mismatch()
    print("=== E6: observation noise ===");    observation_noise()
    print("=== E7: external disturbance ===");  disturbance()
    print("Done E4-E7.")


if __name__ == "__main__":
    main()
