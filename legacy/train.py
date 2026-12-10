"""
Train reinforcement-learning agents on CartPole-v1.

We train two standard algorithms from Stable-Baselines3:

  * DQN  -- a value-based method (learns Q(s, a), acts greedily).
  * PPO  -- a policy-gradient method (learns the policy directly).

Both *learn* to balance the pole purely from trial-and-error reward, with no
knowledge of the physics -- the opposite of the LQR baseline, which is handed
the model. During training we periodically evaluate the agent on a set of
fresh episodes and record the mean reward, giving us a learning curve.

Run:  python -m legacy.train
"""

import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
SEED = 0


class LearningCurveCallback(BaseCallback):
    """Evaluate the agent every `eval_freq` steps and log mean reward.

    Storing (timestep, mean_reward) pairs lets us plot how quickly each
    algorithm learns -- the standard way to compare sample efficiency.
    """

    def __init__(self, eval_env, eval_freq=2000, n_eval_episodes=10):
        super().__init__()
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.timesteps = []
        self.mean_rewards = []

    def _on_step(self):
        if self.n_calls % self.eval_freq == 0:
            mean_r, _ = evaluate_policy(
                self.model, self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=True,
            )
            self.timesteps.append(self.num_timesteps)
            self.mean_rewards.append(mean_r)
        return True


def train_agent(algo_name, total_timesteps):
    """Train one agent and return (model, learning_curve)."""
    train_env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")

    if algo_name == "DQN":
        model = DQN(
            "MlpPolicy", train_env, seed=SEED, verbose=0,
            learning_rate=2.3e-3, batch_size=64, buffer_size=100_000,
            learning_starts=1000, gamma=0.99, target_update_interval=10,
            train_freq=256, gradient_steps=128,
            exploration_fraction=0.16, exploration_final_eps=0.04,
            policy_kwargs=dict(net_arch=[256, 256]),
        )
    elif algo_name == "PPO":
        model = PPO(
            "MlpPolicy", train_env, seed=SEED, verbose=0,
            n_steps=1024, batch_size=256, gae_lambda=0.98,
            gamma=0.999, n_epochs=4, ent_coef=0.01,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")

    callback = LearningCurveCallback(eval_env)
    model.learn(total_timesteps=total_timesteps, callback=callback)

    curve = {
        "timesteps": callback.timesteps,
        "mean_rewards": callback.mean_rewards,
    }
    return model, curve


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    configs = {"DQN": 60_000, "PPO": 40_000}
    curves = {}

    for algo, steps in configs.items():
        print(f"Training {algo} for {steps} timesteps...")
        model, curve = train_agent(algo, steps)
        model.save(os.path.join(RESULTS_DIR, f"{algo.lower()}_cartpole"))
        curves[algo] = curve
        final = curve["mean_rewards"][-1] if curve["mean_rewards"] else float("nan")
        print(f"  {algo} final eval mean reward: {final:.1f}")

    np.save(os.path.join(RESULTS_DIR, "learning_curves.npy"), curves,
            allow_pickle=True)
    print("Saved models and learning curves to results/")


if __name__ == "__main__":
    main()
