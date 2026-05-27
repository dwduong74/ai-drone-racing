"""
PPO training script for G&CNet.

Usage:
  python train/train_gcnet.py                          # balanced policy
  python train/train_gcnet.py --policy aggressive      # M16-style
  python train/train_gcnet.py --policy conservative    # M23-style
  python train/train_gcnet.py --resume runs/gcnet/model.zip
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from src.simulation.drone_env import DroneRacingEnv
from src.control.reward import reward_aggressive, reward_balanced, reward_conservative


# ── Args ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--policy",   default="balanced",
                   choices=["aggressive", "balanced", "conservative"])
    p.add_argument("--n_envs",   type=int, default=16)
    p.add_argument("--steps",    type=int, default=10_000_000)
    p.add_argument("--run_dir",  default="runs/gcnet")
    p.add_argument("--resume",   default=None, help="Path to .zip to resume")
    p.add_argument("--rand_frac",type=float, default=0.25,
                   help="Domain randomisation fraction (0=off)")
    p.add_argument("--cfg",      default="configs/default.yaml")
    return p.parse_args()


# ── Env factory ───────────────────────────────────────────────────────────────

def make_env(reward_fn, rand_frac, seed):
    def _init():
        env = DroneRacingEnv(
            domain_rand_frac=rand_frac,
            reward_fn=reward_fn,
            seed=seed,
        )
        return Monitor(env)
    return _init


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(f"{args.run_dir}/checkpoints", exist_ok=True)
    os.makedirs(f"{args.run_dir}/eval", exist_ok=True)
    os.makedirs(f"{args.run_dir}/tb", exist_ok=True)

    # Load config
    with open(args.cfg) as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg["training"]
    gcnet_cfg = cfg["gcnet"]

    # Reward function
    reward_map = {
        "aggressive":   reward_aggressive,
        "balanced":     reward_balanced,
        "conservative": reward_conservative,
    }
    reward_fn = reward_map[args.policy]()

    # Vectorised training envs
    train_env = SubprocVecEnv([
        make_env(reward_fn, args.rand_frac, seed=i)
        for i in range(args.n_envs)
    ])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    # Single eval env (no domain randomisation, no reward normalisation)
    eval_env = Monitor(DroneRacingEnv(domain_rand_frac=0.0, reward_fn=reward_fn))

    # Policy network kwargs matching GCNet spec (3×64, ReLU)
    policy_kwargs = dict(
        net_arch=dict(
            pi=[gcnet_cfg["hidden_size"]] * gcnet_cfg["n_layers"],
            vf=[gcnet_cfg["hidden_size"]] * gcnet_cfg["n_layers"],
        ),
        activation_fn=__import__("torch.nn", fromlist=["ReLU"]).ReLU,
    )

    # Callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=max(100_000 // args.n_envs, 1),
        save_path=f"{args.run_dir}/checkpoints",
        name_prefix="gcnet",
        save_vecnormalize=True,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=f"{args.run_dir}/best",
        log_path=f"{args.run_dir}/eval",
        eval_freq=max(50_000 // args.n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
    )

    if args.resume:
        print(f"Resuming from {args.resume}")
        model = PPO.load(
            args.resume, env=train_env,
            tensorboard_log=f"{args.run_dir}/tb",
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=train_cfg["learning_rate"],
            n_steps=train_cfg["batch_size"] // args.n_envs,
            batch_size=train_cfg["batch_size"],
            n_epochs=train_cfg["n_epochs"],
            gamma=train_cfg["gamma"],
            gae_lambda=train_cfg["gae_lambda"],
            clip_range=train_cfg["clip_range"],
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log=f"{args.run_dir}/tb",
        )

    print(f"\nPolicy:       {args.policy}")
    print(f"Envs:         {args.n_envs}")
    print(f"Domain rand:  ±{args.rand_frac*100:.0f}%")
    print(f"Total steps:  {args.steps:,}")
    print(f"Save to:      {args.run_dir}\n")

    model.learn(
        total_timesteps=args.steps,
        callback=[checkpoint_cb, eval_cb],
        progress_bar=True,
    )

    model.save(f"{args.run_dir}/gcnet_final_{args.policy}")
    train_env.save(f"{args.run_dir}/vec_normalize.pkl")
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
