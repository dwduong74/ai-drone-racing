"""Asymmetric Actor-Critic policy for drone racing (CoRL24_Xing / RSS24_Geles).

Architecture:
  Actor  — receives standard obs (50-dim spherical)  → deployable
  Critic — receives obs + privileged_state (20-dim)  → training-only

The privileged state contains full simulation state that is unavailable at
deployment time (exact position, velocity, gate world coordinates).

Usage in train_aigp.py:
    from src.control.asym_policy import AsymmetricActorCriticPolicy
    model = PPO(AsymmetricActorCriticPolicy, env, ...)

The env must wrap observations so that:
  - first OBS_DIM*STACK dims = standard actor obs
  - last PRIV_DIM dims      = privileged critic state

See AsymmetricWrapper for the env wrapper that adds privileged info.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Type, Union

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, FlattenExtractor
from stable_baselines3.common.type_aliases import Schedule
from gymnasium import spaces


# ── Privileged state layout ───────────────────────────────────────────────────
#   [0:3]   position world frame
#   [3:6]   velocity world frame
#   [6:10]  quaternion
#   [10:13] angular velocity body frame
#   [13:16] current gate position (world)
#   [16:19] next gate position (world)
#   [19]    gate distance (m)
# Total: 20-dim
PRIV_DIM  = 20
OBS_DIM   = 50   # actor obs (25 × 2 frame stack)


# ── Asymmetric feature extractor ──────────────────────────────────────────────

class AsymmetricFeaturesExtractor(BaseFeaturesExtractor):
    """Splits combined obs into actor_obs and priv_obs for critic."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = OBS_DIM):
        super().__init__(observation_space, features_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Return only actor obs (critic gets full obs separately)
        return obs[:, :OBS_DIM]


# ── Network modules ───────────────────────────────────────────────────────────

class ActorNet(nn.Module):
    """3-layer MLP actor (IROS21/MonoRace architecture: 3×64 ReLU)."""

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 64, layers: int = 3):
        super().__init__()
        dims = [obs_dim] + [hidden] * layers
        self.net = nn.Sequential(*[
            layer
            for i in range(len(dims) - 1)
            for layer in [nn.Linear(dims[i], dims[i+1]), nn.ReLU()]
        ])
        self.output_dim = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CriticNet(nn.Module):
    """Asymmetric critic: receives actor_obs + privileged_state.

    Uses a larger network (128-dim) since it has access to privileged info.
    """

    def __init__(self, obs_dim: int = OBS_DIM, priv_dim: int = PRIV_DIM,
                 hidden: int = 128, layers: int = 3):
        super().__init__()
        in_dim = obs_dim + priv_dim
        dims = [in_dim] + [hidden] * layers
        self.net = nn.Sequential(*[
            layer
            for i in range(len(dims) - 1)
            for layer in [nn.Linear(dims[i], dims[i+1]), nn.ReLU()]
        ])
        self.output_dim = hidden

    def forward(self, obs: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, priv], dim=-1)
        return self.net(x)


# ── Asymmetric Actor-Critic Policy ────────────────────────────────────────────

class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3-compatible asymmetric actor-critic policy.

    The observation space must be (OBS_DIM + PRIV_DIM,):
      - obs[:OBS_DIM]  = actor observation (spherical gate coords)
      - obs[OBS_DIM:]  = privileged state (full sim state, training only)

    Actor only sees obs[:OBS_DIM] → same observation as deployment.
    Critic sees full observation → can learn better value estimates.
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        net_arch: Optional[List] = None,
        activation_fn: Type[nn.Module] = nn.ReLU,
        actor_hidden: int = 64,
        critic_hidden: int = 128,
        **kwargs,
    ):
        self._actor_hidden = actor_hidden
        self._critic_hidden = critic_hidden
        # Total obs dim = OBS_DIM + PRIV_DIM
        self._obs_dim = OBS_DIM
        self._priv_dim = int(observation_space.shape[0]) - OBS_DIM

        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            net_arch=net_arch or [],
            activation_fn=activation_fn,
            features_extractor_class=FlattenExtractor,
            **kwargs,
        )

    def _build_mlp_extractor(self) -> None:
        self.actor_net  = ActorNet(self._obs_dim,  self._actor_hidden)
        self.critic_net = CriticNet(self._obs_dim, self._priv_dim, self._critic_hidden)
        self.mlp_extractor = self.actor_net  # SB3 compat

    def _build(self, lr_schedule: Schedule) -> None:
        self._build_mlp_extractor()
        action_dim = int(np.prod(self.action_space.shape))

        self.action_net = nn.Linear(self._actor_hidden, action_dim)
        self.value_net  = nn.Linear(self._critic_hidden, 1)
        self.log_std    = nn.Parameter(torch.zeros(action_dim), requires_grad=True)

        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )

    def _get_latent(self, obs: torch.Tensor):
        actor_obs = obs[:, :self._obs_dim]
        priv_obs  = obs[:, self._obs_dim:]
        latent_pi = self.actor_net(actor_obs)
        latent_vf = self.critic_net(actor_obs, priv_obs)
        return latent_pi, latent_vf, latent_pi

    def forward(self, obs: torch.Tensor, deterministic: bool = False):
        latent_pi, latent_vf, _ = self._get_latent(obs)
        mean_actions = self.action_net(latent_pi)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return actions, values, log_prob

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        latent_pi, latent_vf, _ = self._get_latent(obs)
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        entropy  = distribution.entropy()
        values   = self.value_net(latent_vf)
        return values, log_prob, entropy

    def predict_values(self, obs: torch.Tensor) -> torch.Tensor:
        _, latent_vf, _ = self._get_latent(obs)
        return self.value_net(latent_vf)

    def _get_action_dist_from_latent(self, latent_pi: torch.Tensor):
        mean_actions = self.action_net(latent_pi)
        return self.action_dist.proba_distribution(mean_actions, self.log_std)

    def _predict(self, observation: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        # At deployment: only actor obs is available (pad priv with zeros if needed)
        if observation.shape[-1] == self._obs_dim:
            priv_pad = torch.zeros(*observation.shape[:-1], self._priv_dim,
                                   device=observation.device)
            observation = torch.cat([observation, priv_pad], dim=-1)
        actions, _, _ = self.forward(observation, deterministic=deterministic)
        return actions


# ── Environment wrapper to inject privileged state ────────────────────────────

class AsymmetricWrapper:
    """Wraps AIGPRaceAviary to append privileged state to observations.

    The privileged state (PRIV_DIM=20) is extracted from the PyBullet
    simulation state and appended to the standard 50-dim actor obs.
    Total obs = 50 + 20 = 70-dim.

    At deployment, only the first 50-dim are used by the actor.
    """

    def __init__(self, env):
        import gymnasium as gym
        self.env = env
        obs_dim = env.observation_space.shape[0]
        total   = obs_dim + PRIV_DIM
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(total,), dtype=np.float32
        )
        self.action_space = env.action_space

    def _get_privileged(self) -> np.ndarray:
        import pybullet as p
        state = self.env._getDroneStateVector(0)
        pos   = state[0:3]
        vel   = state[10:13]
        quat  = state[3:7]
        omega = state[13:16]

        n   = len(self.env.GATE_POSITIONS)
        g1  = self.env.GATE_POSITIONS[self.env.current_gate_idx][:3]
        g2  = self.env.GATE_POSITIONS[(self.env.current_gate_idx + 1) % n][:3]
        d   = [float(np.linalg.norm(g1 - pos))]

        return np.concatenate([pos, vel, quat, omega, g1, g2, d]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        priv = self._get_privileged()
        return np.concatenate([obs, priv]), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        priv = self._get_privileged()
        return np.concatenate([obs, priv]), reward, terminated, truncated, info

    def __getattr__(self, name):
        return getattr(self.env, name)
