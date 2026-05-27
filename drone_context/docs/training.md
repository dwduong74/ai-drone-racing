# Training Guide — v2

**Files:**
- `gym-pybullet-drones/train_aigp.py` — main training script
- `gym-pybullet-drones/gym_pybullet_drones/envs/AIGPRaceAviary.py` — environment
- `src/control/asym_policy.py` — asymmetric actor-critic (optional)

---

## Quick Start

```bash
cd /home/dwduong74/drone_context/gym-pybullet-drones
python train_aigp.py
```

Training auto-resumes from the latest checkpoint in `./checkpoints/`.

---

## Hyperparameters

| Parameter | Value | Source |
|-----------|-------|--------|
| Algorithm | PPO | IROS21, MonoRace |
| `num_envs` | 12 | IROS21 uses 100; limited by RAM |
| `n_steps` | 4096 | 2× from v1 for better gradient estimates |
| `batch_size` | 1024 | 2× from v1 |
| `n_epochs` | 10 | standard PPO |
| `gamma` | 0.99 | standard |
| `gae_lambda` | 0.95 | standard |
| `ent_coef` | 0.005 | slightly higher for exploration |
| `clip_range` | 0.2 | standard PPO |
| `lr` | 3×10⁻⁴ → 1×10⁻⁶ | linear schedule |
| Network | `pi=[64,64,64]` `vf=[128,128,128]` | MonoRace / IROS21 |
| Activation | ReLU | racing tasks (papers consensus) |
| `total_timesteps` | 30M | expected convergence level 2+ |

---

## Flags in `train()` function

```python
num_envs  = 12      # parallel environments
use_ctbr  = False   # True → CTBR action (sim-to-real ready)
use_asym  = False   # True → asymmetric critic (needs more RAM, +10% sample eff.)
```

### Enable CTBR (recommended for competition deployment)
```python
use_ctbr = True
```
Switches action space to [c, ωx, ωy, ωz] — bypasses inner PID loop.  
Requires retraining from scratch (different dynamics).

### Enable Asymmetric Critic (optional, higher sample efficiency)
```python
use_asym = True
```
Critic receives full simulation state (70-dim) while actor only sees standard obs (50-dim).  
At deployment, actor is extracted — same inference as standard policy.  
RAM requirement: ~2× standard due to larger critic network.

---

## What to Expect

| Steps | Expected behaviour |
|-------|-------------------|
| 0–2M | Drone learns to stay airborne, some gate proximity |
| 2–8M | First consistent gate passings on Level 0 (fixed AIGP track) |
| 8–15M | Curriculum advances to Level 1 (random 6-gate) |
| 15–25M | Level 2 (random 8-gate with height) |
| 25–30M | Level 3 (random 10-gate full complexity) |

**Monitor with TensorBoard:**
```bash
tensorboard --logdir ./tb_logs/
```

Key metrics to watch:
- `rollout/ep_rew_mean` — should increase monotonically
- `train/crash_ratio` — should stay 0.25–0.75 (curriculum working)
- `train/mean_gates` — should increase with level

---

## Checkpoint Structure

```
checkpoints/
  aigp_v2_2000000_steps.zip           # model weights
  aigp_v2_2000000_steps_vecnormalize.pkl  # obs/reward normalizer
  vecnormalize_final.pkl               # final normalizer

logs/
  best_model/best_model.zip           # best eval performance
```

Auto-resume finds latest `*.zip` in `checkpoints/` by step number.

---

## Architecture Diagram

```
Observation (50-dim spherical)
    │
    ▼
┌──────────────┐
│  Actor MLP   │  3 × [Linear(64) → ReLU]
│  3 × 64 ReLU │
└──────┬───────┘
       │
       ▼
  Action (4-dim CTBR)
  [c, ωx, ωy, ωz] → inner loop → RPM

── Training only ──────────────────────
Observation + Privileged (70-dim)  [use_asym=True]
    │
    ▼
┌──────────────┐
│  Critic MLP  │  3 × [Linear(128) → ReLU]
│  3 × 128 ReLU│
└──────┬───────┘
       │
       ▼
  Value estimate V(s)
```

---

## Deploy Trained Model

```python
import numpy as np
if not hasattr(np, 'maximum_sctype'):
    np.maximum_sctype = lambda x: np.finfo(x).max
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from gym_pybullet_drones.envs.AIGPRaceAviary import AIGPRaceAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType

env = DummyVecEnv([lambda: AIGPRaceAviary(gui=True, obs=ObservationType.KIN,
                                           act=ActionType.VEL, use_ctbr=False)])
env = VecNormalize.load("checkpoints/vecnormalize_final.pkl", env)
env.training = False

model = PPO.load("logs/best_model/best_model.zip", env=env)
obs = env.reset()
for _ in range(10000):
    action, _ = model.predict(obs, deterministic=True)
    obs, _, done, _ = env.step(action)
    if done[0]: obs = env.reset()
```
