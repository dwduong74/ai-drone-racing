"""Run trained policy with GUI to visually inspect flight."""
import os
import time
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from gym_pybullet_drones.envs.AIGPRaceAviary import AIGPRaceAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType

CHECKPOINT_DIR = "./checkpoints"
LOG_DIR        = "./logs/best_model"
N_EPISODES     = 5


def find_latest():
    """Return (model_path, vecnorm_path or None)."""
    # 1. Prefer best_model
    best = os.path.join(LOG_DIR, "best_model.zip")
    if os.path.exists(best):
        vn = best.replace("best_model.zip", "vecnormalize.pkl")
        return best, vn if os.path.exists(vn) else None

    # 2. Latest checkpoint
    if os.path.exists(CHECKPOINT_DIR):
        zips = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith(".zip")]
        if zips:
            def _steps(name):
                for part in reversed(name.replace(".zip", "").split("_")):
                    if part.isdigit():
                        return int(part)
                return 0
            latest = sorted(zips, key=_steps)[-1]
            model_path   = os.path.join(CHECKPOINT_DIR, latest)
            vecnorm_path = model_path.replace(".zip", "_vecnormalize.pkl")
            return model_path, vecnorm_path if os.path.exists(vecnorm_path) else None

    # 3. Fallback: aigp_drone_model.zip saved by Ctrl+C
    fallback = "./aigp_drone_model.zip"
    if os.path.exists(fallback):
        return fallback, None

    return None, None


model_path, vecnorm_path = find_latest()
if model_path is None:
    print("[!] Không tìm thấy checkpoint. Chạy train_aigp.py trước.")
    exit(1)

print(f"[Model]   {model_path}")
print(f"[VecNorm] {vecnorm_path or 'không có — chạy không normalize'}")

env = DummyVecEnv([lambda: AIGPRaceAviary(
    gui=True, obs=ObservationType.KIN,
    act=ActionType.VEL, complexity=0.0,
)])

if vecnorm_path:
    env = VecNormalize.load(vecnorm_path, env)
    env.training  = False
    env.norm_reward = False

model = PPO.load(model_path, env=env)

for ep in range(N_EPISODES):
    obs = env.reset()
    total_reward, gates, step = 0, 0, 0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        total_reward += reward[0]
        gates = info[0].get("gates_this_ep", 0)
        step += 1
        time.sleep(1 / 60)
        if done[0]:
            break
    print(f"[Ep {ep+1}] steps={step}  gates={gates}  reward={total_reward:.1f}")

env.close()
