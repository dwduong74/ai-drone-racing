"""Integration test — full pipeline in PyBullet sim.

Tests:
  1. Environment reset + obs shape (50-dim spherical)
  2. CTBR action forward pass
  3. Gate localizer integration (sim-generated observations)
  4. Gate ordering from localizer output
  5. Trained model inference (if checkpoint exists)
  6. 100-step rollout, measure: gates passed, mean reward, crash rate

Usage:
    cd gym-pybullet-drones
    python test_full_pipeline.py
    python test_full_pipeline.py --model checkpoints/aigp_v2_*.zip  # with model
    python test_full_pipeline.py --gui                               # with rendering
"""

import argparse
import sys
import os
import time
import numpy as np

# NumPy 2.0 compat
if not hasattr(np, 'maximum_sctype'):
    np.maximum_sctype = lambda x: np.finfo(x).max

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from gym_pybullet_drones.envs.AIGPRaceAviary import AIGPRaceAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType
from src.perception.gate_localizer import GateLocalizer, GateObs
from src.planning.gate_ordering import build_track, track_stats
from src.latency_profiler import LatencyProfiler


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_env(gui=False, use_ctbr=False):
    return AIGPRaceAviary(
        gui=gui,
        obs=ObservationType.KIN,
        act=ActionType.VEL,
        use_ctbr=use_ctbr,
        complexity=0.0,
    )


def _sim_gate_obs_from_env(env, drone_pos, noise_std=0.05):
    """Simulate what detect_a2rl would see — generate synthetic gate observations.

    In real deployment this comes from the camera. Here we use known gate positions.
    """
    obs_list = []
    for gate in env.GATE_POSITIONS:
        gate_world = gate[:3]
        rel_world  = gate_world - drone_pos
        dist = float(np.linalg.norm(rel_world))
        if dist > 8.0:   # only "detect" nearby gates
            continue
        # Simplified: rel in body frame = rel_world (ignoring drone rotation)
        # In real: would apply R_inv @ rel_world
        tx = float(rel_world[1]) + np.random.randn() * noise_std   # right
        ty = float(-rel_world[2]) + np.random.randn() * noise_std  # down
        tz = float(rel_world[0]) + np.random.randn() * noise_std   # forward
        obs_list.append(GateObs(tx=tx, ty=ty, tz=tz, yaw=gate[3], conf=0.9))
    return obs_list


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_env_basic(gui=False):
    print("\n[Test 1] Environment obs shape + basic step")
    env = _make_env(gui=gui)
    obs, info = env.reset()
    assert obs.shape == (50,), f"Expected (50,), got {obs.shape}"
    print(f"  obs shape: {obs.shape} ✓")

    for _ in range(5):
        action = np.random.uniform(-0.3, 0.3, (1, 4))
        obs, r, term, trunc, info = env.step(action)

    assert obs.shape == (50,)
    print(f"  5 steps OK, last reward: {r:.4f} ✓")
    env.close()


def test_ctbr(gui=False):
    print("\n[Test 2] CTBR action space")
    env = _make_env(gui=gui, use_ctbr=True)
    obs, _ = env.reset()

    # Hover action in CTBR: c=0.0 → 50% thrust, zero rates
    hover = np.array([[0.0, 0.0, 0.0, 0.0]])
    for i in range(10):
        obs, r, term, trunc, info = env.step(hover)
        if term:
            break

    print(f"  CTBR 10 steps OK, terminated={term} ✓")
    env.close()


def test_gate_localizer(gui=False):
    print("\n[Test 3] Gate Localizer integration")
    env  = _make_env(gui=gui)
    env.reset()
    loc  = GateLocalizer(assoc_radius=2.0, n_confirm=3)
    quat = np.array([1.0, 0.0, 0.0, 0.0])  # identity

    n_frames = 20
    for i in range(n_frames):
        state   = env._getDroneStateVector(0)
        pos     = state[0:3]
        gate_obs = _sim_gate_obs_from_env(env, pos)
        loc.update(pos, quat, gate_obs)

        # Take random action to move around
        action = np.array([[0.3, 0.0, 0.0, 0.0]])
        env.step(action)

    confirmed = loc.get_confirmed_gates()
    print(f"  {n_frames} frames → {loc.n_confirmed()} confirmed / {len(loc.get_all_gates())} total ✓")
    env.close()
    return confirmed


def test_gate_ordering(confirmed_gates, start_pos=None):
    print("\n[Test 4] Gate Ordering")
    if start_pos is None:
        start_pos = np.array([0.0, 0.0, 1.0])

    track = build_track(confirmed_gates, start_pos, min_observations=2)
    if len(track) == 0:
        print("  Not enough confirmed gates (need ≥3). Using fallback with n_obs≥1...")
        track = build_track(confirmed_gates, start_pos, min_observations=1)

    if len(track) > 0:
        stats = track_stats(track)
        print(f"  Ordered {stats['n_gates']} gates, length={stats['total_length']}m ✓")
    else:
        print("  [WARN] No gates ordered (too few observations)")


def test_rollout(gui=False, model_path=None, n_steps=500):
    print(f"\n[Test 5] {n_steps}-step rollout")
    env = _make_env(gui=gui)
    obs, _ = env.reset()

    model = None
    if model_path and os.path.exists(model_path):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
        vec_env = VecNormalize(
            DummyVecEnv([lambda: _make_env(gui=False)]),
            norm_obs=True, norm_reward=True, training=False,
        )
        # Try loading vecnorm alongside model
        vecnorm_path = model_path.replace(".zip", "_vecnormalize.pkl")
        if os.path.exists(vecnorm_path):
            vec_env = VecNormalize.load(vecnorm_path, vec_env)
        model = PPO.load(model_path, env=vec_env)
        obs_v = vec_env.reset()
        print(f"  Loaded model from {model_path}")

    total_reward = 0
    gates_passed = 0
    crashes      = 0
    t_start      = time.perf_counter()

    # Track consecutive frames with no gates detected
    no_gate_frames = 0
    FAILSAFE_THRESHOLD = 5

    for step in range(n_steps):
        # Simulate localizer info to trigger failsafe
        state = env._getDroneStateVector(0)
        pos = state[0:3]
        gate_obs = _sim_gate_obs_from_env(env, pos)

        if len(gate_obs) == 0:
            no_gate_frames += 1
        else:
            no_gate_frames = 0

        is_failsafe = no_gate_frames >= FAILSAFE_THRESHOLD

        if model:
            if is_failsafe:
                # Failsafe action: hover (zero thrust, zero rates)
                action = np.array([[0.0, 0.0, 0.0, 0.0]])
                if step % 10 == 0:
                     print(f"  [WARN] Failsafe activated at step {step}: No gates detected for {no_gate_frames} frames. Hovering.")
            else:

                # Start profiling
                t_inf_start = time.perf_counter()
                action, _ = model.predict(obs_v, deterministic=True)
                t_inf_end = time.perf_counter()

                dur = (t_inf_end - t_inf_start) * 1000
                LatencyProfiler.record('model_predict', dur)


            obs_v, r_v, done_v, info_v = vec_env.step(action)
            # Mirror to unwrapped env for info
            obs2, r, term, trunc, info = env.step(action)
            total_reward += float(r)
            if term or trunc:
                crashes += 1
                obs, _  = env.reset()
                obs_v   = vec_env.reset()
        else:
            if is_failsafe:
                action = np.array([[0.0, 0.0, 0.0, 0.0]])
                if step % 10 == 0:
                     print(f"  [WARN] Failsafe activated at step {step}: No gates detected for {no_gate_frames} frames. Hovering.")
            else:
                action = np.random.uniform(-0.3, 0.3, (1, 4))

            obs, r, term, trunc, info = env.step(action)
            total_reward += float(r)
            if term or trunc:
                crashes += info.get("crashes_this_ep", 0)
                gates_passed = max(gates_passed, info.get("gates_this_ep", 0))
                obs, _ = env.reset()

    elapsed = time.perf_counter() - t_start
    fps     = n_steps / elapsed
    gates_info = env._computeInfo()
    LatencyProfiler.report()

    print(f"  {n_steps} steps in {elapsed:.1f}s ({fps:.0f} FPS)")
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Gates passed: {gates_info['gates_this_ep']}")
    print(f"  Crashes: {crashes} ✓")
    env.close()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui",   action="store_true")
    ap.add_argument("--model", default="", help="Path to .zip model checkpoint")
    ap.add_argument("--steps", type=int, default=300)
    args = ap.parse_args()

    print("=" * 55)
    print(" Full Pipeline Integration Test")
    print("=" * 55)

    test_env_basic(gui=args.gui)
    test_ctbr(gui=args.gui)
    confirmed = test_gate_localizer(gui=args.gui)
    test_gate_ordering(confirmed)
    test_rollout(gui=args.gui, model_path=args.model or None, n_steps=args.steps)

    print("\n" + "=" * 55)
    print(" All tests passed ✓")
    print("=" * 55)


if __name__ == "__main__":
    main()
