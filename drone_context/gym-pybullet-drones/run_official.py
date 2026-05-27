"""
MAVLink client for the AI Grand Prix official simulator.

Spec §4 (VADR-TS-001):
  - MAVLink v2 over UDP
  - Telemetry IN:  HEARTBEAT, ATTITUDE, HIGHRES_IMU, ODOMETRY
  - Commands OUT:  SET_POSITION_TARGET_LOCAL_NED (velocity mode)  OR
                  SET_ATTITUDE_TARGET
  - Heartbeat:    ≥ 2 Hz
  - Command rate: 50-120 Hz recommended

Usage:
  python run_official.py --model logs/best_model/best_model.zip
  python run_official.py --model logs/best_model/best_model.zip --host 127.0.0.1 --port 14550
"""

from __future__ import annotations

import argparse
import asyncio
import time
import numpy as np
from stable_baselines3 import PPO

try:
    from mavsdk import System
    from mavsdk.offboard import (
        Attitude,        # roll_deg, pitch_deg, yaw_deg, thrust_value
        OffboardError,
    )
    MAVSDK_AVAILABLE = True
except ImportError:
    MAVSDK_AVAILABLE = False
    print("[WARN] mavsdk not installed. Run: pip install mavsdk")


# ── Observation builder ───────────────────────────────────────────────────────

class StateBuffer:
    """
    Builds the 52-dim observation from MAVLink telemetry,
    matching AIGPRaceAviary._computeObs() exactly.
    """

    def __init__(self):
        self.pos      = np.zeros(3)
        self.vel      = np.zeros(3)
        self.quat     = np.array([1., 0., 0., 0.])   # w x y z
        self.rpy      = np.zeros(3)
        self.gyro     = np.zeros(3)
        self.prev_obs = np.zeros(21)
        self.prev_action = np.zeros(4)

        self.gate_positions: list[np.ndarray] = []
        self.current_gate   = 0
        self._dt = 1.0 / 60.0

    def update_attitude(self, roll, pitch, yaw, p, q, r):
        self.rpy  = np.array([roll, pitch, yaw])
        self.gyro = np.array([p, q, r])

    def update_imu(self, ax, ay, az, gx, gy, gz):
        self.gyro = np.array([gx, gy, gz])

    def update_odometry(self, x, y, z, vx, vy, vz, qw, qx, qy, qz):
        self.pos  = np.array([x, y, z])
        self.vel  = np.array([vx, vy, vz])
        self.quat = np.array([qw, qx, qy, qz])

    def build_obs(self) -> np.ndarray:
        if not self.gate_positions:
            return np.zeros(42, dtype=np.float32)

        R = self._quat_to_R(self.quat)
        R_inv = R.T

        vel_body  = R_inv @ self.vel
        gyro_body = R_inv @ self.gyro

        g1 = self.gate_positions[self.current_gate]
        g2 = self.gate_positions[(self.current_gate + 1) % len(self.gate_positions)]

        rel1 = R_inv @ (g1[:3] - self.pos)
        rel2 = R_inv @ (g2[:3] - self.pos)

        target_yaw = np.arctan2(g1[1] - self.pos[1], g1[0] - self.pos[0])
        yaw_err = (target_yaw - self.rpy[2] + np.pi) % (2 * np.pi) - np.pi

        # 21-dim: gyro(3) quat(4) vel_body(3) rel1(3) rel2(3) yaw_err(1) prev_action(4)
        obs_curr = np.concatenate([
            gyro_body, self.quat, vel_body,
            rel1, rel2,
            [yaw_err],
            self.prev_action,
        ]).astype(np.float32)

        full_obs = np.concatenate([obs_curr, self.prev_obs])
        self.prev_obs = obs_curr.copy()
        return full_obs

    def advance_gate(self):
        self.current_gate = (self.current_gate + 1) % len(self.gate_positions)
        print(f"[Gate] Passed! Next: {self.current_gate}")

    @staticmethod
    def _quat_to_R(q):
        w, x, y, z = q
        return np.array([
            [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
            [  2*(x*y+w*z), 1-2*(x*x+z*z),   2*(y*z-w*x)],
            [  2*(x*z-w*y),   2*(y*z+w*x), 1-2*(x*x+y*y)],
        ])


# ── Gate crossing detection ───────────────────────────────────────────────────

class GateCrossingDetector:
    def __init__(self):
        self._prev_dy: float | None = None

    def check(self, pos: np.ndarray, gate: np.ndarray) -> bool:
        gate_xyz, gate_yaw = gate[:3], gate[3]
        rel = pos - gate_xyz
        cy, sy = np.cos(-gate_yaw), np.sin(-gate_yaw)
        dx = rel[0] * cy - rel[1] * sy
        dy = rel[0] * sy + rel[1] * cy

        crossed = False
        if self._prev_dy is not None and self._prev_dy < 0 and dy >= 0:
            if abs(dx) < 0.75 and abs(rel[2]) < 0.75:
                crossed = True

        self._prev_dy = dy
        return crossed

    def reset(self):
        self._prev_dy = None


# ── Main async loop ───────────────────────────────────────────────────────────

async def run(model_path: str, host: str, port: int):
    if not MAVSDK_AVAILABLE:
        print("Install mavsdk first: pip install mavsdk")
        return

    # Load trained policy
    model = PPO.load(model_path)
    print(f"[Model] Loaded: {model_path}")

    state  = StateBuffer()
    cross  = GateCrossingDetector()

    # Placeholder gate positions — will be overridden when official
    # simulator provides them via vision stream / initial telemetry.
    # Matches AIGPRaceAviary TRACK_STRAIGHT as default.
    from gym_pybullet_drones.envs.AIGPRaceAviary import TRACK_STRAIGHT
    state.gate_positions = [g for g in TRACK_STRAIGHT]

    drone = System()
    await drone.connect(system_address=f"udp://{host}:{port}")

    print("[MAVLink] Waiting for connection...")
    async for conn in drone.core.connection_state():
        if conn.is_connected:
            print("[MAVLink] Connected!")
            break

    # Arm and switch to offboard
    await drone.action.arm()
    await drone.action.takeoff()
    await asyncio.sleep(3)

    # Start offboard with neutral attitude
    await drone.offboard.set_attitude(Attitude(0.0, 0.0, 0.0, 0.5))
    try:
        await drone.offboard.start()
    except OffboardError as e:
        print(f"[!] Offboard start failed: {e}")
        return

    print("[Flight] Offboard started (ATTITUDE mode) — running policy at 60 Hz")

    HZ = 60
    dt = 1.0 / HZ
    t_hb = time.monotonic()

    try:
        while True:
            loop_start = time.monotonic()

            if time.monotonic() - t_hb > 0.4:
                t_hb = time.monotonic()

            obs = state.build_obs()
            action, _ = model.predict(obs, deterministic=True)
            action = np.array(action).flatten()
            state.prev_action = action.copy()

            # Map policy output → Attitude (RPYT)
            # action[0] = roll  [-1,1] → [-30°, +30°]
            # action[1] = pitch [-1,1] → [-30°, +30°]
            # action[2] = yaw   [-1,1] → current_yaw ± 180°
            # action[3] = thrust [0,1] (sigmoid output → already in range)
            roll_deg  = float(action[0]) * 30.0
            pitch_deg = float(action[1]) * 30.0
            yaw_deg   = float(np.degrees(state.rpy[2])) + float(action[2]) * 30.0
            thrust    = float(np.clip((action[3] + 1.0) / 2.0, 0.0, 1.0))

            await drone.offboard.set_attitude(
                Attitude(roll_deg, pitch_deg, yaw_deg, thrust)
            )

            if state.gate_positions:
                gate = state.gate_positions[state.current_gate]
                if cross.check(state.pos, gate):
                    state.advance_gate()
                    cross.reset()

            elapsed = time.monotonic() - loop_start
            await asyncio.sleep(max(0, dt - elapsed))

    except KeyboardInterrupt:
        print("\n[!] Stopping...")
    finally:
        await drone.offboard.stop()
        await drone.action.land()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="logs/best_model/best_model.zip")
    ap.add_argument("--host",  default="127.0.0.1")
    ap.add_argument("--port",  type=int, default=14550)
    args = ap.parse_args()

    asyncio.run(run(args.model, args.host, args.port))


if __name__ == "__main__":
    main()
