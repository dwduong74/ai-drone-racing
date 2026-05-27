"""
DroneRacingEnv: Gymnasium environment for PPO training.

Track: sequence of gates (world positions + headings).
Observation: 24-dim vector matching G&CNet input spec.
Action: 4 motor commands [0, 1].
Episode terminates on crash or track completion.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.simulation.drone_model import QuadrotorModel, DroneParams
from src.control.reward import RewardFunction, RewardWeights, reward_balanced


# ── Gate geometry helpers ─────────────────────────────────────────────────────

def _make_track(n_gates: int = 11, rng=None) -> list[dict]:
    """Generate a simple oval-ish track of n_gates square gates."""
    if rng is None:
        rng = np.random.default_rng(0)
    gates = []
    for i in range(n_gates):
        angle = 2 * np.pi * i / n_gates
        r = 12.0
        x = r * np.cos(angle)
        y = r * np.sin(angle)
        z = -1.5 + rng.uniform(-0.3, 0.3)   # NED: -z = up
        yaw = angle + np.pi / 2              # gate faces tangent direction
        gates.append(dict(pos=np.array([x, y, z]), yaw=yaw))
    return gates


def _gate_frame_pose(drone_pos, drone_vel, gate_pos, gate_yaw):
    """
    Returns drone position and velocity expressed in the gate's local frame.
    Gate frame: x-axis points through the gate, z-axis up.
    """
    c, s = np.cos(-gate_yaw), np.sin(-gate_yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    rel_pos = R @ (drone_pos - gate_pos)
    rel_vel = R @ drone_vel
    return rel_pos, rel_vel


def _passed_gate(prev_pos, curr_pos, gate_pos, gate_yaw, gate_size):
    """
    Returns True if the drone crossed through the gate opening between
    prev_pos and curr_pos.
    """
    gp, _ = _gate_frame_pose(prev_pos, np.zeros(3), gate_pos, gate_yaw)
    gc, _ = _gate_frame_pose(curr_pos, np.zeros(3), gate_pos, gate_yaw)
    # Crossed the plane (x changes sign) and within opening
    if gp[0] * gc[0] < 0:
        half = gate_size / 2
        if abs(gc[1]) < half and abs(gc[2]) < half:
            return True
    return False


def _crashed_gate(curr_pos, gate_pos, gate_yaw, gate_size, thickness=0.1):
    """True if drone intersects the gate frame (outside opening)."""
    gc, _ = _gate_frame_pose(curr_pos, np.zeros(3), gate_pos, gate_yaw)
    in_plane = abs(gc[0]) < thickness
    if not in_plane:
        return False
    half = gate_size / 2
    # outside the opening → hit the frame
    outside_y = abs(gc[1]) > half
    outside_z = abs(gc[2]) > half
    near_frame = abs(gc[1]) < half + 0.15 and abs(gc[2]) < half + 0.15
    return near_frame and (outside_y or outside_z)


def _camera_angle_to_gate(drone_q, gate_pos, drone_pos) -> float:
    """Angle (rad) between drone forward axis and direction to next gate."""
    w, x, y, z = drone_q
    # Forward vector of drone in world frame (body x-axis)
    fwd = np.array([
        1 - 2*(y*y + z*z),
        2*(x*y + w*z),
        2*(x*z - w*y),
    ])
    to_gate = gate_pos - drone_pos
    norm = np.linalg.norm(to_gate)
    if norm < 1e-6:
        return 0.0
    cos_a = np.clip(np.dot(fwd, to_gate / norm), -1, 1)
    return float(np.arccos(cos_a))


# ── Environment ───────────────────────────────────────────────────────────────

class DroneRacingEnv(gym.Env):
    """
    Gymnasium environment for PPO training of G&CNet.

    Observation space: Box(24,) float32
    Action space:      Box(4,)  float32 in [0, 1]
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        n_gates: int = 11,
        n_laps: int = 2,
        dt: float = 0.01,
        ctrl_hz: int = 50,      # simulation steps per control step
        domain_rand_frac: float = 0.25,
        reward_fn: RewardFunction | None = None,
        drone_params: DroneParams | None = None,
        max_steps: int = 3000,
        seed: int | None = None,
    ):
        super().__init__()
        self.n_gates   = n_gates
        self.n_laps    = n_laps
        self.dt        = dt
        self.ctrl_hz   = ctrl_hz
        self.dom_rand  = domain_rand_frac
        self.max_steps = max_steps
        self.reward_fn = reward_fn or reward_balanced()
        self.drone     = QuadrotorModel(drone_params)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(4,), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)
        self._track: list[dict] = []
        self._gate_idx = 0
        self._laps_done = 0
        self._step_count = 0
        self._prev_motor_cmd = np.full(4, 0.5, dtype=np.float32)

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._track = _make_track(self.n_gates, self._rng)
        self._gate_idx  = 0
        self._laps_done = 0
        self._step_count = 0

        # Initialise drone near gate 0 with some noise
        g0 = self._track[0]
        init_pos = g0["pos"] + self._rng.uniform(-0.5, 0.5, 3)
        init_pos[2] = g0["pos"][2]   # same height
        self.drone.reset(
            pos=init_pos,
            domain_rand_frac=self.dom_rand,
            rng=self._rng,
        )
        self._prev_motor_cmd = np.full(4, 0.5, dtype=np.float32)
        return self._obs(), {}

    def step(self, action: np.ndarray):
        action = np.clip(action, 0.0, 1.0).astype(np.float64)
        prev_pos = self.drone.pos.copy()

        # Sub-step simulation
        for _ in range(self.ctrl_hz):
            self.drone.step(action, self.dt / self.ctrl_hz)

        self._step_count += 1
        curr_pos = self.drone.pos.copy()

        gate     = self._track[self._gate_idx]
        gate_pos = gate["pos"]
        gate_yaw = gate["yaw"]
        next_gate = self._track[(self._gate_idx + 1) % self.n_gates]

        # Check gate passage
        passed = _passed_gate(prev_pos, curr_pos, gate_pos, gate_yaw, self.drone.p.gate_size)
        if passed:
            self._gate_idx += 1
            if self._gate_idx >= self.n_gates:
                self._gate_idx = 0
                self._laps_done += 1

        # Crash detection
        crashed = self._check_crash(curr_pos, gate_pos, gate_yaw)

        cam_angle = _camera_angle_to_gate(
            self.drone.q, gate_pos, curr_pos
        )
        reward, info = self.reward_fn(
            pos_prev=prev_pos,
            pos_curr=curr_pos,
            gate_pos=gate_pos,
            next_gate_pos=next_gate["pos"],
            angular_vel=self.drone.omega,
            motor_cmds=action.astype(np.float32),
            motor_prev=self._prev_motor_cmd,
            gate_passed=passed,
            crashed=crashed,
            camera_angle_to_gate=cam_angle,
            dt=self.dt,
        )
        self._prev_motor_cmd = action.astype(np.float32)

        done = crashed or (self._laps_done >= self.n_laps)
        truncated = self._step_count >= self.max_steps

        info["gate_idx"]   = self._gate_idx
        info["laps_done"]  = self._laps_done
        info["speed_mps"]  = float(np.linalg.norm(self.drone.vel))

        return self._obs(), reward, done, truncated, info

    # ── Observation ───────────────────────────────────────────────────────────

    def _obs(self) -> np.ndarray:
        gate     = self._track[self._gate_idx]
        next_idx = (self._gate_idx + 1) % self.n_gates
        next_g   = self._track[next_idx]

        pos_gate, vel_gate = _gate_frame_pose(
            self.drone.pos, self.drone.vel,
            gate["pos"], gate["yaw"],
        )
        euler = _quat_to_euler(self.drone.q)
        motors_norm = (self.drone.motors - self.drone.p.omega_min) / (
            self.drone.p.omega_max - self.drone.p.omega_min + 1e-6
        )
        next_rel_pos, _ = _gate_frame_pose(
            self.drone.pos, self.drone.vel,
            next_g["pos"], next_g["yaw"],
        )
        next_rel_yaw = np.array([next_g["yaw"] - gate["yaw"]])

        obs = np.concatenate([
            pos_gate,          # 3
            vel_gate,          # 3
            euler,             # 3
            self.drone.omega,  # 3
            motors_norm,       # 4
            next_rel_pos,      # 3
            next_rel_yaw,      # 1
        ]).astype(np.float32)
        return obs

    # ── Crash ─────────────────────────────────────────────────────────────────

    def _check_crash(self, pos, gate_pos, gate_yaw) -> bool:
        # Ground collision (NED: z_ground ≈ -0.1 m, i.e. pos[2] > -0.1)
        if self.drone.pos[2] > -0.1 and np.linalg.norm(self.drone.vel) > 0.5:
            return True
        # Gate frame collision
        if _crashed_gate(pos, gate_pos, gate_yaw, self.drone.p.gate_size):
            return True
        # Angular velocity runaway
        if np.linalg.norm(self.drone.omega) > 30.0:
            return True
        return False


def _quat_to_euler(q: np.ndarray) -> np.ndarray:
    """wxyz quaternion → (roll, pitch, yaw) in radians."""
    w, x, y, z = q
    roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1, 1))
    yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw], dtype=np.float64)
