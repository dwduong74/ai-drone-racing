"""
Quadcopter dynamics model with aerodynamic effects relevant at racing speeds.

Equations match MonoRace supplementary material:
  - Body-frame drag proportional to motor speed × velocity (momentum drag)
  - Quadratic drag at high lateral speeds
  - Thrust reduction from blade-angle-of-attack and advance ratio
  - Gyroscopic coupling from propeller inertia
  - Motor first-order response with nonlinear torque curve

All computations in body frame (NED convention):
  x: forward, y: right, z: down
Gravity: [0, 0, +g] in NED (z down means gravity is positive z).

Domain randomisation: randomise every coefficient ±rand_frac at reset.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from dataclasses import dataclass, field


# ── Parameters dataclass ──────────────────────────────────────────────────────

@dataclass
class DroneParams:
    mass: float      = 0.966    # kg
    Ixx:  float      = 0.0015
    Iyy:  float      = 0.0015
    Izz:  float      = 0.0026
    Jprop: float     = 2e-5     # single propeller rotational inertia

    # Aerodynamic coefficients
    k_thrust: float  = 4.5e-8   # T = k_thrust * omega^2
    k_torque: float  = 1.2e-9   # Q = k_torque * omega^2
    k_x:      float  = 1.5e-6   # momentum drag (lateral)
    k_y:      float  = 1.5e-6
    k_x2:     float  = 0.02     # quadratic drag
    k_y2:     float  = 0.02
    k_alpha:  float  = 0.1      # AoA thrust reduction
    k_hor:    float  = 0.05     # advance ratio thrust reduction

    # Motor model
    omega_min: float = 800.0    # rad/s
    omega_max: float = 3000.0
    tau_motor: float = 0.04     # first-order time constant (s)
    k_motor:   float = 0.6      # nonlinearity coefficient

    # Geometry (motor positions, meters from CoM)
    arm: float       = 0.1

    # Collision
    gate_size: float = 1.5      # inner opening (m)


# ── Motor mixing matrix ───────────────────────────────────────────────────────
#   Motors: 0=FL, 1=FR, 2=BR, 3=BL  (X configuration)
#   Spin:   0=CCW, 1=CW, 2=CCW, 3=CW

def _build_mixing(arm: float, kt: float, kq: float) -> np.ndarray:
    s = arm / np.sqrt(2)
    # Each row: [Fz, Mx, My, Mz]
    signs = [1, -1, 1, -1]   # CCW=+torque, CW=-torque
    M = np.array([
        [-kt,   kt*s, -kt*s,  kq * signs[0]],   # FL
        [-kt,  -kt*s, -kt*s, -kq * signs[1]],   # FR
        [-kt,  -kt*s,  kt*s,  kq * signs[2]],   # BR
        [-kt,   kt*s,  kt*s, -kq * signs[3]],   # BL
    ], dtype=np.float64)
    return M.T   # (4, 4): columns = motors


# ── Numba-compiled step ───────────────────────────────────────────────────────

@njit(cache=True, fastmath=True)
def _dynamics_step(
    pos: np.ndarray,     # (3,) world
    vel: np.ndarray,     # (3,) world
    q: np.ndarray,       # (4,) wxyz quaternion world→body
    omega: np.ndarray,   # (3,) body angular rate
    motors: np.ndarray,  # (4,) motor speeds rad/s
    cmd: np.ndarray,     # (4,) command [0,1]
    dt: float,
    # params (passed flat for numba)
    mass: float, Ixx: float, Iyy: float, Izz: float, Jprop: float,
    k_thrust: float, k_torque: float,
    k_x: float, k_y: float, k_x2: float, k_y2: float,
    k_alpha: float, k_hor: float,
    omega_min: float, omega_max: float, tau_motor: float, k_m: float,
    arm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (pos, vel, q, omega, motors) after one Euler step.
    """
    GRAVITY = 9.81

    # ── Motor response ────────────────────────────────────────────────────────
    omega_range = omega_max - omega_min
    omega_cmd = omega_min + omega_range * np.sqrt(
        k_m * cmd ** 2 + (1 - k_m) * cmd
    )
    motors_new = motors + (omega_cmd - motors) * (dt / tau_motor)

    sum_omega = motors_new[0] - motors_new[1] + motors_new[2] - motors_new[3]
    sum_omega2 = np.sum(motors_new ** 2)

    # ── Rotation matrix (body → world) ────────────────────────────────────────
    w, x, y, z = q
    R = np.array([
        [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
        [  2*(x*y+w*z), 1-2*(x*x+z*z),   2*(y*z-w*x)],
        [  2*(x*z-w*y),   2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])

    # ── Body-frame velocity ───────────────────────────────────────────────────
    vel_body = R.T @ vel

    # Advance ratio and AoA (simplified scalar versions)
    v_xy = np.sqrt(vel_body[0]**2 + vel_body[1]**2)
    v_z  = vel_body[2]
    omega_avg = np.mean(motors_new)
    mu    = v_xy / (omega_avg * 0.1 + 1e-6)     # approximate advance ratio
    alpha = np.arctan2(v_z, omega_avg * 0.1 + 1e-6)  # approximate AoA

    # ── Thrust (NED: negative z = up) ────────────────────────────────────────
    thrust_scale = 1.0 + k_alpha * alpha + k_hor * mu
    F_z = -k_thrust * thrust_scale * sum_omega2

    # Momentum drag
    F_x = -k_x * vel_body[0] * np.sum(motors_new) - k_x2 * vel_body[0] * abs(vel_body[0])
    F_y = -k_y * vel_body[1] * np.sum(motors_new) - k_y2 * vel_body[1] * abs(vel_body[1])

    F_body = np.array([F_x, F_y, F_z])

    # ── Moments ───────────────────────────────────────────────────────────────
    s = arm / np.sqrt(2.0)
    Mx = k_thrust * s * (-motors_new[0]**2 + motors_new[1]**2 + motors_new[2]**2 - motors_new[3]**2)
    My = k_thrust * s * ( motors_new[0]**2 + motors_new[1]**2 - motors_new[2]**2 - motors_new[3]**2)
    Mz = k_torque * (-motors_new[0]**2 + motors_new[1]**2 - motors_new[2]**2 + motors_new[3]**2)

    # Gyroscopic coupling
    Mx_gyro = -Jprop * omega[1] * sum_omega
    My_gyro =  Jprop * omega[0] * sum_omega
    M_body = np.array([Mx + Mx_gyro, My + My_gyro, Mz])

    # ── Translational dynamics ────────────────────────────────────────────────
    F_world = R @ F_body
    F_world[2] += mass * GRAVITY   # gravity (NED)
    acc_world = F_world / mass

    vel_new = vel + acc_world * dt
    pos_new = pos + vel * dt

    # ── Rotational dynamics ───────────────────────────────────────────────────
    I = np.array([Ixx, Iyy, Izz])
    omega_dot = (M_body - np.cross(omega, I * omega)) / I
    omega_new = omega + omega_dot * dt

    # Quaternion kinematics
    wx, wy, wz = omega
    Omega = np.array([
        [  0, -wx, -wy, -wz],
        [ wx,   0,  wz, -wy],
        [ wy, -wz,   0,  wx],
        [ wz,  wy, -wx,   0],
    ])
    q_dot = 0.5 * (Omega @ q)
    q_new  = q + q_dot * dt
    q_norm = np.sqrt(q_new[0]**2 + q_new[1]**2 + q_new[2]**2 + q_new[3]**2)
    q_new  = q_new / (q_norm + 1e-12)

    return pos_new, vel_new, q_new, omega_new, motors_new


# ── Domain randomisation ──────────────────────────────────────────────────────

RAND_RANGES = {
    "k_thrust": 0.40, "k_torque": 0.40,
    "k_x": 0.50,  "k_y": 0.50,
    "k_x2": 0.50, "k_y2": 0.50,
    "Ixx": 0.40,  "Iyy": 0.40, "Izz": 0.40,
    "tau_motor": 0.30, "k_motor": 0.15,
    "omega_max": 0.15, "omega_min": 0.15,
    "mass": 0.10,
}


def randomise_params(base: DroneParams, frac: float = 0.25, rng=None) -> DroneParams:
    """Return a new DroneParams with each coefficient perturbed ±frac*range."""
    if rng is None:
        rng = np.random.default_rng()
    p = DroneParams(**base.__dict__)
    for attr, max_frac in RAND_RANGES.items():
        actual_frac = min(frac, max_frac)
        val = getattr(p, attr)
        noise = rng.uniform(-actual_frac, actual_frac)
        setattr(p, attr, val * (1.0 + noise))
    return p


# ── Model class ───────────────────────────────────────────────────────────────

class QuadrotorModel:

    def __init__(self, params: DroneParams | None = None):
        self.nominal = params or DroneParams()
        self.p = DroneParams(**self.nominal.__dict__)
        self.reset()

    def reset(
        self,
        pos: np.ndarray | None = None,
        vel: np.ndarray | None = None,
        q: np.ndarray | None = None,
        domain_rand_frac: float = 0.0,
        rng=None,
    ):
        if domain_rand_frac > 0:
            self.p = randomise_params(self.nominal, domain_rand_frac, rng)
        else:
            self.p = DroneParams(**self.nominal.__dict__)

        self.pos    = np.array([0.0, 0.0, 0.0] if pos is None else pos, dtype=np.float64)
        self.vel    = np.array([0.0, 0.0, 0.0] if vel is None else vel, dtype=np.float64)
        self.q      = np.array([1.0, 0.0, 0.0, 0.0] if q is None else q, dtype=np.float64)
        self.omega  = np.zeros(3)
        hover_rpm   = np.sqrt(self.p.mass * 9.81 / (4 * self.p.k_thrust))
        self.motors = np.full(4, hover_rpm)
        self.prev_cmd = np.full(4, 0.5)

    def step(self, cmd: np.ndarray, dt: float = 0.002):
        """Advance simulation by dt seconds."""
        p = self.p
        self.pos, self.vel, self.q, self.omega, self.motors = _dynamics_step(
            self.pos, self.vel, self.q, self.omega, self.motors,
            np.clip(cmd, 0.0, 1.0), dt,
            p.mass, p.Ixx, p.Iyy, p.Izz, p.Jprop,
            p.k_thrust, p.k_torque,
            p.k_x, p.k_y, p.k_x2, p.k_y2,
            p.k_alpha, p.k_hor,
            p.omega_min, p.omega_max, p.tau_motor, p.k_motor,
            p.arm,
        )
        self.prev_cmd = cmd.copy()

    def predicted_accel_body(self) -> np.ndarray:
        """Model-predicted body-frame acceleration (for IMU saturation detection)."""
        p = self.p
        thrust_total = p.k_thrust * np.sum(self.motors ** 2)
        a_z = -thrust_total / p.mass  # body z (thrust opposes z_body in NED)
        return np.array([0.0, 0.0, a_z])

    def get_state(self) -> dict:
        return dict(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            q=self.q.copy(),
            omega=self.omega.copy(),
            motors=self.motors.copy(),
        )
