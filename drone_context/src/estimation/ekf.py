"""
Extended Kalman Filter — 16-dimensional state for drone racing.

State vector x (16-dim):
  [0:3]   position        p       (world frame, metres)
  [3:6]   velocity        v       (world frame, m/s)
  [6:10]  orientation     q       (quaternion, world→body, wxyz)
  [10:13] accel bias      ba      (body frame, m/s²)
  [13:16] gyro bias       bg      (body frame, rad/s)

Prediction: IMU pre-integration (Euler, runs at IMU rate)
Update:     PnP pose measurements from gate detection

IMU saturation detection and model-based fallback are in imu_handler.py.
"""

from __future__ import annotations

import numpy as np
from numba import njit


# ── Quaternion utilities (numba-compiled) ─────────────────────────────────────

@njit(cache=True)
def quat_mult(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Hamilton product q ⊗ r, both wxyz convention."""
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array([
        w0*w1 - x0*x1 - y0*y1 - z0*z1,
        w0*x1 + x0*w1 + y0*z1 - z0*y1,
        w0*y1 - x0*z1 + y0*w1 + z0*x1,
        w0*z1 + x0*y1 - y0*x1 + z0*w1,
    ])


@njit(cache=True)
def quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


@njit(cache=True)
def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Quaternion (wxyz) → 3×3 rotation matrix R_body_to_world."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - w*z),   2*(x*z + w*y)],
        [  2*(x*y + w*z), 1 - 2*(x*x + z*z),   2*(y*z - w*x)],
        [  2*(x*z - w*y),     2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


@njit(cache=True)
def quat_normalize(q: np.ndarray) -> np.ndarray:
    return q / (np.sqrt(q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2) + 1e-12)


@njit(cache=True)
def omega_to_quat_dot(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Quaternion kinematics: q_dot = 0.5 * Omega(omega) * q."""
    wx, wy, wz = omega
    Omega = np.array([
        [ 0,  -wx, -wy, -wz],
        [wx,    0,  wz, -wy],
        [wy,  -wz,   0,  wx],
        [wz,   wy, -wx,   0],
    ])
    return 0.5 * (Omega @ q)


# ── EKF prediction step (Euler integration) ──────────────────────────────────

GRAVITY = np.array([0.0, 0.0, -9.81])


@njit(cache=True)
def ekf_predict(
    x: np.ndarray,   # (16,) state
    P: np.ndarray,   # (16, 16) covariance
    accel_meas: np.ndarray,  # (3,) body-frame acceleration (m/s²)
    gyro_meas: np.ndarray,   # (3,) body-frame angular rate (rad/s)
    dt: float,
    Q: np.ndarray,   # (16, 16) process noise
) -> tuple[np.ndarray, np.ndarray]:
    """
    Euler integration of IMU measurements.
    Returns updated (x, P).
    """
    p  = x[0:3]
    v  = x[3:6]
    q  = x[6:10]
    ba = x[10:13]
    bg = x[13:16]

    # Correct IMU readings for bias
    acc_b  = accel_meas - ba   # body frame
    gyro_b = gyro_meas  - bg

    R = quat_to_rot(q)         # body → world

    # Specific force in world frame, remove gravity
    acc_w = R @ acc_b + GRAVITY

    # Integrate
    p_new = p + v * dt
    v_new = v + acc_w * dt
    q_new = quat_normalize(q + omega_to_quat_dot(q, gyro_b) * dt)

    x_new = x.copy()
    x_new[0:3]  = p_new
    x_new[3:6]  = v_new
    x_new[6:10] = q_new

    # Jacobian F (linearised around current state) — simplified
    F = np.eye(16)
    # dp/dv
    F[0, 3] = dt; F[1, 4] = dt; F[2, 5] = dt
    # dv/dq (first-order, small angle)
    Sacc = _skew(acc_b)
    dR_dq = dt * (R @ Sacc)   # rough approximation
    F[3:6, 6:9]  = dR_dq[:, :3]   # partial w.r.t. quaternion vector part
    F[3:6, 10:13] = -R * dt
    # dq/dbg
    F[6:10, 13:16] = -0.5 * dt * _Omega_mat(np.zeros(3))[:4, :3]

    P_new = F @ P @ F.T + Q

    return x_new, P_new


@njit(cache=True)
def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [    0, -v[2],  v[1]],
        [ v[2],     0, -v[0]],
        [-v[1],  v[0],     0],
    ])


@njit(cache=True)
def _Omega_mat(omega: np.ndarray) -> np.ndarray:
    wx, wy, wz = omega
    return np.array([
        [  0, -wx, -wy, -wz],
        [ wx,   0,  wz, -wy],
        [ wy, -wz,   0,  wx],
        [ wz,  wy, -wx,   0],
    ])


# ── EKF update step ───────────────────────────────────────────────────────────

def ekf_update_position(
    x: np.ndarray,
    P: np.ndarray,
    meas_pos: np.ndarray,    # (3,) position from PnP
    R_pos: np.ndarray,       # (3, 3) measurement noise
    outlier_k: float = 16.0,
    n_corners: int = 4,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Position-only update from PnP.
    Applies Mahalanobis-distance gate (outlier rejection).
    Returns (x_updated, P_updated, accepted).
    """
    H = np.zeros((3, 16))
    H[:3, :3] = np.eye(3)

    innov = meas_pos - x[:3]
    S = H @ P @ H.T + R_pos
    S_inv = np.linalg.inv(S)

    # Mahalanobis gate
    maha = float(innov @ S_inv @ innov)
    threshold = outlier_k * n_corners**2 * np.trace(P[:3, :3])
    if maha > threshold:
        return x, P, False

    K = P @ H.T @ S_inv
    x_new = x + K @ innov
    x_new[6:10] = quat_normalize(x_new[6:10])
    P_new = (np.eye(16) - K @ H) @ P
    return x_new, P_new, True


def ekf_update_pose(
    x: np.ndarray,
    P: np.ndarray,
    meas_pos: np.ndarray,    # (3,)
    meas_quat: np.ndarray,   # (4,) wxyz
    R_pos: np.ndarray,       # (3, 3)
    R_quat: np.ndarray,      # (4, 4)
    outlier_k: float = 16.0,
    n_corners: int = 4,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Full 7-DOF pose update (position + orientation)."""
    H = np.zeros((7, 16))
    H[:3,  :3]  = np.eye(3)
    H[3:7, 6:10] = np.eye(4)

    meas = np.concatenate([meas_pos, meas_quat])
    pred = np.concatenate([x[:3], x[6:10]])
    innov = meas - pred
    # Ensure quaternion innov is in short arc
    if innov[3] < 0:
        innov[3:7] = -innov[3:7]

    R_full = np.block([[R_pos, np.zeros((3, 4))], [np.zeros((4, 3)), R_quat]])
    S = H @ P @ H.T + R_full
    S_inv = np.linalg.inv(S)

    maha = float(innov @ S_inv @ innov)
    threshold = outlier_k * n_corners**2 * np.trace(P[:3, :3])
    if maha > threshold:
        return x, P, False

    K = P @ H.T @ S_inv
    x_new = x + K @ innov
    x_new[6:10] = quat_normalize(x_new[6:10])
    P_new = (np.eye(16) - K @ H) @ P
    return x_new, P_new, True


# ── Noise covariances ─────────────────────────────────────────────────────────

def build_process_noise(
    dt: float,
    accel_noise: float = 0.1,
    gyro_noise: float = 0.01,
    accel_bias_noise: float = 1e-4,
    gyro_bias_noise: float = 1e-5,
) -> np.ndarray:
    Q = np.zeros((16, 16))
    Q[3:6, 3:6]   = np.eye(3) * (accel_noise * dt) ** 2
    Q[6:10, 6:10] = np.eye(4) * (gyro_noise * dt) ** 2
    Q[10:13, 10:13] = np.eye(3) * accel_bias_noise ** 2
    Q[13:16, 13:16] = np.eye(3) * gyro_bias_noise ** 2
    return Q


def build_measurement_noise_pos(
    gate_dist: float,
    n_corners: int,
    n_gates: int,
    pos_base: float = 0.02,
) -> np.ndarray:
    """Distance- and corner-count-dependent position noise (MonoRace formula)."""
    sigma2 = pos_base * gate_dist**2 / (max(n_corners, 1)**2 * max(n_gates, 1))
    return np.eye(3) * sigma2


def build_measurement_noise_quat(
    gate_dist: float,
    n_corners: int,
    n_gates: int,
    quat_base: float = 0.01,
) -> np.ndarray:
    sigma2 = quat_base * gate_dist**2 / (max(n_corners, 1)**2 * max(n_gates, 1))
    return np.eye(4) * sigma2


# ── EKF wrapper class ─────────────────────────────────────────────────────────

class DroneEKF:
    """
    Stateful EKF wrapper.  Call predict() at IMU rate, update() when a
    PnP measurement is available.
    """

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.x = np.zeros(16)
        self.x[6] = 1.0    # quaternion w=1 (identity)
        self.P = np.eye(16) * 0.1
        self.P[6:10, 6:10] = np.eye(4) * 0.01

        self._pos_base  = cfg.get("pos_noise_base",  0.02)
        self._quat_base = cfg.get("quat_noise_base", 0.01)
        self._outlier_k = cfg.get("outlier_k",       16.0)

        self.last_accel  = np.zeros(3)
        self.last_gyro   = np.zeros(3)

    # -- warm-up ---------------------------------------------------------

    def reset(self, pos: np.ndarray | None = None, q: np.ndarray | None = None):
        self.x = np.zeros(16)
        self.x[6] = 1.0
        if pos is not None:
            self.x[:3] = pos
        if q is not None:
            self.x[6:10] = q
        self.P = np.eye(16) * 0.1
        self.P[6:10, 6:10] = np.eye(4) * 0.01

    # -- main API --------------------------------------------------------

    def predict(self, accel: np.ndarray, gyro: np.ndarray, dt: float):
        Q = build_process_noise(dt)
        self.x, self.P = ekf_predict(self.x, self.P, accel, gyro, dt, Q)
        self.last_accel = accel
        self.last_gyro  = gyro

    def update(
        self,
        meas_pos: np.ndarray,
        gate_dist: float,
        n_corners: int,
        n_gates: int = 1,
        meas_quat: np.ndarray | None = None,
    ) -> bool:
        R_pos = build_measurement_noise_pos(
            gate_dist, n_corners, n_gates, self._pos_base
        )
        if meas_quat is not None:
            R_q = build_measurement_noise_quat(
                gate_dist, n_corners, n_gates, self._quat_base
            )
            self.x, self.P, accepted = ekf_update_pose(
                self.x, self.P, meas_pos, meas_quat,
                R_pos, R_q, self._outlier_k, n_corners,
            )
        else:
            self.x, self.P, accepted = ekf_update_position(
                self.x, self.P, meas_pos, R_pos, self._outlier_k, n_corners,
            )
        return accepted

    # -- state accessors -------------------------------------------------

    @property
    def position(self) -> np.ndarray:
        return self.x[0:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:6].copy()

    @property
    def quaternion(self) -> np.ndarray:
        return self.x[6:10].copy()

    @property
    def rotation_matrix(self) -> np.ndarray:
        return quat_to_rot(self.x[6:10])

    @property
    def pos_std(self) -> np.ndarray:
        return np.sqrt(np.diag(self.P[0:3, 0:3]))

    def forward_propagate(
        self, imu_buffer: list[tuple[np.ndarray, np.ndarray, float]]
    ) -> np.ndarray:
        """
        Replay buffered IMU samples on top of current state to
        compensate camera latency.  Returns predicted position.
        """
        x = self.x.copy()
        P = self.P.copy()
        Q = build_process_noise(0.001)
        for accel, gyro, dt in imu_buffer:
            x, P = ekf_predict(x, P, accel, gyro, dt, Q)
        return x[:3]
