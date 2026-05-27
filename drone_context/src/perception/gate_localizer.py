"""Gate Localization Module — camera observations → world frame gate positions.

Pipeline:
  1. detect_a2rl.py outputs PnP pose per gate: (tx, ty, tz) in camera frame
  2. This module transforms to world frame using drone pose (pos + quat)
  3. Kalman Filter fuses repeated observations of the same gate
  4. Returns: List of confirmed gate positions in world frame

Usage:
    localizer = GateLocalizer(gate_size=1.5)
    # On each frame:
    drone_pos, drone_quat = get_pose_from_imu()
    gate_obs = detect_a2rl.detect(frame)   # list of (tx, ty, tz, yaw, conf)
    localizer.update(drone_pos, drone_quat, gate_obs)
    gates_world = localizer.get_confirmed_gates()
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from src.latency_profiler import LatencyProfiler


# ── Data types ─────────────────────────────────────────────────────────────────

@dataclass
class GateObs:
    """Single gate observation in camera frame."""
    tx: float          # x offset from drone (metres, right)
    ty: float          # y offset from drone (metres, down)
    tz: float          # z offset from drone (metres, forward)
    yaw: float         # gate yaw relative to camera (radians)
    conf: float = 1.0  # detection confidence

@dataclass
class GateEstimate:
    """Kalman-filtered gate position in world frame."""
    pos: np.ndarray       # (3,) world frame XYZ
    yaw: float            # gate yaw in world frame
    cov: np.ndarray       # (3,3) position covariance
    n_obs: int = 0        # number of fused observations
    confirmed: bool = False  # True once seen from ≥2 viewpoints


# ── Camera → World transform ───────────────────────────────────────────────────

def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w,x,y,z] to 3×3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
        [  2*(x*y+w*z), 1-2*(x*x+z*z),   2*(y*z-w*x)],
        [  2*(x*z-w*y),   2*(y*z+w*x), 1-2*(x*x+y*y)],
    ])


def camera_to_world(obs: GateObs,
                    drone_pos: np.ndarray,
                    drone_quat: np.ndarray,
                    cam_offset: np.ndarray = np.array([0.0, 0.0, 0.05]),
                    cam_rpy_offset: np.ndarray = np.zeros(3)) -> Tuple[np.ndarray, float]:
    """Transform gate observation from camera frame to world frame.

    Args:
        obs: gate observation (tx, ty, tz in camera frame)
        drone_pos: drone position in world frame (3,)
        drone_quat: drone orientation quaternion (w,x,y,z)
        cam_offset: camera position offset from drone CoM in body frame
        cam_rpy_offset: camera mounting angle offset (roll,pitch,yaw) in rad

    Returns:
        gate_pos_world: (3,) gate centre in world frame
        gate_yaw_world: gate yaw angle in world frame
    """
    # Camera frame convention: x=right, y=down, z=forward
    # Body frame convention: x=forward, y=left, z=up
    # Camera→body rotation (standard FPV mounting, forward-facing):
    # cam_z (forward) → body_x
    # cam_x (right)   → body_y (flipped)
    # cam_y (down)    → body_z (flipped)
    R_cam_to_body = np.array([
        [ 0, -1,  0],   # body_x = -cam_x (facing forward = cam_z... depends on mount)
        [-1,  0,  0],
        [ 0,  0, -1],
    ])
    # For a typical forward-facing camera:
    # pos in cam frame = [tx_right, ty_down, tz_forward]
    # pos in body frame ≈ [tz, -tx, -ty]
    pos_cam = np.array([obs.tx, obs.ty, obs.tz])
    pos_body = np.array([obs.tz, -obs.tx, -obs.ty])

    # Apply camera mounting offset correction
    if np.any(cam_rpy_offset != 0):
        cr, cp, cy = cam_rpy_offset
        Rx = np.array([[1,0,0],[0,np.cos(cr),-np.sin(cr)],[0,np.sin(cr),np.cos(cr)]])
        Ry = np.array([[np.cos(cp),0,np.sin(cp)],[0,1,0],[-np.sin(cp),0,np.cos(cp)]])
        Rz = np.array([[np.cos(cy),-np.sin(cy),0],[np.sin(cy),np.cos(cy),0],[0,0,1]])
        R_mount = Rz @ Ry @ Rx
        pos_body = R_mount @ pos_body

    # Body → world
    R_body_to_world = _quat_to_rot(drone_quat)
    cam_pos_world = drone_pos + R_body_to_world @ cam_offset
    gate_pos_world = cam_pos_world + R_body_to_world @ pos_body

    # Gate yaw in world frame
    drone_yaw = float(np.arctan2(R_body_to_world[1, 0], R_body_to_world[0, 0]))
    gate_yaw_world = drone_yaw + obs.yaw

    return gate_pos_world, gate_yaw_world


# ── Kalman Filter for gate position ───────────────────────────────────────────

class GateKalmanFilter:
    """Simple 3D position KF for a static gate.

    State: (x, y, z) — gate position in world frame.
    Model: static (no dynamics, gate doesn't move).
    """

    def __init__(self, init_pos: np.ndarray, init_cov_diag: float = 2.0):
        self.x = init_pos.copy()
        self.P = np.eye(3) * init_cov_diag

    def update(self, measurement: np.ndarray, meas_noise: float = 0.1) -> None:
        """EKF update step (linear since H = I)."""
        R = np.eye(3) * meas_noise
        S = self.P + R
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ (measurement - self.x)
        self.P = (np.eye(3) - K) @ self.P

    @property
    def uncertainty(self) -> float:
        return float(np.trace(self.P))


# ── Gate Localizer ─────────────────────────────────────────────────────────────

class GateLocalizer:
    """Fuses gate detections across frames to build a world-frame gate map.

    Association: new observation → nearest existing gate estimate.
    If no nearby gate exists (> assoc_radius), create new gate hypothesis.
    Confirmation: gate confirmed after n_confirm observations.
    """

    def __init__(self,
                 gate_size: float = 1.5,
                 assoc_radius: float = 1.5,
                 n_confirm: int = 3,
                 meas_noise: float = 0.15,
                 cam_offset: np.ndarray = np.array([0.0, 0.0, 0.05]),
                 cam_rpy_offset: np.ndarray = np.zeros(3)):
        self.gate_size      = gate_size
        self.assoc_radius   = assoc_radius
        self.n_confirm      = n_confirm
        self.meas_noise     = meas_noise
        self.cam_offset     = cam_offset
        self.cam_rpy_offset = cam_rpy_offset

        self._gates: List[GateEstimate] = []
        self._kfs:   List[GateKalmanFilter] = []

    def reset(self):
        self._gates.clear()
        self._kfs.clear()

    def update(self,
               drone_pos: np.ndarray,
               drone_quat: np.ndarray,
               observations: List[GateObs]) -> None:
        """Process one frame's worth of gate detections."""
        for obs in observations:
            if obs.conf < 0.4:
                continue

            gate_world, gate_yaw = camera_to_world(
                obs, drone_pos, drone_quat,
                self.cam_offset, self.cam_rpy_offset
            )

            # Associate with nearest existing gate
            best_idx, best_dist = self._nearest(gate_world)

            if best_idx is not None and best_dist < self.assoc_radius:
                # Update existing gate KF
                self._kfs[best_idx].update(gate_world, self.meas_noise / obs.conf)
                est = self._gates[best_idx]
                est.pos  = self._kfs[best_idx].x.copy()
                est.cov  = self._kfs[best_idx].P.copy()
                est.n_obs += 1
                # Running average of yaw
                est.yaw = float(np.arctan2(
                    np.sin(est.yaw) * (est.n_obs - 1) / est.n_obs + np.sin(gate_yaw) / est.n_obs,
                    np.cos(est.yaw) * (est.n_obs - 1) / est.n_obs + np.cos(gate_yaw) / est.n_obs,
                ))
                est.confirmed = (est.n_obs >= self.n_confirm)
            else:
                # Create new gate hypothesis
                init_cov = 2.0 / obs.conf
                kf = GateKalmanFilter(gate_world, init_cov)
                self._kfs.append(kf)
                self._gates.append(GateEstimate(
                    pos=gate_world.copy(),
                    yaw=gate_yaw,
                    cov=np.eye(3) * init_cov,
                    n_obs=1,
                    confirmed=False,
                ))

    def _nearest(self, pos: np.ndarray) -> Tuple[Optional[int], float]:
        if not self._gates:
            return None, float('inf')
        dists = [float(np.linalg.norm(g.pos - pos)) for g in self._gates]
        idx   = int(np.argmin(dists))
        return idx, dists[idx]

    def get_confirmed_gates(self) -> List[GateEstimate]:
        """Return gates with enough observations to be trusted."""
        return [g for g in self._gates if g.confirmed]

    def get_all_gates(self) -> List[GateEstimate]:
        return list(self._gates)

    def n_confirmed(self) -> int:
        return sum(1 for g in self._gates if g.confirmed)

    def summary(self) -> str:
        total     = len(self._gates)
        confirmed = self.n_confirmed()
        return f"Gates: {total} total, {confirmed} confirmed"


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loc = GateLocalizer(assoc_radius=1.5, n_confirm=3)

    # Simulate 5 gate observations from different drone positions
    drone_pos  = np.array([0.0, 0.0, 1.0])
    drone_quat = np.array([1.0, 0.0, 0.0, 0.0])  # identity (no rotation)

    # Gate at (5, 0, 1) in world → camera obs ≈ (0, 0, 5) in cam frame
    for i in range(5):
        noise = np.random.randn(3) * 0.1
        obs = GateObs(tx=noise[0], ty=noise[1], tz=5.0+noise[2], yaw=0.0, conf=0.9)
        loc.update(drone_pos, drone_quat, [obs])

    gates = loc.get_confirmed_gates()
    print(f"Confirmed gates: {len(gates)}")
    for g in gates:
        print(f"  pos={g.pos.round(2)}  yaw={np.degrees(g.yaw):.1f}°  n_obs={g.n_obs}")
    print("gate_localizer.py OK")
