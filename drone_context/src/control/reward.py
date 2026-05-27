"""
Reward function for G&CNet PPO training.

Components (MonoRace + research best practices):
  r_prog    : progress toward next gate centre (capped at v_max·dt)
  r_gate    : bonus for passing through gate
  r_rate    : angular rate penalty (smoothness)
  r_offset  : gate passage offset penalty
  r_perc    : perception penalty (camera not pointing at gate)
  r_cmd_smooth : motor command jerk penalty
  r_low_cmd : penalty for very low motor commands (prevents hover-spam)
  r_crash   : large negative on collision (episode ends)
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class RewardWeights:
    prog:       float = 1.0
    gate:       float = 5.0
    rate:       float = 5e-4
    offset:     float = 0.0    # set > 0 for conservative policies (M18/M23)
    perc:       float = 0.05
    cmd_smooth: float = 0.01
    low_cmd:    float = 0.05
    crash:      float = -10.0

    v_max: float = 30.0        # cap on progress reward (m/s × dt)
    perc_fov: float = np.pi / 3  # threshold: gate >60° off-axis triggers penalty
    cmd_delta_thresh: float = 0.1
    low_cmd_thresh:  float = 0.5


class RewardFunction:

    def __init__(self, weights: RewardWeights | None = None):
        self.w = weights or RewardWeights()

    def __call__(
        self,
        pos_prev: np.ndarray,      # (3,) world position at t-1
        pos_curr: np.ndarray,      # (3,) world position at t
        gate_pos: np.ndarray,      # (3,) current gate centre (world)
        next_gate_pos: np.ndarray, # (3,) next gate centre (world)
        angular_vel: np.ndarray,   # (3,) body-frame angular rate (rad/s)
        motor_cmds: np.ndarray,    # (4,) current commands [0,1]
        motor_prev: np.ndarray,    # (4,) previous commands [0,1]
        gate_passed: bool,
        crashed: bool,
        camera_angle_to_gate: float,  # radians, angle between fwd axis and gate
        dt: float,
    ) -> tuple[float, dict]:
        w = self.w

        # Progress toward current gate
        d_prev = np.linalg.norm(pos_prev - gate_pos)
        d_curr = np.linalg.norm(pos_curr - gate_pos)
        progress = np.clip(d_prev - d_curr, -w.v_max * dt, w.v_max * dt)
        r_prog = w.prog * progress

        # Gate passage bonus
        r_gate = w.gate if gate_passed else 0.0

        # Gate passage offset penalty
        r_offset = 0.0
        if gate_passed:
            offset = np.linalg.norm(pos_curr - gate_pos)
            r_offset = -w.offset * offset

        # Angular rate penalty
        r_rate = -w.rate * float(np.sum(angular_vel ** 2))

        # Perception penalty: camera not pointing at gate
        r_perc = 0.0
        if camera_angle_to_gate > w.perc_fov:
            r_perc = -w.perc * (camera_angle_to_gate - w.perc_fov)

        # Motor jerk penalty
        delta = np.abs(motor_cmds - motor_prev)
        excess = np.maximum(delta - w.cmd_delta_thresh, 0.0)
        r_cmd = -w.cmd_smooth * float(excess.sum())

        # Low-throttle penalty
        r_low = -w.low_cmd * float(np.maximum(w.low_cmd_thresh - motor_cmds, 0.0).sum())

        # Crash
        r_crash = w.crash if crashed else 0.0

        total = r_prog + r_gate + r_offset + r_rate + r_perc + r_cmd + r_low + r_crash

        info = dict(
            r_prog=r_prog, r_gate=r_gate, r_offset=r_offset,
            r_rate=r_rate, r_perc=r_perc, r_cmd=r_cmd,
            r_low=r_low, r_crash=r_crash,
        )
        return float(total), info


# ── Preset policies ───────────────────────────────────────────────────────────
# Mirror the 6 MonoRace policies.

def reward_aggressive() -> RewardFunction:
    """M16-style: no offset penalty, max speed."""
    return RewardFunction(RewardWeights(offset=0.0, rate=2e-4, gate=5.0))


def reward_balanced() -> RewardFunction:
    """M17-style: competition winner."""
    return RewardFunction(RewardWeights(offset=0.5, rate=5e-4, gate=5.0))


def reward_conservative() -> RewardFunction:
    """M23-style: all penalties enabled, high success rate."""
    return RewardFunction(RewardWeights(offset=1.0, rate=1e-3, gate=5.0,
                                        perc=0.1, cmd_smooth=0.02))
