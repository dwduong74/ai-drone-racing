"""
IMU saturation detection and model-based acceleration fallback.

When the accelerometer saturates (>16g), the Kalman filter diverges.
MonoRace fix: compare measured vs. model-predicted acceleration;
if discrepancy > threshold, substitute model prediction and inflate P.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class IMUSample:
    accel: np.ndarray    # (3,) m/s²
    gyro: np.ndarray     # (3,) rad/s
    timestamp: float     # seconds


class IMUSaturationHandler:
    """
    Wraps raw IMU readings and replaces saturated accelerometer samples
    with model-predicted values.

    Parameters
    ----------
    sat_limit_g         : hardware clamp in g (default 16 g)
    divergence_thresh   : |measured - predicted| m/s² to trigger fallback
    alpha               : low-pass filter coefficient (0=no filter, 1=hold)
    """

    GRAVITY_MPS2 = 9.81

    def __init__(
        self,
        sat_limit_g: float = 16.0,
        divergence_thresh: float = 22.0,
        alpha: float = 0.3,
    ):
        self.sat_limit_mss    = sat_limit_g * self.GRAVITY_MPS2
        self.divergence_thresh = divergence_thresh
        self.alpha             = alpha

        self._filt_meas  = np.zeros(3)
        self._filt_pred  = np.zeros(3)
        self.saturated   = False
        self.sat_count   = 0

    def process(
        self,
        raw_accel: np.ndarray,
        predicted_accel: np.ndarray,   # from drone dynamics model
        uncertainty_scale: float = 5.0,
    ) -> tuple[np.ndarray, float]:
        """
        Returns
        -------
        accel_out       : acceleration to feed into the EKF
        P_scale         : multiply EKF P diagonal by this during saturation
        """
        # Low-pass filter both signals
        self._filt_meas = (1 - self.alpha) * raw_accel     + self.alpha * self._filt_meas
        self._filt_pred = (1 - self.alpha) * predicted_accel + self.alpha * self._filt_pred

        # Detect saturation (any axis hits the limit)
        hw_sat = np.any(np.abs(raw_accel) >= self.sat_limit_mss * 0.98)

        # Detect model divergence
        divergence = np.linalg.norm(self._filt_meas - self._filt_pred)
        model_diverged = divergence > self.divergence_thresh

        self.saturated = hw_sat or model_diverged
        if self.saturated:
            self.sat_count += 1
            return self._filt_pred.copy(), uncertainty_scale
        else:
            self.sat_count = 0
            return raw_accel.copy(), 1.0

    def is_saturated(self) -> bool:
        return self.saturated


class IMUBuffer:
    """
    Ring buffer of recent IMU samples for camera latency compensation.
    Forward-propagates state through buffered samples after a delayed
    image measurement arrives.
    """

    def __init__(self, max_age_s: float = 0.1):
        self._samples: list[IMUSample] = []
        self.max_age_s = max_age_s

    def push(self, sample: IMUSample):
        self._samples.append(sample)
        # Drop old samples
        cutoff = sample.timestamp - self.max_age_s
        self._samples = [s for s in self._samples if s.timestamp >= cutoff]

    def get_since(self, timestamp: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """
        Returns list of (accel, gyro, dt) tuples since timestamp.
        Used to forward-propagate EKF to compensate camera latency.
        """
        relevant = [s for s in self._samples if s.timestamp > timestamp]
        if len(relevant) < 2:
            return []
        result = []
        for i in range(1, len(relevant)):
            dt = relevant[i].timestamp - relevant[i - 1].timestamp
            result.append((relevant[i].accel, relevant[i].gyro, dt))
        return result

    def latest(self) -> IMUSample | None:
        return self._samples[-1] if self._samples else None
