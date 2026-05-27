"""
G&CNet: Guidance & Control Network.

3-layer fully-connected MLP that maps a 24-dim observation vector
directly to 4 normalised motor commands [0, 1].
Runs at 500 Hz on flight controller (STM32 / Orin NX).

Architecture per MonoRace (TU Delft A2RL 2025 winner):
  Input (24) → FC(64) → ReLU → FC(64) → ReLU → FC(64) → ReLU → FC(4) → Sigmoid
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor
import numpy as np


# ── Observation spec ──────────────────────────────────────────────────────────
# Dimensions must match drone_env.py observation construction.

OBS_DIM = 24
ACT_DIM = 4

# Indices within the 24-dim observation vector
IDX_POS_GATE  = slice(0,  3)   # position in current-gate frame
IDX_VEL_GATE  = slice(3,  6)   # velocity in current-gate frame
IDX_EULER     = slice(6,  9)   # roll, pitch, yaw (rad)
IDX_ANGVEL    = slice(9,  12)  # angular velocity world frame (rad/s)
IDX_MOTOR_RPM = slice(12, 16)  # normalised motor speeds [0, 1]
IDX_NEXT_POS  = slice(16, 19)  # next-gate relative position
IDX_NEXT_YAW  = slice(19, 20)  # next-gate relative yaw


# ── Network ───────────────────────────────────────────────────────────────────

class GCNet(nn.Module):
    """
    Input:  obs (B, 24)  or  obs (24,)
    Output: motor_cmds (B, 4) in [0, 1]
    """

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden: int = 64,
        n_layers: int = 3,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = obs_dim
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden), nn.ReLU(inplace=True)]
            in_dim = hidden
        layers.append(nn.Linear(hidden, act_dim))
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, obs: Tensor) -> Tensor:
        return self.net(obs)

    @torch.no_grad()
    def infer(self, obs: np.ndarray) -> np.ndarray:
        """Single inference call — returns float32 numpy array (4,)."""
        t = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
        return self.forward(t).squeeze(0).numpy()

    def export_onnx(self, path: str):
        """Export to ONNX for TensorRT deployment on Jetson Orin NX."""
        dummy = torch.zeros(1, OBS_DIM)
        torch.onnx.export(
            self, dummy, path,
            input_names=["obs"],
            output_names=["motor_cmds"],
            dynamic_axes={"obs": {0: "batch"}, "motor_cmds": {0: "batch"}},
            opset_version=17,
        )
        print(f"Exported to {path}")
