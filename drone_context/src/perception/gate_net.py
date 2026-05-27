"""
GateNet: Shallow CNN for gate detection.
Architecture mirrors open-airlab/GateNet (ICRA 2021).

Input:  (B, 3, 120, 160)  — RGB image (AU-DR native resolution)
Output: (B, 5, 7, 10)     — detection grid
        channel 0: p    — objectness probability (sigmoid)
        channel 1: cx   — gate centre x in cell (0..1, sigmoid)
        channel 2: cy   — gate centre y in cell (0..1, sigmoid)
        channel 3: d    — log(distance_m) — distance to gate in metres
        channel 4: o    — gate yaw_relative / π, normalised to [-1, 1]

Grid: 4 pooling stages on 120×160 → 7×10 cells
  120 → 60 → 30 → 15 → 7   (floor division)
  160 → 80 → 40 → 20 → 10

Reference: https://github.com/open-airlab/GateNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import math


# ── Building block ─────────────────────────────────────────────────────────────

class _ConvBlock(nn.Module):
    """Conv2d → BN → ReLU → (optional) MaxPool2d(2)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, pool: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


# ── Main network ───────────────────────────────────────────────────────────────

class GateNet(nn.Module):
    """
    Shallow CNN for gate detection on 160×120 images.

    Architecture: 4 pooling blocks + 2 non-pooling blocks + 1×1 detection head.

    Input   (B, 3, 120, 160)
    block1  (B, 16, 60, 80)    pool
    block2  (B, 32, 30, 40)    pool
    block3  (B, 16, 15, 20)    pool
    block4  (B, 16,  7, 10)    pool  (floor: 15→7)
    block5  (B, 16,  7, 10)    no pool
    block6  (B, 16,  7, 10)    no pool
    head    (B,  5,  7, 10)    1×1 conv
    """

    GRID_H  = 7
    GRID_W  = 10
    IMG_H   = 120
    IMG_W   = 160

    def __init__(self, in_ch: int = 3, l2_decay: float = 1e-4):
        super().__init__()
        self.l2_decay = l2_decay

        # Mirror open-airlab channels: 16, 32, 16, 16, 16, 16
        self.block1 = _ConvBlock(in_ch, 16, 3, pool=True)
        self.block2 = _ConvBlock(16,    32, 3, pool=True)
        self.block3 = _ConvBlock(32,    16, 3, pool=True)
        self.block4 = _ConvBlock(16,    16, 3, pool=True)   # → 7×10
        self.block5 = _ConvBlock(16,    16, 3, pool=False)
        self.block6 = _ConvBlock(16,    16, 3, pool=False)

        # Detection head — 1×1 conv, 5 output channels
        self.head = nn.Conv2d(16, 5, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Returns raw logits (B, 5, H, W). Apply decode_output() for interpretable values."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        return self.head(x)

    @torch.no_grad()
    def detect(self, x: Tensor, conf_thresh: float = 0.5) -> list[dict]:
        """
        Run inference and decode detections.

        Args:
            x: (B, 3, H, W) input batch (H=120, W=160)
            conf_thresh: objectness threshold

        Returns:
            List of per-image lists of dicts:
            {'p', 'cx_px', 'cy_px', 'd_m', 'o_rad', 'grid'}
        """
        raw = self.forward(x)
        B, _, gH, gW = raw.shape
        H, W = x.shape[2], x.shape[3]
        cell_h, cell_w = H / gH, W / gW

        results = []
        for b in range(B):
            detections = []
            pred = raw[b]  # (5, gH, gW)
            p_map = torch.sigmoid(pred[0])
            cx_map = torch.sigmoid(pred[1])
            cy_map = torch.sigmoid(pred[2])
            d_map  = pred[3]          # raw → decode as exp(d) = distance_m
            o_map  = torch.tanh(pred[4]) * math.pi   # [-π, π]

            mask = p_map > conf_thresh
            ys, xs = mask.nonzero(as_tuple=True)
            for gy, gx in zip(ys.tolist(), xs.tolist()):
                cx_px = (gx + cx_map[gy, gx].item()) * cell_w
                cy_px = (gy + cy_map[gy, gx].item()) * cell_h
                detections.append({
                    'p':      p_map[gy, gx].item(),
                    'cx_px':  cx_px,
                    'cy_px':  cy_px,
                    'd_m':    math.exp(d_map[gy, gx].item()),
                    'o_rad':  o_map[gy, gx].item(),
                    'grid':   (gy, gx),
                })
            results.append(detections)
        return results


# ── Loss ──────────────────────────────────────────────────────────────────────

def gatenet_loss(
    pred:   Tensor,
    target: Tensor,
    w_xy:   float = 5.0,
    w_p:    float = 5.0,
    w_nop:  float = 0.5,
    w_d:    float = 5.0,
    w_o:    float = 5.0,
) -> Tensor:
    """
    GateNet detection loss — mirrors original open-airlab weightings.

    Args:
        pred:   (B, 5, H, W) raw network logits
        target: (B, 5, H, W) ground-truth labels
                  ch0: p_true  ∈ {0, 1}
                  ch1: cx_true ∈ [0, 1]  (offset within cell)
                  ch2: cy_true ∈ [0, 1]
                  ch3: d_true  = log(distance_m)
                  ch4: o_true  ∈ [-1, 1]  (yaw_relative / π)

    Returns:
        Scalar loss value.
    """
    p_true    = target[:, 0]      # (B, H, W)
    obj_mask  = p_true > 0.5      # cells WITH a gate
    nobj_mask = ~obj_mask

    # ── Objectness loss ───────────────────────────────────────────────────────
    p_pred_sig = torch.sigmoid(pred[:, 0])
    loss_obj  = (p_true[obj_mask]  * (p_pred_sig[obj_mask]  - p_true[obj_mask]) ** 2).sum()
    loss_nobj = ((1 - p_true[nobj_mask]) * (p_pred_sig[nobj_mask] - p_true[nobj_mask]) ** 2).sum()

    # ── Coordinate loss (only on positive cells) ──────────────────────────────
    if obj_mask.any():
        cx_pred = torch.sigmoid(pred[:, 1])[obj_mask]
        cy_pred = torch.sigmoid(pred[:, 2])[obj_mask]
        d_pred  = pred[:, 3][obj_mask]          # log-space; target same
        o_pred  = torch.tanh(pred[:, 4])[obj_mask]

        cx_true = target[:, 1][obj_mask]
        cy_true = target[:, 2][obj_mask]
        d_true  = target[:, 3][obj_mask]
        o_true  = target[:, 4][obj_mask]

        # Weighted MSE on positive cells (sum, not mean — matches original)
        xy_loss = (p_true[obj_mask] * ((cx_true - cx_pred)**2 + (cy_true - cy_pred)**2)).sum()
        d_loss  = (p_true[obj_mask] * (d_true - d_pred)**2).sum()
        o_loss  = (p_true[obj_mask] * (o_true - o_pred)**2).sum()
    else:
        xy_loss = d_loss = o_loss = pred.new_zeros(1).squeeze()

    total = (
        w_xy  * xy_loss
        + w_p   * loss_obj
        + w_nop * loss_nobj
        + w_d   * d_loss
        + w_o   * o_loss
    )
    return total


# ── Label helpers ─────────────────────────────────────────────────────────────

def encode_label(
    cx_px:    float,
    cy_px:    float,
    distance: float,
    yaw_rad:  float,
    img_h:  int = GateNet.IMG_H,
    img_w:  int = GateNet.IMG_W,
    grid_h: int = GateNet.GRID_H,
    grid_w: int = GateNet.GRID_W,
) -> tuple[int, int, list[float]]:
    """
    Convert a single gate annotation to GateNet label vector.

    Args:
        cx_px, cy_px: gate centre in pixels
        distance:     metric distance to gate (metres)
        yaw_rad:      yaw_relative (radians, range ≈ [-π, π])

    Returns:
        (gy, gx):  which grid cell
        [p, cx_off, cy_off, d_log, o_norm]:  label values for that cell
    """
    cell_h = img_h / grid_h
    cell_w = img_w / grid_w

    gx = min(int(cx_px / cell_w), grid_w - 1)
    gy = min(int(cy_px / cell_h), grid_h - 1)

    cx_off = (cx_px - gx * cell_w) / cell_w    # [0, 1]
    cy_off = (cy_px - gy * cell_h) / cell_h    # [0, 1]
    d_log  = math.log(max(distance, 0.1))       # log(metres)
    o_norm = math.tanh(yaw_rad / math.pi)       # ≈ [-1, 1]

    return (gy, gx), [1.0, cx_off, cy_off, d_log, o_norm]


def build_target_tensor(
    annotations: list[dict],
    img_h:  int = GateNet.IMG_H,
    img_w:  int = GateNet.IMG_W,
    grid_h: int = GateNet.GRID_H,
    grid_w: int = GateNet.GRID_W,
    device: str = 'cpu',
) -> Tensor:
    """
    Build (5, grid_h, grid_w) target tensor from AU-DR annotation list.

    Each dict must have: 'center_x', 'center_y', 'distance', 'yaw_relative'.
    """
    target = torch.zeros(5, grid_h, grid_w, device=device)
    for ann in annotations:
        (gy, gx), label = encode_label(
            ann['center_x'], ann['center_y'],
            ann['distance'], ann['yaw_relative'],
            img_h, img_w, grid_h, grid_w,
        )
        target[:, gy, gx] = torch.tensor(label, device=device)
    return target


# ── Augmentation ──────────────────────────────────────────────────────────────

class GateAugment:
    """
    Paired image + label augmentation for GateNet training.
    No torchvision dependency — pure torch ops.
    """

    def __init__(self, p_flip: float = 0.5, p_blur: float = 0.3):
        self.p_flip = p_flip
        self.p_blur = p_blur

    def __call__(self, img: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        """
        img:    (3, H, W) float32 in [0, 1]
        target: (5, gH, gW) label tensor
        """
        import random

        # ── Horizontal flip ───────────────────────────────────────────────────
        if random.random() < self.p_flip:
            img    = torch.flip(img, dims=[2])
            target = torch.flip(target, dims=[2])
            target = target.clone()
            target[1] = 1.0 - target[1]      # invert cx offset
            target[4] = -target[4]            # invert yaw

        # ── Colour jitter ─────────────────────────────────────────────────────
        b = 1.0 + (random.random() - 0.5) * 0.5
        img = img * b

        c = 1.0 + (random.random() - 0.5) * 0.5
        mean = img.mean(dim=[1, 2], keepdim=True)
        img  = (img - mean) * c + mean

        img = img.clamp(0.0, 1.0)

        # ── Gaussian noise ────────────────────────────────────────────────────
        img = (img + torch.randn_like(img) * 0.015).clamp(0.0, 1.0)

        return img, target
