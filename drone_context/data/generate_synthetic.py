"""
Synthetic data generator for GateNet training.

Renders square racing gates onto diverse backgrounds and produces
paired (RGB image, label tensor) at 820×616 → resized to 410×308 for GateNet.

Label format (GateNet detection — 5 channels per grid cell):
  p    — objectness {0, 1}
  cx   — gate centre x offset within cell [0, 1]
  cy   — gate centre y offset within cell [0, 1]
  d    — log(diagonal_pixels / cell_size)
  o    — tanh-normalised orientation ∈ [-1, 1]

Gate spec (A2RL competition):
  - 1.5 m square inner opening
  - 0.12 m frame thickness
  - Orange/red frame

Camera model (MonoRace):
  - 820×616 px source, resized to 410×308 for GateNet
  - 155°H × 115°V FOV, equidistant fisheye

Usage:
  python data/generate_synthetic.py --n 5000 --out data/synthetic
  python data/generate_synthetic.py --n 500  --out data/synthetic --split val
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import json
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.perception.gate_net import GateNet, build_target_tensor, encode_label

# ── Camera model ──────────────────────────────────────────────────────────────

# Source render resolution
SRC_W, SRC_H = 820, 616

# GateNet input resolution (after resize)
NET_W, NET_H = 410, 308
GRID_H, GRID_W = GateNet.GRID_H, GateNet.GRID_W   # 9, 12

FOV_H_DEG = 155.0
FOV_V_DEG = 115.0

FX = (SRC_W / 2) / np.tan(np.radians(FOV_H_DEG / 2))
FY = (SRC_H / 2) / np.tan(np.radians(FOV_V_DEG / 2))
CX_SRC, CY_SRC = SRC_W / 2, SRC_H / 2


def project_points_fisheye(pts_3d: np.ndarray) -> np.ndarray:
    """
    Project 3D points (camera frame, z forward) to pixel coords in SRC space.
    pts_3d: (N, 3) → (N, 2)
    """
    x, y, z = pts_3d[:, 0], pts_3d[:, 1], pts_3d[:, 2]
    px = np.zeros((len(pts_3d), 2))
    valid = z > 0.01

    r = np.sqrt(x[valid]**2 + y[valid]**2)
    theta = np.arctan2(r, z[valid])
    r_img = FX * theta
    scale = np.where(r > 1e-8, r_img / (r[valid] + 1e-10), 0.0)

    px[valid, 0] = CX_SRC + x[valid] * scale
    px[valid, 1] = CY_SRC + y[valid] * scale
    return px


# ── Gate geometry ─────────────────────────────────────────────────────────────

GATE_INNER = 1.5
GATE_THICK = 0.12
GATE_OUTER = GATE_INNER + 2 * GATE_THICK


def _gate_corners_3d(inner=GATE_INNER, outer=GATE_OUTER):
    h_i, h_o = inner / 2, outer / 2
    inner_c = np.array([[-h_i, -h_i, 0], [ h_i, -h_i, 0],
                         [ h_i,  h_i, 0], [-h_i,  h_i, 0]], dtype=np.float64)
    outer_c = np.array([[-h_o, -h_o, 0], [ h_o, -h_o, 0],
                         [ h_o,  h_o, 0], [-h_o,  h_o, 0]], dtype=np.float64)
    return inner_c, outer_c


def _rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return Rz @ Ry @ Rx


def transform_gate(inner_c, outer_c, dist, rx, ry, rz):
    R = _rotation_matrix(rx, ry, rz)
    t = np.array([0, 0, dist])
    inner_cam = (R @ inner_c.T).T + t
    outer_cam = (R @ outer_c.T).T + t
    return inner_cam, outer_cam


# ── Label computation ─────────────────────────────────────────────────────────

def compute_label(
    inner_cam: np.ndarray,
    outer_cam: np.ndarray,
    rz: float,
    src_flipped: bool = False,
) -> dict | None:
    """
    Compute detection label at NET_W×NET_H resolution.
    Returns dict with cx_px, cy_px, d_px, o_rad — or None if gate not visible.
    """
    inner_px = project_points_fisheye(inner_cam)
    outer_px = project_points_fisheye(outer_cam)
    all_px   = np.vstack([inner_px, outer_px])

    # Gate centre = mean of outer corners
    cx_src = float(np.mean(outer_px[:, 0]))
    cy_src = float(np.mean(outer_px[:, 1]))

    # Check partially in frame
    if (all_px[:, 0].max() < 0 or all_px[:, 0].min() > SRC_W or
            all_px[:, 1].max() < 0 or all_px[:, 1].min() > SRC_H):
        return None

    # Scale to NET resolution
    scale_x = NET_W / SRC_W
    scale_y = NET_H / SRC_H
    cx_net = cx_src * scale_x
    cy_net = cy_src * scale_y

    # Diagonal size in NET pixels
    outer_net = outer_px * np.array([scale_x, scale_y])
    diag_px = float(np.linalg.norm(outer_net[0] - outer_net[2]))

    # Orientation: rz (roll of gate) maps to in-plane rotation
    # Positive rz rotates gate clockwise when viewed head-on
    o_rad = rz
    if src_flipped:
        cx_net = NET_W - cx_net
        o_rad  = -o_rad

    # Must be within NET frame (at least centre visible)
    if not (0 <= cx_net < NET_W and 0 <= cy_net < NET_H):
        return None

    return {'cx_px': cx_net, 'cy_px': cy_net, 'd_px': diag_px, 'o_rad': o_rad}


# ── Rendering ─────────────────────────────────────────────────────────────────

GATE_COLOURS = [
    (0,   100, 255),
    (0,   60,  220),
    (0,   140, 255),
    (20,  180, 255),
    (0,   200, 200),
]


def render_gate(
    bg: np.ndarray,
    dist: float,
    rx: float, ry: float, rz: float,
    colour: tuple[int,int,int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Render gate on background. Returns (img, mask, inner_cam, outer_cam).
    """
    img  = bg.copy()
    mask = np.zeros((SRC_H, SRC_W), dtype=np.uint8)

    inner_c, outer_c = _gate_corners_3d()
    inner_cam, outer_cam = transform_gate(inner_c, outer_c, dist, rx, ry, rz)

    if np.any(inner_cam[:, 2] < 0.1) or np.any(outer_cam[:, 2] < 0.1):
        return img, mask, inner_cam, outer_cam

    inner_px = project_points_fisheye(inner_cam).astype(np.int32)
    outer_px = project_points_fisheye(outer_cam).astype(np.int32)

    all_px = np.vstack([inner_px, outer_px])
    if (all_px[:, 0].max() < 0 or all_px[:, 0].min() > SRC_W or
            all_px[:, 1].max() < 0 or all_px[:, 1].min() > SRC_H):
        return img, mask, inner_cam, outer_cam

    outer_poly = outer_px.reshape((-1, 1, 2))
    inner_poly = inner_px.reshape((-1, 1, 2))
    gate_mask  = np.zeros((SRC_H, SRC_W), dtype=np.uint8)
    cv2.fillPoly(gate_mask, [outer_poly], 255)
    cv2.fillPoly(gate_mask, [inner_poly], 0)

    mean_z = float(np.mean(outer_cam[:, 2]))
    alpha  = np.clip(1.0 - mean_z / 15.0, 0.3, 1.0)
    gate_overlay = img.copy()
    gate_overlay[gate_mask > 0] = colour
    img = cv2.addWeighted(gate_overlay, alpha, img, 1 - alpha, 0)

    top_left  = outer_px[3]
    top_right = outer_px[2]
    cv2.line(img, tuple(top_left), tuple(top_right),
             tuple(min(c + 60, 255) for c in colour), 2)

    mask[gate_mask > 0] = 255
    return img, mask, inner_cam, outer_cam


# ── Background generation ─────────────────────────────────────────────────────

def _random_background(rng: np.random.Generator) -> np.ndarray:
    bg    = np.zeros((SRC_H, SRC_W, 3), dtype=np.uint8)
    style = rng.integers(4)

    if style == 0:
        c1 = rng.integers(20, 100, 3)
        c2 = rng.integers(80, 200, 3)
        for i in range(SRC_H):
            t = i / SRC_H
            bg[i] = (c1 * (1 - t) + c2 * t).astype(np.uint8)
    elif style == 1:
        base = rng.integers(60, 180, 3)
        bg[:] = base
        tile  = rng.integers(30, 80)
        for y in range(SRC_H // 2, SRC_H):
            for x in range(SRC_W):
                if ((x // tile) + (y // tile)) % 2 == 0:
                    bg[y, x] = np.clip(base + 40, 0, 255)
    elif style == 2:
        mean  = rng.integers(80, 160)
        noise = rng.integers(-30, 30, (SRC_H, SRC_W, 3))
        bg    = np.clip(mean + noise, 0, 255).astype(np.uint8)
    else:
        bg = rng.integers(0, 40, (SRC_H, SRC_W, 3), dtype=np.uint8)

    noise = rng.integers(-15, 15, (SRC_H, SRC_W, 3))
    bg    = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return bg


def _augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = np.clip(img.astype(np.float32) * rng.uniform(0.6, 1.4), 0, 255)
    mean = img.mean()
    img  = np.clip((img - mean) * rng.uniform(0.7, 1.3) + mean, 0, 255).astype(np.uint8)

    if rng.random() < 0.35:
        k = int(rng.choice([5, 7, 9, 11, 13, 15]))
        kernel = np.zeros((k, k))
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)

    noise = rng.normal(0, rng.uniform(2, 12), img.shape).astype(np.int16)
    img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


# ── Main generator ────────────────────────────────────────────────────────────

def generate_dataset(n: int, out_dir: str, seed: int = 42):
    rng = np.random.default_rng(seed)

    img_dir   = Path(out_dir) / "images"
    label_dir = Path(out_dir) / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    generated = 0
    attempts  = 0
    max_attempts = n * 5

    print(f"Generating {n} samples → {out_dir}")
    print(f"  Images: {img_dir}")
    print(f"  Labels: {label_dir}  (shape 5×{GRID_H}×{GRID_W} .npy)")

    while generated < n and attempts < max_attempts:
        attempts += 1

        dist = float(rng.uniform(1.5, 8.0))
        rx   = float(rng.uniform(-0.4,  0.4))
        ry   = float(rng.uniform(-0.5,  0.5))
        rz   = float(rng.uniform(-0.3,  0.3))

        colour = GATE_COLOURS[rng.integers(len(GATE_COLOURS))]
        bg     = _random_background(rng)

        img, mask, inner_cam, outer_cam = render_gate(bg, dist, rx, ry, rz, colour)

        gate_pixels = int((mask > 0).sum())
        if gate_pixels < 500:
            continue

        # Random horizontal flip
        flipped = rng.random() < 0.5
        if flipped:
            img = cv2.flip(img, 1)

        # Compute detection label in NET (410×308) space
        ann = compute_label(inner_cam, outer_cam, rz, src_flipped=flipped)
        if ann is None:
            continue

        # Photometric augmentation (image only)
        img = _augment_image(img, rng)

        # Resize to NET resolution for saving
        img_net = cv2.resize(img, (NET_W, NET_H), interpolation=cv2.INTER_AREA)

        # Build target tensor (5, GRID_H, GRID_W)
        import torch
        target = build_target_tensor([ann], img_h=NET_H, img_w=NET_W,
                                     grid_h=GRID_H, grid_w=GRID_W)

        fname = f"{generated:05d}"
        cv2.imwrite(str(img_dir / f"{fname}.png"), img_net)
        np.save(str(label_dir / f"{fname}.npy"), target.numpy())

        generated += 1
        if generated % 500 == 0:
            print(f"  {generated}/{n} done ({attempts} attempts)")

    print(f"Generated {generated} samples ({attempts} total attempts)")
    return generated


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n",     type=int, default=5000, help="Number of samples")
    ap.add_argument("--out",   default="data/synthetic",  help="Output directory")
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--seed",  type=int, default=42)
    args = ap.parse_args()

    out  = os.path.join(args.out, args.split)
    seed = args.seed if args.split == "train" else args.seed + 9999
    n    = args.n if args.split == "train" else max(args.n // 10, 100)

    generate_dataset(n, out, seed=seed)
