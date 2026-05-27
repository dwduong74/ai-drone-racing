"""
GateNet training script — AU-DR real dataset version.

Trains a shallow CNN to detect gates as (p, cx, cy, d, o) per 7×10 grid cell.
Uses the official AU-DR dataset split (train-indices.npy / test-indices.npy).

Usage:
  python -u train/train_gatenet.py
  python -u train/train_gatenet.py --epochs 100 --batch 64 --resume runs/gatenet/gate_net_best.pt
  python -u train/train_gatenet.py --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from PIL import Image

from src.perception.gate_net import GateNet, gatenet_loss, build_target_tensor, GateAugment

# ── Dataset ───────────────────────────────────────────────────────────────────

AU_DR_ROOT = Path("data/AU-DR/au_dr")

class AUDRDataset(Dataset):
    """
    AU-DR dataset loader.

    Directory layout:
      data/AU-DR/au_dr/
        images/          000000.png … 030202.png   (160×120 RGB)
        annotations.json
        train-indices.npy
        test-indices.npy

    Each annotation entry:
      {
        "image": "000000.png",
        "type":  "single" | "multiple" | "occlusion" | "partial" | "distant" | "close",
        "annotations": [
          {"center_x": ..., "center_y": ..., "distance": ..., "yaw_relative": ...},
          ...
        ]
      }
    """

    def __init__(self, root: Path = AU_DR_ROOT, augment: bool = True):
        self.img_dir = root / "images"
        self.augment = GateAugment() if augment else None

        # Load annotations indexed by filename
        with open(root / "annotations.json") as f:
            raw = json.load(f)
        self.entries = raw["annotations"]
        print(f"Loaded {len(self.entries)} entries from annotations.json")

    def __len__(self):
        return len(self.entries)

    @staticmethod
    def _img_to_tensor(path: Path) -> torch.Tensor:
        arr = np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr.transpose(2, 0, 1))   # HWC → CHW (3,120,160)

    def __getitem__(self, idx: int):
        entry = self.entries[idx]
        img_path = self.img_dir / entry["image"]

        img    = self._img_to_tensor(img_path)
        target = build_target_tensor(
            entry["annotations"],
            img_h=GateNet.IMG_H, img_w=GateNet.IMG_W,
            grid_h=GateNet.GRID_H, grid_w=GateNet.GRID_W,
        )

        if self.augment is not None:
            img, target = self.augment(img, target)

        return img, target


# ── Metrics ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_metrics(model: GateNet, loader: DataLoader, device: torch.device,
                    conf_thresh: float = 0.5) -> dict:
    """Precision / recall / F1 over positive cells, plus mean val loss."""
    tp = fp = fn = 0
    total_loss = 0.0

    model.eval()
    for imgs, targets in loader:
        imgs, targets = imgs.to(device), targets.to(device)
        raw = model(imgs)
        total_loss += gatenet_loss(raw, targets).item()

        p_pred = torch.sigmoid(raw[:, 0]) > conf_thresh
        p_true = targets[:, 0] > 0.5

        tp += int((p_pred & p_true).sum())
        fp += int((p_pred & ~p_true).sum())
        fn += int((~p_pred & p_true).sum())

    prec = tp / max(tp + fp, 1)
    rec  = tp / max(tp + fn, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-6)
    return {
        "loss":      total_loss / max(len(loader), 1),
        "precision": prec,
        "recall":    rec,
        "f1":        f1,
    }


# ── Training ──────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"GateNet grid: {GateNet.GRID_H}×{GateNet.GRID_W}  image: {GateNet.IMG_H}×{GateNet.IMG_W}")

    # ── Dataset & splits ──────────────────────────────────────────────────────
    full_ds = AUDRDataset(AU_DR_ROOT, augment=True)

    train_idx = np.load(AU_DR_ROOT / "train-indices.npy").tolist()
    test_idx  = np.load(AU_DR_ROOT / "test-indices.npy").tolist()

    train_ds = Subset(full_ds, train_idx)
    val_ds   = Subset(full_ds, test_idx)
    # Disable augmentation for validation
    val_ds.dataset.augment = None

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=0, pin_memory=False, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False,
                              num_workers=0)

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = GateNet(in_ch=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    if args.resume and os.path.exists(args.resume):
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Resumed from {args.resume}")

    opt   = AdamW(model.parameters(), lr=args.lr, weight_decay=model.l2_decay)
    sched = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    os.makedirs(args.save_dir, exist_ok=True)
    best_f1   = 0.0
    best_loss = float("inf")

    print(f"\n{'='*60}")
    print(f" GateNet AU-DR  |  {len(train_ds)} train / {len(val_ds)} val  |  {args.epochs} epochs")
    print(f"{'='*60}")
    sys.stdout.flush()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for imgs, targets in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            opt.zero_grad()
            raw  = model(imgs)
            loss = gatenet_loss(raw, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        sched.step()

        metrics = compute_metrics(model, val_loader, device)

        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train={train_loss:.4f}  val={metrics['loss']:.4f}  "
              f"P={metrics['precision']:.3f}  R={metrics['recall']:.3f}  "
              f"F1={metrics['f1']:.3f}")
        sys.stdout.flush()

        if metrics['f1'] > best_f1 or (metrics['f1'] == best_f1 and metrics['loss'] < best_loss):
            best_f1   = metrics['f1']
            best_loss = metrics['loss']
            torch.save(model.state_dict(), f"{args.save_dir}/gate_net_best.pt")
            print(f"  → saved best  (F1={best_f1:.3f})")
            sys.stdout.flush()

        if epoch % 20 == 0:
            torch.save(model.state_dict(), f"{args.save_dir}/gate_net_ep{epoch:04d}.pt")

    torch.save(model.state_dict(), f"{args.save_dir}/gate_net_final.pt")
    print(f"\nDone. Best val F1: {best_f1:.3f}")
    print(f"Weights saved to {args.save_dir}/")


# ── Smoke test ────────────────────────────────────────────────────────────────

def smoke_test():
    """Verify shapes and loss run without error."""
    device = torch.device("cpu")
    model  = GateNet().to(device)
    model.eval()

    B = 2
    imgs = torch.rand(B, 3, GateNet.IMG_H, GateNet.IMG_W)
    raw  = model(imgs)
    print(f"Input:  {imgs.shape}")
    print(f"Output: {raw.shape}  (expected B×5×{GateNet.GRID_H}×{GateNet.GRID_W})")
    assert raw.shape == (B, 5, GateNet.GRID_H, GateNet.GRID_W), "Shape mismatch!"

    ann    = [{'center_x': 80.0, 'center_y': 60.0, 'distance': 3.5, 'yaw_relative': 0.2}]
    target = build_target_tensor(ann).unsqueeze(0).expand(B, -1, -1, -1)

    loss = gatenet_loss(raw, target)
    print(f"Loss:   {loss.item():.4f}")
    print("Smoke test passed ✓")


# ── Args ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--save_dir", default="runs/gatenet")
    p.add_argument("--epochs",   type=int,   default=100)
    p.add_argument("--batch",    type=int,   default=64)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--resume",   default="", help="Path to .pt checkpoint")
    p.add_argument("--smoke",    action="store_true", help="Run smoke test and exit")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.smoke:
        smoke_test()
    else:
        train(args)
