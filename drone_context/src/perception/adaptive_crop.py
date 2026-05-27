"""
Adaptive cropping: project predicted gate corners into image, select a tight
384×384 region that keeps the gate centred.  Processes ~30% of raw pixels
while improving corner detection vs full-image resize (MonoRace).
"""

from __future__ import annotations

import numpy as np
import cv2
from typing import Optional


def project_gate_corners(
    gate_pos_world: np.ndarray,   # (3,) gate centre in world frame
    gate_size: float,             # metres, inner opening
    K: np.ndarray,                # (3, 3) camera intrinsics
    T_cam_world: np.ndarray,      # (4, 4) camera extrinsic (world→camera)
) -> np.ndarray:
    """
    Project 4 gate corners into pixel coordinates.
    Gate lies in a vertical plane perpendicular to the track direction.
    Returns (4, 2) float32 corners [TL, TR, BR, BL].
    """
    half = gate_size / 2.0
    # Gate corners relative to gate centre (in gate frame, then rotate to world)
    offsets = np.array([
        [-half,  half, 0],   # TL
        [ half,  half, 0],   # TR
        [ half, -half, 0],   # BR
        [-half, -half, 0],   # BL
    ], dtype=np.float64)

    # Transform corners to camera frame
    R = T_cam_world[:3, :3]
    t = T_cam_world[:3, 3]
    corners_cam = (R @ (gate_pos_world + offsets).T).T + t  # (4, 3)

    # Perspective projection
    projected = (K @ corners_cam.T).T          # (4, 3)
    pixels = projected[:, :2] / projected[:, 2:3]
    return pixels.astype(np.float32)


class AdaptiveCrop:
    """
    Predicts where the target gate will appear in the image and returns
    a 384×384 crop centred on that region.

    Usage
    -----
    crop = AdaptiveCrop(K, crop_size=384, margin=1.3)
    img_crop, offset_xy = crop(frame, gate_corners_px)
    # After processing, map detected pixel back to full frame:
    full_px = detected_px + offset_xy
    """

    def __init__(
        self,
        K: np.ndarray,
        crop_size: int = 384,
        margin: float = 1.4,
        img_w: int = 820,
        img_h: int = 616,
    ):
        self.K = K
        self.crop_size = crop_size
        self.margin = margin
        self.img_w = img_w
        self.img_h = img_h

    def __call__(
        self,
        frame: np.ndarray,
        gate_corners_px: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        crop      : (crop_size, crop_size, 3) uint8
        offset_xy : (2,) top-left pixel offset in the original frame
        """
        if gate_corners_px is None or len(gate_corners_px) == 0:
            return self._centre_crop(frame)

        corners = np.clip(gate_corners_px, 0, [self.img_w, self.img_h])
        cx = float(corners[:, 0].mean())
        cy = float(corners[:, 1].mean())
        span = max(
            corners[:, 0].max() - corners[:, 0].min(),
            corners[:, 1].max() - corners[:, 1].min(),
        ) * self.margin
        half = max(span / 2, self.crop_size / 2)

        x0 = int(np.clip(cx - half, 0, self.img_w - self.crop_size))
        y0 = int(np.clip(cy - half, 0, self.img_h - self.crop_size))

        crop = frame[y0: y0 + self.crop_size, x0: x0 + self.crop_size]
        # Ensure exact size (edge case when frame is smaller than crop_size)
        if crop.shape[0] != self.crop_size or crop.shape[1] != self.crop_size:
            crop = cv2.resize(crop, (self.crop_size, self.crop_size))
            x0, y0 = 0, 0

        return crop, np.array([x0, y0], dtype=np.float32)

    def _centre_crop(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        x0 = max((w - self.crop_size) // 2, 0)
        y0 = max((h - self.crop_size) // 2, 0)
        crop = frame[y0: y0 + self.crop_size, x0: x0 + self.crop_size]
        if crop.shape[0] != self.crop_size or crop.shape[1] != self.crop_size:
            crop = cv2.resize(frame, (self.crop_size, self.crop_size))
            x0, y0 = 0, 0
        return crop, np.array([x0, y0], dtype=np.float32)

    def map_to_full(self, px_in_crop: np.ndarray, offset_xy: np.ndarray) -> np.ndarray:
        """Map detected pixels from crop space back to full-frame space."""
        return px_in_crop + offset_xy
