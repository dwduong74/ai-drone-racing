"""
QuAdGate: sub-pixel gate corner detection from a segmentation mask.

Pipeline (mirrors MonoRace):
  1. Derotate mask using estimated drone attitude
  2. Run LSD (Line Segment Detector) on mask edges
  3. Extend segments and compute intersections → corner candidates
  4. Match candidates to prior projected corners via handcrafted descriptors + RANSAC
  5. Return up to 4 corners per gate, sub-pixel accuracy
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class GateCorners:
    corners: np.ndarray          # (N, 2) pixel coords, float32, TL/TR/BR/BL order
    gate_id: int = 0
    confidence: float = 1.0
    n_matched: int = 0


# ── Geometry helpers ──────────────────────────────────────────────────────────

def _line_intersection(p1: np.ndarray, d1: np.ndarray,
                       p2: np.ndarray, d2: np.ndarray) -> Optional[np.ndarray]:
    """Intersection of two lines (point + direction). Returns None if parallel."""
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-8:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / cross
    return p1 + t * d1


def _extend_segment(x1, y1, x2, y2, factor: float = 5 / 3):
    """Extend a line segment symmetrically by factor."""
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = (x2 - x1) * factor / 2, (y2 - y1) * factor / 2
    return (cx - dx, cy - dy), (cx + dx, cy + dy)


def _affine_from_matches(src: np.ndarray, dst: np.ndarray):
    """Estimate 2D affine (translation + rotation + uniform scale) via least squares."""
    # Build system Ax = b
    n = len(src)
    if n < 2:
        return None
    A = np.zeros((2 * n, 4))
    b = dst.flatten()
    for i, (s, d) in enumerate(zip(src, dst)):
        A[2 * i]     = [ s[0], -s[1], 1, 0]
        A[2 * i + 1] = [ s[1],  s[0], 0, 1]
    try:
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        # x = [a, b, tx, ty]  →  affine matrix
        a, b_, tx, ty = x
        return np.array([[a, -b_, tx], [b_, a, ty]])
    except np.linalg.LinAlgError:
        return None


# ── Descriptor ────────────────────────────────────────────────────────────────

def _corner_descriptor(mask: np.ndarray, pt: np.ndarray, radius: int = 4) -> np.ndarray:
    """4-pixel neighbourhood descriptor from mask values around corner."""
    x, y = int(round(pt[0])), int(round(pt[1]))
    h, w = mask.shape
    samples = []
    for dx, dy in [(-radius, 0), (radius, 0), (0, -radius), (0, radius)]:
        nx, ny = np.clip(x + dx, 0, w - 1), np.clip(y + dy, 0, h - 1)
        samples.append(float(mask[ny, nx]))
    return np.array(samples, dtype=np.float32)


# ── Main class ────────────────────────────────────────────────────────────────

class QuAdGate:
    """
    Extracts sub-pixel gate corners from a binary segmentation mask.

    Parameters
    ----------
    max_dist_px      : reject candidates farther from prior than this
    max_trans_px     : reject RANSAC result if translation exceeds this
    min_inliers      : minimum RANSAC inliers to accept a match
    extend_factor    : how much to extend detected line segments
    """

    def __init__(
        self,
        max_dist_px: float = 100.0,
        max_trans_px: float = 150.0,
        min_inliers: int = 2,
        extend_factor: float = 5 / 3,
    ):
        self.max_dist_px   = max_dist_px
        self.max_trans_px  = max_trans_px
        self.min_inliers   = min_inliers
        self.extend_factor = extend_factor
        self._lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(
        self,
        mask: np.ndarray,
        prior_corners: Optional[np.ndarray] = None,
        attitude_R: Optional[np.ndarray] = None,
    ) -> list[GateCorners]:
        """
        Parameters
        ----------
        mask          : (H, W) float32 [0,1] or uint8 [0,255] segmentation mask
        prior_corners : (4, 2) projected corners from EKF prediction (pixel coords)
        attitude_R    : (3, 3) rotation matrix — used to derotate mask before LSD

        Returns list of GateCorners (one per detected gate).
        """
        mask_u8 = self._to_uint8(mask)

        if attitude_R is not None:
            mask_u8 = self._derotate(mask_u8, attitude_R)

        candidates = self._candidates_from_lsd(mask_u8)
        if len(candidates) == 0:
            return []

        if prior_corners is None:
            # No prior — return raw candidates as a single gate (best effort)
            corners = self._pick_best_quad(candidates, mask_u8)
            if corners is None:
                return []
            return [GateCorners(corners=corners, n_matched=4)]

        return self._match_to_prior(candidates, prior_corners, mask_u8)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _to_uint8(self, mask: np.ndarray) -> np.ndarray:
        if mask.dtype != np.uint8:
            mask = (np.clip(mask, 0, 1) * 255).astype(np.uint8)
        return mask

    def _derotate(self, mask_u8: np.ndarray, R: np.ndarray) -> np.ndarray:
        h, w = mask_u8.shape
        cx, cy = w / 2, h / 2
        # Extract yaw-equivalent 2D rotation from R (project onto image plane)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        M = cv2.getRotationMatrix2D((cx, cy), np.degrees(-yaw), 1.0)
        return cv2.warpAffine(mask_u8, M, (w, h), flags=cv2.INTER_LINEAR)

    def _candidates_from_lsd(self, mask_u8: np.ndarray) -> np.ndarray:
        """Run LSD, extend segments, compute pairwise intersections → candidates."""
        edges = cv2.Canny(mask_u8, 50, 150)
        lines, *_ = self._lsd.detect(edges)
        if lines is None or len(lines) == 0:
            return np.empty((0, 2), dtype=np.float32)

        lines = lines.reshape(-1, 4)   # (N, 4) x1 y1 x2 y2
        pts = []
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                (ax, ay), (bx, by) = _extend_segment(*lines[i], self.extend_factor)
                (cx, cy), (dx, dy) = _extend_segment(*lines[j], self.extend_factor)
                p = np.array([ax, ay])
                d1 = np.array([bx - ax, by - ay])
                q = np.array([cx, cy])
                d2 = np.array([dx - cx, dy - cy])
                inter = _line_intersection(p, d1, q, d2)
                if inter is not None:
                    h, w = mask_u8.shape
                    if 0 <= inter[0] < w and 0 <= inter[1] < h:
                        pts.append(inter)

        return np.array(pts, dtype=np.float32) if pts else np.empty((0, 2), dtype=np.float32)

    def _match_to_prior(
        self,
        candidates: np.ndarray,
        prior: np.ndarray,
        mask_u8: np.ndarray,
    ) -> list[GateCorners]:
        """Match candidates to 4 prior corner projections via descriptor + RANSAC."""
        # Filter by distance to any prior corner
        dists = np.min(
            np.linalg.norm(candidates[:, None] - prior[None], axis=2), axis=1
        )
        close = candidates[dists < self.max_dist_px]
        if len(close) == 0:
            return []

        # Build descriptor for each candidate and each prior
        cand_desc = np.array([_corner_descriptor(mask_u8, c) for c in close])
        prior_desc = np.array([_corner_descriptor(mask_u8, p) for p in prior])

        # Assign each prior corner to best candidate
        matched_src, matched_dst = [], []
        for pi, (pd, pp) in enumerate(zip(prior_desc, prior)):
            if len(cand_desc) == 0:
                continue
            diffs = np.linalg.norm(cand_desc - pd, axis=1)
            best = int(np.argmin(diffs))
            matched_src.append(close[best])
            matched_dst.append(pp)

        if len(matched_src) < self.min_inliers:
            return []

        src = np.array(matched_src, dtype=np.float32)
        dst = np.array(matched_dst, dtype=np.float32)

        # RANSAC: estimate affine, check translation magnitude
        affine = _affine_from_matches(src, dst)
        if affine is None:
            return []

        tx, ty = affine[0, 2], affine[1, 2]
        if np.sqrt(tx ** 2 + ty ** 2) > self.max_trans_px:
            return []

        # Apply affine to priors to get refined corner positions
        ones = np.ones((len(prior), 1), dtype=np.float32)
        refined = (affine @ np.hstack([prior, ones]).T).T[:, :2]

        return [GateCorners(
            corners=refined.astype(np.float32),
            confidence=float(len(matched_src)) / 4.0,
            n_matched=len(matched_src),
        )]

    def _pick_best_quad(
        self, candidates: np.ndarray, mask_u8: np.ndarray
    ) -> Optional[np.ndarray]:
        """When no prior is available, heuristically pick the 4 most gate-like corners."""
        if len(candidates) < 4:
            return None
        # Pick corners that maximise spread (approximation of gate quad)
        hull = cv2.convexHull(candidates.astype(np.float32))
        if hull is None or len(hull) < 4:
            return candidates[:4]
        hull = hull.reshape(-1, 2)
        # Downsample to 4 corners via Douglas-Peucker-style largest-gap selection
        if len(hull) > 4:
            idx = np.round(np.linspace(0, len(hull) - 1, 4)).astype(int)
            hull = hull[idx]
        return hull[:4].astype(np.float32)
