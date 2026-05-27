"""
A2RL Gate Detector — Color segmentation approach.

Không cần deep learning. Dựa vào viền LED tím đặc trưng của A2RL gates.

Pipeline:
  BGR → HSV → color threshold → morph clean → contours
  → quad fit → PnP → 3D pose

Usage:
    python detect_a2rl.py --img path/to/frame.png
    python detect_a2rl.py --cam
    python detect_a2rl.py --img frame.png --tune     # HSV trackbar tuning
"""

import argparse
import math
import sys
import time
from src.latency_profiler import LatencyProfiler

import cv2
import numpy as np

# ── Camera intrinsics (fisheye AU-DR / placeholder) ───────────────────────────
# Replace with actual competition camera calibration!
FX, FY = 158.67, 159.61
CX, CY = 80.27, 64.26
# For full-res: scale accordingly → FX*W/160, FX*H/120

# ── Gate geometry (A2RL: 1.5m square inner opening) ──────────────────────────
GATE_SIZE = 1.5   # metres — inner opening side length

# 3D corners of gate in gate frame (centre = origin, Z forward)
# Order: top-left, top-right, bottom-right, bottom-left
GATE_3D = np.array([
    [-GATE_SIZE/2,  GATE_SIZE/2, 0],
    [ GATE_SIZE/2,  GATE_SIZE/2, 0],
    [ GATE_SIZE/2, -GATE_SIZE/2, 0],
    [-GATE_SIZE/2, -GATE_SIZE/2, 0],
], dtype=np.float32)

# ── HSV range for A2RL purple LED ─────────────────────────────────────────────
# Tweak with --tune flag
H_LO, H_HI = 125, 165
S_LO, S_HI =  40, 255
V_LO, V_HI =  80, 255

# ── Visual config ─────────────────────────────────────────────────────────────
CLR_GATE   = (0,   255,   0)    # green outline
CLR_CENTRE = (0,   255, 255)    # cyan dot
CLR_ARROW  = (255, 128,   0)    # orange arrow
CLR_TEXT   = (220, 220, 220)
CLR_WARN   = (0,   80,  255)
PANEL_W    = 280


# ── Auto HSV calibration ──────────────────────────────────────────────────────

def auto_calibrate_hsv(bgr: np.ndarray,
                       s_min: int = 60,
                       v_min: int = 80,
                       hue_margin: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """
    Tự động tìm HSV range của màu LED nổi bật nhất trong ảnh.

    Cách làm:
      1. Lọc pixel có S > s_min VÀ V > v_min (bão hòa + sáng)
      2. Vẽ histogram Hue của những pixel đó
      3. Tìm peak → đó là màu LED chủ đạo
      4. Trả về [H_peak - margin, H_peak + margin] làm range

    Returns:
        (lower, upper): numpy arrays cho cv2.inRange
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Mask pixel bão hòa + sáng
    bright_sat = (s.astype(np.int32) > s_min) & (v.astype(np.int32) > v_min)
    hues = h[bright_sat]

    if len(hues) < 50:
        # Quá ít pixel → fallback về purple default
        print("[AutoHSV] Không đủ pixel sáng, dùng default purple range")
        return (np.array([H_LO, S_LO, V_LO], dtype=np.uint8),
                np.array([H_HI, S_HI, V_HI], dtype=np.uint8))

    # Histogram Hue (0-179)
    hist = np.bincount(hues.astype(np.int32), minlength=180).astype(np.float32)

    # Smooth histogram để tránh nhiễu
    kernel = np.ones(7, np.float32) / 7
    hist_smooth = np.convolve(hist, kernel, mode='same')

    # Tìm peak cao nhất (bỏ qua vùng gần 0 = đỏ/skin)
    # Ưu tiên tìm trong vùng màu đặc biệt (không phải xanh lá phổ biến)
    # Loại bỏ vùng xanh lá (H=40-80) vì dễ bị background
    hist_masked = hist_smooth.copy()
    hist_masked[40:80] *= 0.2   # suppress xanh lá

    peak_hue = int(np.argmax(hist_masked))

    # Tính std của hues xung quanh peak để xác định margin tự động
    peak_mask = np.abs(hues.astype(np.int32) - peak_hue) < hue_margin
    if peak_mask.sum() > 10:
        peak_hues = hues[peak_mask]
        std_h = int(np.std(peak_hues)) + 5
        margin = max(hue_margin, min(std_h, 25))
    else:
        margin = hue_margin

    h_lo = max(0,   peak_hue - margin)
    h_hi = min(179, peak_hue + margin)

    # Tính S, V thresholds từ pixel trong range đó
    in_range = (h.astype(np.int32) >= h_lo) & \
               (h.astype(np.int32) <= h_hi) & bright_sat
    if in_range.sum() > 20:
        s_vals = s[in_range]
        v_vals = v[in_range]
        s_lo_auto = max(30, int(np.percentile(s_vals, 10)))
        v_lo_auto = max(50, int(np.percentile(v_vals, 10)))
    else:
        s_lo_auto, v_lo_auto = s_min, v_min

    lower = np.array([h_lo, s_lo_auto, v_lo_auto], dtype=np.uint8)
    upper = np.array([h_hi, 255,        255       ], dtype=np.uint8)

    print(f"[AutoHSV] Peak hue={peak_hue}  "
          f"H:[{h_lo}-{h_hi}]  S>={s_lo_auto}  V>={v_lo_auto}  "
          f"({in_range.sum()} px matched)")
    return lower, upper


# ── Color segmentation ────────────────────────────────────────────────────────

def segment_purple(bgr: np.ndarray,
                   lower: np.ndarray | None = None,
                   upper: np.ndarray | None = None) -> np.ndarray:
    """Return binary mask of LED pixels.

    Nếu lower/upper là None → dùng default H_LO/H_HI constants.
    Nếu được truyền vào (từ auto_calibrate_hsv) → dùng trực tiếp.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    if lower is None:
        lower = np.array([H_LO, S_LO, V_LO], dtype=np.uint8)
    if upper is None:
        upper = np.array([H_HI, S_HI, V_HI], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    # Hue wrap-around (cho màu đỏ-tím gần H=0)
    if lower[0] > 10:
        lo2 = np.array([0,         lower[1], lower[2]], dtype=np.uint8)
        hi2 = np.array([max(0, lower[0]-160), upper[1], upper[2]], dtype=np.uint8)
        if hi2[0] > 0:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo2, hi2))

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k7)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3)
    return mask


# ── Gate detection from mask ──────────────────────────────────────────────────

def detect_gates(mask: np.ndarray, img_h: int, img_w: int,
                 min_area: int = 500) -> list[dict]:
    """
    Find gate candidates from binary mask.

    Returns list of dicts:
      { 'quad': (4,2) int array of corners,
        'cx': float, 'cy': float,
        'area': float,
        'aspect': float }
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    gates = []
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        # Fit rotated rectangle
        rect = cv2.minAreaRect(cnt)
        box  = cv2.boxPoints(rect).astype(np.int32)

        (cx, cy), (w, h), angle = rect
        if w < 1 or h < 1:
            continue
        aspect = max(w, h) / (min(w, h) + 1e-6)
        if aspect > 4.0:    # too thin → probably a post, not a gate face
            continue

        # Approximate polygon to find proper quad
        peri  = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

        quad = box   # fallback: bounding rect
        if len(approx) == 4:
            quad = approx.reshape(4, 2)

        gates.append({
            'quad':   quad,
            'cx':     float(cx),
            'cy':     float(cy),
            'area':   area,
            'aspect': aspect,
            'w_px':   max(w, h),    # apparent gate size in pixels
        })

    # Sort by area descending (largest / closest first)
    gates.sort(key=lambda g: g['area'], reverse=True)
    return gates


# ── Distance estimate from apparent size ─────────────────────────────────────

def estimate_distance(w_px: float, fx: float = FX,
                      gate_m: float = GATE_SIZE) -> float:
    """Estimate gate distance from apparent pixel width."""
    if w_px < 1:
        return float('inf')
    return fx * gate_m / w_px


# ── PnP pose from quad corners ────────────────────────────────────────────────

def solve_pnp(quad: np.ndarray, fx: float, fy: float,
              cx: float, cy: float) -> dict | None:
    """
    Solve PnP given 4 corner points (image) and known 3D gate corners.

    Returns dict with rvec, tvec, distance_m, yaw_deg or None on failure.
    """
    if quad is None or len(quad) != 4:
        return None

    pts2d = quad.astype(np.float32)

    # Order corners: top-left, top-right, bottom-right, bottom-left
    # Sort by y then x to match GATE_3D order
    pts2d = pts2d[np.argsort(pts2d[:, 1])]   # sort by y
    top    = pts2d[:2][np.argsort(pts2d[:2, 0])]   # sort top two by x
    bottom = pts2d[2:][np.argsort(pts2d[2:, 0])]   # sort bottom two by x
    pts2d  = np.vstack([top, bottom[::-1]])          # TL TR BR BL

    K = np.array([[fx, 0, cx],
                  [0, fy, cy],
                  [0,  0,  1]], dtype=np.float32)
    dist_coeffs = np.zeros(5, dtype=np.float32)

    ok, rvec, tvec = cv2.solvePnP(
        GATE_3D, pts2d, K, dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    if not ok:
        return None

    dist_m = float(np.linalg.norm(tvec))
    tx, ty, tz = float(tvec[0]), float(tvec[1]), float(tvec[2])

    # Euler angles from rotation matrix
    R, _   = cv2.Rodrigues(rvec)
    # yaw (Z), pitch (Y), roll (X) — ZYX convention
    yaw_rad   = math.atan2(R[1, 0], R[0, 0])
    pitch_rad = math.atan2(-R[2, 0], math.sqrt(R[2,1]**2 + R[2,2]**2))
    roll_rad  = math.atan2(R[2, 1], R[2, 2])

    return {
        'rvec':      rvec,
        'tvec':      tvec,
        'dist_m':    dist_m,
        'tx':        tx, 'ty': ty, 'tz': tz,
        'yaw_deg':   math.degrees(yaw_rad),
        'pitch_deg': math.degrees(pitch_rad),
        'roll_deg':  math.degrees(roll_rad),
    }


# ── Drawing ───────────────────────────────────────────────────────────────────

def draw_gates(bgr: np.ndarray, gates: list[dict],
               fx: float, fy: float, pcx: float, pcy: float) -> np.ndarray:
    vis = bgr.copy()
    fh, fw = vis.shape[:2]

    # Scale intrinsics if image size != 160×120
    sx = fw / 160.0
    sy = fh / 120.0
    fx_ = fx * sx;  fy_ = fy * sy
    cx_ = pcx * sx; cy_ = pcy * sy

    K = np.array([[fx_, 0, cx_], [0, fy_, cy_], [0, 0, 1]], dtype=np.float32)
    dist_coeffs = np.zeros(5, dtype=np.float32)

    for i, g in enumerate(gates[:6]):
        quad = g['quad']
        cx_i = int(g['cx'])
        cy_i = int(g['cy'])
        color = [CLR_GATE, (0,200,255), (255,128,0),
                 (180,0,255), (0,255,128), (255,0,128)][i % 6]

        # Outline
        cv2.polylines(vis, [quad], isClosed=True,
                      color=color, thickness=2, lineType=cv2.LINE_AA)

        # Corner dots + numbers
        for j, pt in enumerate(quad):
            cv2.circle(vis, tuple(pt.astype(int)), 5, color, -1)
            cv2.putText(vis, str(j), (pt[0]+4, pt[1]-4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255,255,255), 1)

        # Centre crosshair
        cv2.circle(vis, (cx_i, cy_i), 6, CLR_CENTRE, -1)
        cv2.line(vis, (cx_i-10, cy_i), (cx_i+10, cy_i), CLR_CENTRE, 1)
        cv2.line(vis, (cx_i, cy_i-10), (cx_i, cy_i+10), CLR_CENTRE, 1)

        # PnP pose
        dist_approx = estimate_distance(g['w_px'], fx_, GATE_SIZE)
        pose = solve_pnp(quad if len(quad) == 4 else None, fx_, fy_, cx_, cy_)

        if pose:
            # ── Draw 3D axes on gate ──────────────────────────────────────────
            try:
                axis_len = GATE_SIZE * 0.5
                cv2.drawFrameAxes(vis, K, dist_coeffs,
                                  pose['rvec'], pose['tvec'], axis_len)
            except Exception:
                pass  # older OpenCV may not have drawFrameAxes

            dist_m = pose['dist_m']
            yaw    = pose['yaw_deg']
            pitch  = pose['pitch_deg']
            label  = f"G{i+1}  {dist_m:.2f}m  yaw={yaw:+.0f}°"
        else:
            dist_m = dist_approx
            label  = f"G{i+1}  ~{dist_m:.2f}m  (no PnP)"

        # Label above gate
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        lx = max(0, min(cx_i - tw//2, fw - tw - 4))
        ly = max(18, cy_i - int(g['w_px']/2) - 6)
        cv2.rectangle(vis, (lx-2, ly-14), (lx+tw+2, ly+2), (0,0,0), -1)
        cv2.putText(vis, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)

    return vis


def draw_panel(canvas: np.ndarray, gates: list[dict],
               fps: float, lat_ms: float,
               fx: float, fy: float, pcx: float, pcy: float) -> np.ndarray:
    fh, fw = canvas.shape[:2]
    panel_x = fw - PANEL_W
    sx = (fw - PANEL_W) / 160.0
    sy = fh / 120.0
    fx_ = fx * sx;  fy_ = fy * sy
    cx_ = pcx * sx; cy_ = pcy * sy

    # Semi-transparent panel
    overlay = canvas.copy()
    cv2.rectangle(overlay, (panel_x, 0), (fw, fh), (20, 20, 20), -1)
    canvas = cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0)

    cv2.putText(canvas, "A2RL Gate Detector", (panel_x + 8, 22),
                cv2.FONT_HERSHEY_DUPLEX, 0.52, (100, 220, 100), 1)
    cv2.putText(canvas, f"FPS  {fps:5.1f}", (panel_x + 8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, CLR_TEXT, 1)
    cv2.putText(canvas, f"Lat  {lat_ms:5.1f} ms", (panel_x + 8, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, CLR_TEXT, 1)
    cv2.putText(canvas, f"Det  {len(gates)}", (panel_x + 8, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, CLR_TEXT, 1)
    cv2.line(canvas, (panel_x, 98), (fw, 98), (60, 60, 60), 1)

    if not gates:
        cv2.putText(canvas, "No gate", (panel_x + 50, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, CLR_WARN, 2)
        return canvas

    for i, g in enumerate(gates[:3]):
        y0 = 106 + i * 130
        dist_approx = estimate_distance(g['w_px'], fx_, GATE_SIZE)
        pose = solve_pnp(g['quad'] if len(g['quad']) == 4 else None,
                         fx_, fy_, cx_, cy_)

        tag_color = [CLR_GATE, (0,200,255), (255,128,0)][i]
        cv2.putText(canvas, f"Gate {i+1}", (panel_x + 8, y0 + 16),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, tag_color, 1)

        if pose:
            pnp_tag = "(PnP)"
            dist_m  = pose['dist_m']
            lines = [
                f"  dist : {dist_m:6.2f} m  {pnp_tag}",
                f"  tx   : {pose['tx']:+6.2f} m",
                f"  ty   : {pose['ty']:+6.2f} m",
                f"  tz   : {pose['tz']:+6.2f} m",
                f"  yaw  : {pose['yaw_deg']:+6.1f} deg",
                f"  pitch: {pose['pitch_deg']:+6.1f} deg",
                f"  roll : {pose['roll_deg']:+6.1f} deg",
            ]
        else:
            dist_m = dist_approx
            lines = [
                f"  dist : {dist_m:6.2f} m  (approx)",
                f"  cx   : {g['cx']:6.1f} px",
                f"  cy   : {g['cy']:6.1f} px",
                "  PnP  : failed (need 4 pts)",
            ]

        for j, line in enumerate(lines):
            cv2.putText(canvas, line, (panel_x + 4, y0 + 32 + j * 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, CLR_TEXT, 1)
        if y0 + 130 < fh:
            cv2.line(canvas, (panel_x, y0 + 122), (fw, y0 + 122), (50,50,50), 1)

    return canvas


# ── Tuning mode with trackbars ────────────────────────────────────────────────

def tune_mode(img_path: str):
    bgr = cv2.imread(img_path)
    if bgr is None:
        print(f"Cannot open {img_path}")
        return

    cv2.namedWindow("Tune HSV", cv2.WINDOW_NORMAL)
    cv2.createTrackbar("H lo", "Tune HSV", H_LO, 179, lambda x: None)
    cv2.createTrackbar("H hi", "Tune HSV", H_HI, 179, lambda x: None)
    cv2.createTrackbar("S lo", "Tune HSV", S_LO, 255, lambda x: None)
    cv2.createTrackbar("S hi", "Tune HSV", S_HI, 255, lambda x: None)
    cv2.createTrackbar("V lo", "Tune HSV", V_LO, 255, lambda x: None)
    cv2.createTrackbar("V hi", "Tune HSV", V_HI, 255, lambda x: None)
    cv2.createTrackbar("MinArea", "Tune HSV", 500, 5000, lambda x: None)

    while True:
        h_lo = cv2.getTrackbarPos("H lo", "Tune HSV")
        h_hi = cv2.getTrackbarPos("H hi", "Tune HSV")
        s_lo = cv2.getTrackbarPos("S lo", "Tune HSV")
        s_hi = cv2.getTrackbarPos("S hi", "Tune HSV")
        v_lo = cv2.getTrackbarPos("V lo", "Tune HSV")
        v_hi = cv2.getTrackbarPos("V hi", "Tune HSV")
        min_a = cv2.getTrackbarPos("MinArea", "Tune HSV")

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,
                           np.array([h_lo, s_lo, v_lo]),
                           np.array([h_hi, s_hi, v_hi]))
        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k7)

        fh, fw = bgr.shape[:2]
        gates = detect_gates(mask, fh, fw, min_area=min_a)
        vis = draw_gates(bgr, gates, FX, FY, CX, CY)

        # Stack original | mask | detection
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        out = np.hstack([
            cv2.resize(vis,      (fw, fh)),
            cv2.resize(mask_bgr, (fw, fh)),
        ])
        cv2.imshow("Tune HSV", out)

        print(f"\rH:[{h_lo}-{h_hi}] S:[{s_lo}-{s_hi}] V:[{v_lo}-{v_hi}]"
              f"  Gates:{len(gates)}    ", end="")

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            print(f"\n\nCopy these values into detect_a2rl.py:")
            print(f"H_LO, H_HI = {h_lo}, {h_hi}")
            print(f"S_LO, S_HI = {s_lo}, {s_hi}")
            print(f"V_LO, V_HI = {v_lo}, {v_hi}")

    cv2.destroyAllWindows()


# ── Main runners ──────────────────────────────────────────────────────────────

@LatencyProfiler.profile("A2RL_run_image")
def run_image(img_path: str, auto: bool = True):
    bgr = cv2.imread(img_path)
    if bgr is None:
        print(f"Cannot open {img_path}")
        return

    fh, fw = bgr.shape[:2]
    t0    = time.perf_counter()

    # Auto-calibrate HSV từ ảnh này
    lower, upper = auto_calibrate_hsv(bgr) if auto else (None, None)

    mask  = segment_purple(bgr, lower, upper)
    gates = detect_gates(mask, fh, fw)
    lat   = (time.perf_counter() - t0) * 1000

    vis = draw_gates(bgr, gates, FX, FY, CX, CY)
    vis = draw_panel(vis, gates, fps=0.0, lat_ms=lat,
                     fx=FX, fy=FY, pcx=CX, pcy=CY)

    # Show mask side by side
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    panel_x  = fw
    mask_col  = cv2.resize(mask_bgr, (fw, fh))

    print(f"Detected {len(gates)} gate(s)  |  lat={lat:.1f}ms")
    for i, g in enumerate(gates):
        sx = fw / 160.0
        dist = estimate_distance(g['w_px'], FX * sx, GATE_SIZE)
        print(f"  Gate {i+1}: cx={g['cx']:.0f} cy={g['cy']:.0f} "
              f"dist≈{dist:.2f}m  area={g['area']:.0f}px²")

    cv2.imshow("A2RL Detection", vis)
    cv2.imshow("Purple Mask",    mask_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    print("Press Q to quit, S to save frame, R to recalibrate color")
    prev     = time.perf_counter()
    fps      = 0.0
    frame_id = 0
    lower, upper = None, None   # auto-calibrate on first frame

    while True:
        ret, bgr = cap.read()
        if not ret:
            break

        fh, fw = bgr.shape[:2]
        t0 = time.perf_counter()

        # Calibrate on first frame or when user presses R
        if lower is None:
            lower, upper = auto_calibrate_hsv(bgr)

        mask  = segment_purple(bgr, lower, upper)
        gates = detect_gates(mask, fh, fw)
        lat   = (time.perf_counter() - t0) * 1000

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now

        vis = draw_gates(bgr, gates, FX, FY, CX, CY)
        vis = draw_panel(vis, gates, fps=fps, lat_ms=lat,
                         fx=FX, fy=FY, pcx=CX, pcy=CY)

        cv2.imshow("A2RL Gate Detector", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            path = f"/tmp/a2rl_frame_{frame_id:04d}.png"
            cv2.imwrite(path, bgr)
            print(f"Saved {path}")
            frame_id += 1
        if key == ord('r'):
            print("Recalibrating color...")
            lower, upper = auto_calibrate_hsv(bgr)

    cap.release()
    cv2.destroyAllWindows()


# ── Entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--img", help="Path to image file")
    g.add_argument("--cam", action="store_true", help="Live webcam")
    p.add_argument("--tune", action="store_true",
                   help="Interactive HSV tuning (requires --img)")
    p.add_argument("--calib", help="Path to camera calibration JSON file (fx, fy, cx, cy)", default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.calib:
        import json
        try:
            with open(args.calib, 'r') as f:
                calib = json.load(f)
                FX = calib.get('fx', FX)
                FY = calib.get('fy', FY)
                CX = calib.get('cx', CX)
                CY = calib.get('cy', CY)
                print(f"Loaded calibration: FX={FX}, FY={FY}, CX={CX}, CY={CY}")
        except Exception as e:
            print(f"Failed to load calibration file: {e}")
    if args.tune and args.img:
        tune_mode(args.img)
    elif args.img:
        run_image(args.img)
        LatencyProfiler.report()
    else:
        run_webcam()
