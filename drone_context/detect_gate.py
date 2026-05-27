"""
GateNet standalone inference — live cam + bounding box + pose overlay.

Usage:
    python detect_gate.py --cam                    # webcam
    python detect_gate.py --img path/to/img.jpg   # single image
    python detect_gate.py --smoke                  # no model needed

Copy sang laptop: file này + gate_net_best.pt + src/perception/gate_net.py
"""

import argparse
import sys
import os
import math
import time
import textwrap

import numpy as np
import torch
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.perception.gate_net import GateNet

# ── Config ─────────────────────────────────────────────────────────────────────
NET_W, NET_H    = 160, 120
DEFAULT_MODEL   = "runs/gatenet/gate_net_best.pt"
CONF_THRESH     = 0.5

# Colours (BGR)
CLR_BOX    = (0, 220, 0)       # green box
CLR_CENTRE = (0, 200, 255)     # orange dot
CLR_ARROW  = (255, 220, 0)     # cyan arrow
CLR_PANEL  = (15, 15, 15)      # dark panel bg
CLR_TEXT   = (230, 230, 230)   # white text
CLR_LABEL  = (0, 220, 0)       # green label
CLR_WARN   = (0, 60, 220)      # red — no detection


# ── Model ──────────────────────────────────────────────────────────────────────

def load_model(path: str) -> GateNet:
    model = GateNet()
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"[GateNet] Loaded: {path}")
    else:
        print(f"[GateNet] WARNING: {path} not found — random weights (train first)")
    model.eval()
    return model


def preprocess(frame_bgr: np.ndarray) -> torch.Tensor:
    img = cv2.resize(frame_bgr, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)


# ── Drawing ────────────────────────────────────────────────────────────────────

def _rotated_rect_pts(cx, cy, half_w, half_h, angle_rad):
    """Return 4 corner points of a rotated rectangle."""
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    corners = [
        (-half_w, -half_h),
        ( half_w, -half_h),
        ( half_w,  half_h),
        (-half_w,  half_h),
    ]
    pts = []
    for dx, dy in corners:
        rx = cos_a * dx - sin_a * dy + cx
        ry = sin_a * dx + cos_a * dy + cy
        pts.append((int(rx), int(ry)))
    return pts


def draw_pose_panel(canvas: np.ndarray, detections: list[dict],
                    fps: float, lat_ms: float) -> np.ndarray:
    """
    Draw semi-transparent right-side panel with per-gate pose info.
    """
    fh, fw = canvas.shape[:2]
    panel_w = 260
    panel_x = fw - panel_w

    # Semi-transparent dark background
    overlay = canvas.copy()
    cv2.rectangle(overlay, (panel_x, 0), (fw, fh), CLR_PANEL, -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    # Header
    cv2.putText(canvas, "GateNet Pose", (panel_x + 8, 28),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, CLR_LABEL, 1, cv2.LINE_AA)
    cv2.line(canvas, (panel_x, 36), (fw, 36), (60, 60, 60), 1)

    # FPS / latency
    cv2.putText(canvas, f"FPS  {fps:5.1f}", (panel_x + 8, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, CLR_TEXT, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Lat  {lat_ms:5.1f} ms", (panel_x + 8, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, CLR_TEXT, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Det  {len(detections)}", (panel_x + 8, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, CLR_TEXT, 1, cv2.LINE_AA)
    cv2.line(canvas, (panel_x, 108), (fw, 108), (60, 60, 60), 1)

    if not detections:
        cv2.putText(canvas, "No gate", (panel_x + 40, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, CLR_WARN, 2, cv2.LINE_AA)
        return canvas

    for i, det in enumerate(detections[:4]):   # max 4 gates in panel
        y0 = 116 + i * 115
        tag = f"Gate {i+1}"
        cv2.putText(canvas, tag, (panel_x + 8, y0 + 18),
                    cv2.FONT_HERSHEY_DUPLEX, 0.55, CLR_LABEL, 1, cv2.LINE_AA)

        lines = [
            f"  Conf : {det['p']:.3f}",
            f"  cx   : {det['cx_px']:6.1f} px",
            f"  cy   : {det['cy_px']:6.1f} px",
            f"  dist : {det['d_m']:6.2f} m",
            f"  yaw  : {math.degrees(det['o_rad']):+6.1f} deg",
        ]
        for j, line in enumerate(lines):
            cv2.putText(canvas, line, (panel_x + 4, y0 + 36 + j * 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, CLR_TEXT, 1, cv2.LINE_AA)

        if y0 + 115 < fh:
            cv2.line(canvas, (panel_x, y0 + 108), (fw, y0 + 108), (50, 50, 50), 1)

    return canvas


def draw_detections(frame_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw bounding boxes + orientation arrows on the camera frame."""
    vis = frame_bgr.copy()
    fh, fw = vis.shape[:2]

    sx = fw / NET_W
    sy = fh / NET_H

    for i, det in enumerate(detections):
        cx_px = det['cx_px'] * sx
        cy_px = det['cy_px'] * sy
        cx    = int(cx_px)
        cy    = int(cy_px)
        # d_m → pixel box size: gate ~1.5m opening, focal ~80px at 160px wide
        d_px  = max(10, int(80 * 1.5 / max(det['d_m'], 0.1)))
        half  = int(d_px * sx / 2)
        o     = det['o_rad']
        p     = det['p']

        # ── Rotated bounding box ──────────────────────────────────────────────
        pts = _rotated_rect_pts(cx, cy, half, half, o)
        cv2.polylines(vis, [np.array(pts)], isClosed=True,
                      color=CLR_BOX, thickness=2, lineType=cv2.LINE_AA)

        # ── Corner ticks ──────────────────────────────────────────────────────
        tick = max(6, half // 5)
        for (px, py), (nx, ny) in zip(pts, pts[1:] + [pts[0]]):
            dx, dy = nx - px, ny - py
            length = math.hypot(dx, dy) + 1e-6
            tx, ty = int(dx / length * tick), int(dy / length * tick)
            cv2.line(vis, (px, py), (px + tx, py + ty), CLR_BOX, 3)

        # ── Centre dot ───────────────────────────────────────────────────────
        cv2.circle(vis, (cx, cy), 5, CLR_CENTRE, -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 5, (255, 255, 255), 1, lineType=cv2.LINE_AA)

        # ── Orientation arrow ─────────────────────────────────────────────────
        arrow_len = int(half * 0.75)
        tip_x = int(cx + math.cos(o) * arrow_len)
        tip_y = int(cy + math.sin(o) * arrow_len)
        cv2.arrowedLine(vis, (cx, cy), (tip_x, tip_y),
                        CLR_ARROW, 2, tipLength=0.28, line_type=cv2.LINE_AA)

        # ── Label tag ─────────────────────────────────────────────────────────
        label = f"G{i+1} {p:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        lx = max(0, cx - tw // 2)
        ly = max(th + 4, cy - half - 8)
        cv2.rectangle(vis, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 2),
                      (0, 0, 0), -1)
        cv2.putText(vis, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, CLR_LABEL, 1, cv2.LINE_AA)

    return vis


# ── Inference modes ────────────────────────────────────────────────────────────

def run_webcam(model: GateNet, conf: float):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Cannot open webcam (index 0). Try --cam_idx 1")
        return

    # Try to set HD resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    win = "GateNet — Live  (Q to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1100, 620)

    fps_hist = []
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.perf_counter()
        tensor = preprocess(frame)
        with torch.no_grad():
            dets = model.detect(tensor, conf_thresh=conf)[0]
        lat_ms = (time.perf_counter() - t0) * 1000

        fps_hist.append(1000.0 / max(lat_ms, 1.0))
        fps = sum(fps_hist[-30:]) / len(fps_hist[-30:])

        vis = draw_detections(frame, dets)
        vis = draw_pose_panel(vis, dets, fps, lat_ms)

        cv2.imshow(win, vis)
        if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q'), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_image(model: GateNet, img_path: str, conf: float):
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"[!] Cannot read: {img_path}")
        return

    t0 = time.perf_counter()
    tensor = preprocess(frame)
    with torch.no_grad():
        dets = model.detect(tensor, conf_thresh=conf)[0]
    lat_ms = (time.perf_counter() - t0) * 1000

    print(f"\nDetections ({lat_ms:.1f} ms)  conf>{conf}:")
    if dets:
        for i, d in enumerate(dets):
            print(f"  Gate {i+1}: p={d['p']:.3f}  cx={d['cx_px']:.1f}px"
                  f"  cy={d['cy_px']:.1f}px  dist={d['d_m']:.2f}m"
                  f"  yaw={math.degrees(d['o_rad']):+.1f}°")
    else:
        print("  (none)")

    vis = draw_detections(frame, dets)
    vis = draw_pose_panel(vis, dets, fps=0, lat_ms=lat_ms)

    out = img_path.rsplit(".", 1)[0] + "_det.jpg"
    cv2.imwrite(out, vis)
    print(f"Saved: {out}")

    cv2.namedWindow("GateNet", cv2.WINDOW_NORMAL)
    cv2.imshow("GateNet", vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def smoke_test():
    model = GateNet()
    model.eval()
    frame = np.random.randint(60, 200, (480, 1280, 3), dtype=np.uint8)

    # Fake some detections for visual test
    fake_dets = [
        {'p': 0.92, 'cx_px': 320.0, 'cy_px': 200.0, 'd_px': 120.0, 'o_rad': 0.3,  'grid': (4, 6)},
        {'p': 0.71, 'cx_px': 700.0, 'cy_px': 300.0, 'd_px':  80.0, 'o_rad': -0.5, 'grid': (5, 9)},
    ]
    vis = draw_detections(frame, fake_dets)
    vis = draw_pose_panel(vis, fake_dets, fps=45.2, lat_ms=22.1)

    cv2.imwrite("/tmp/gatenet_smoke.jpg", vis)
    print(f"Net input : (1, 3, {NET_H}, {NET_W})")
    print(f"Fake dets : {len(fake_dets)}")
    print(f"Vis shape : {vis.shape}")
    print(f"Saved preview → /tmp/gatenet_smoke.jpg")
    print("Smoke test passed ✓")

    cv2.namedWindow("Smoke", cv2.WINDOW_NORMAL)
    cv2.imshow("Smoke", vis)
    print("Press any key to close...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="GateNet gate detector — live cam with bounding box & pose panel",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("--model",   default=DEFAULT_MODEL, help="Path to .pt weights")
    ap.add_argument("--img",     default="",            help="Path to image file")
    ap.add_argument("--cam",     action="store_true",   help="Use webcam (index 0)")
    ap.add_argument("--cam_idx", type=int, default=0,   help="Webcam device index")
    ap.add_argument("--conf",    type=float, default=CONF_THRESH,
                    help="Confidence threshold (default 0.5)")
    ap.add_argument("--smoke",   action="store_true",
                    help="Visual smoke test — no model or camera needed")
    args = ap.parse_args()

    if args.smoke:
        smoke_test()
    elif args.img:
        run_image(load_model(args.model), args.img, args.conf)
    elif args.cam:
        run_webcam(load_model(args.model), args.conf)
    else:
        ap.print_help()
