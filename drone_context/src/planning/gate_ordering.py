"""Gate Ordering — unordered gate set → ordered sequence for racing.

Strategy: Greedy nearest-neighbor from drone start position.
This is sufficient for unknown tracks per IROS21 — relative gate observations
allow the policy to navigate regardless of track topology.

For competition: scan environment → collect gates via gate_localizer →
call order_gates() → feed as GATE_POSITIONS to AIGPRaceAviary.

Usage:
    from src.planning.gate_ordering import order_gates, build_track

    gates_xyz  = [(x1,y1,z1), (x2,y2,z2), ...]   # unordered
    gate_yaws  = [yaw1, yaw2, ...]                  # yaw per gate
    start_pos  = np.array([sx, sy, sz])

    ordered = order_gates(gates_xyz, gate_yaws, start_pos)
    # ordered: np.ndarray shape (N, 4) = [x, y, z, yaw]
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple


def order_gates(
    positions: List[Tuple[float, float, float]] | np.ndarray,
    yaws:      List[float] | np.ndarray,
    start_pos: np.ndarray,
    closed_loop: bool = True,
) -> np.ndarray:
    """Greedy nearest-neighbor gate ordering from start_pos.

    Args:
        positions:   List of (x, y, z) gate centres (unordered)
        yaws:        Gate yaw angles (radians, world frame)
        start_pos:   Drone starting position (3,)
        closed_loop: If True, compute yaw pointing to next gate (wraps around)

    Returns:
        gates: np.ndarray (N, 4) — [x, y, z, yaw] ordered for racing

    Notes:
        - Greedy NN is O(N²) — fine for N ≤ 20 gates
        - Yaw is recomputed to point from each gate toward the next gate
          (overrides detector yaw for smoother flight)
    """
    positions = np.array(positions, dtype=np.float64)
    yaws      = np.array(yaws,      dtype=np.float64)
    n         = len(positions)

    if n == 0:
        return np.empty((0, 4), dtype=np.float64)
    if n == 1:
        return np.array([[*positions[0], yaws[0]]])

    # Greedy nearest-neighbour starting from start_pos
    visited = [False] * n
    order   = []
    current = start_pos[:2].copy()  # use XY only for ordering

    for _ in range(n):
        best_idx  = -1
        best_dist = float('inf')
        for j in range(n):
            if visited[j]:
                continue
            dist = float(np.linalg.norm(positions[j, :2] - current))
            if dist < best_dist:
                best_dist = dist
                best_idx  = j
        visited[best_idx] = True
        order.append(best_idx)
        current = positions[best_idx, :2]

    ordered_pos  = positions[order]
    ordered_yaws = yaws[order]

    # Recompute yaw: each gate points toward the next gate
    result = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        result[i, :3] = ordered_pos[i]
        if closed_loop:
            nx, ny = ordered_pos[(i + 1) % n, :2]
        else:
            nx, ny = (ordered_pos[i + 1, :2] if i < n - 1 else ordered_pos[i, :2])

        dx, dy = nx - ordered_pos[i, 0], ny - ordered_pos[i, 1]
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            # Stacked gates (same xy) → inherit detector yaw
            result[i, 3] = ordered_yaws[i]
        else:
            result[i, 3] = float(np.arctan2(dy, dx))

    return result


def build_track(gate_estimates, start_pos: np.ndarray,
                min_observations: int = 3) -> np.ndarray:
    """Build racing track from GateEstimate list (output of GateLocalizer).

    Args:
        gate_estimates: List[GateEstimate] from gate_localizer
        start_pos:      Drone start position (3,)
        min_observations: minimum n_obs to include a gate

    Returns:
        track: np.ndarray (N, 4) — [x, y, z, yaw], ordered for racing
               Returns empty array if fewer than 3 gates available.
    """
    reliable = [g for g in gate_estimates if g.n_obs >= min_observations]

    if len(reliable) < 3:
        return np.empty((0, 4), dtype=np.float64)

    positions = [tuple(g.pos) for g in reliable]
    yaws      = [g.yaw for g in reliable]

    return order_gates(positions, yaws, start_pos)


def track_stats(track: np.ndarray) -> dict:
    """Compute basic track geometry statistics."""
    if len(track) == 0:
        return {"n_gates": 0}

    n = len(track)
    seg_lengths = [
        float(np.linalg.norm(track[(i+1) % n, :3] - track[i, :3]))
        for i in range(n)
    ]
    total_length = sum(seg_lengths)
    yaw_changes  = [
        abs(float(((track[(i+1)%n,3] - track[i,3] + np.pi) % (2*np.pi)) - np.pi))
        for i in range(n)
    ]

    return {
        "n_gates":      n,
        "total_length": round(total_length, 2),
        "avg_seg_len":  round(total_length / n, 2),
        "max_turn_deg": round(float(np.degrees(max(yaw_changes))), 1),
        "avg_turn_deg": round(float(np.degrees(np.mean(yaw_changes))), 1),
    }


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    np.random.seed(42)
    # Simulate 8 gates randomly placed
    n = 8
    positions = [(float(np.cos(2*np.pi*i/n)*5 + np.random.randn()*0.3),
                  float(np.sin(2*np.pi*i/n)*5 + np.random.randn()*0.3),
                  1.0) for i in range(n)]
    # Shuffle to simulate unknown ordering
    idx = np.random.permutation(n)
    positions = [positions[i] for i in idx]
    yaws = [0.0] * n

    start = np.array([0.0, 0.0, 1.0])
    track = order_gates(positions, yaws, start, closed_loop=True)
    stats = track_stats(track)

    print(f"Ordered {stats['n_gates']} gates")
    print(f"Total length: {stats['total_length']} m")
    print(f"Avg segment:  {stats['avg_seg_len']} m")
    print(f"Max turn:     {stats['max_turn_deg']}°")
    for i, row in enumerate(track):
        print(f"  Gate {i+1}: ({row[0]:.2f}, {row[1]:.2f}, {row[2]:.2f}) yaw={np.degrees(row[3]):.1f}°")
    print("gate_ordering.py OK")
