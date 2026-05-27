# Observation Space — v2 (Spherical Gate Coords)

**Source:** IROS21_Yunlong + RSS24_Geles  
**File:** `gym-pybullet-drones/gym_pybullet_drones/envs/AIGPRaceAviary.py::_computeObs()`

---

## Layout (25-dim × 2 frame stack = 50-dim total)

| Index | Dims | Name | Description |
|-------|------|------|-------------|
| 0:3 | 3 | `gyro_body` | Angular velocity in body frame (rad/s) |
| 3:7 | 4 | `quaternion` | Orientation quaternion (w, x, y, z) |
| 7:10 | 3 | `vel_body` | Linear velocity in body frame (m/s) |
| 10:13 | 3 | `gate1_sph` | Current gate in spherical: `(r/10, θ, φ)` |
| 13 | 1 | `gate1_yaw_err` | Heading error to current gate (rad) |
| 14:17 | 3 | `gate2_sph` | Next gate in spherical: `(r/10, θ, φ)` |
| 17 | 1 | `gate2_yaw_err` | Heading error to next gate (rad) |
| 18:22 | 4 | `prev_action` | Previous action (for smoothness learning) |
| 22 | 1 | `vel_magnitude` | Speed / MAX_SPEED (0–1 normalized) |
| 23:25 | 2 | `gate_idx_enc` | Sine/cosine encoding of gate index |

**Frame stack:** `[obs_curr, obs_prev]` — 50-dim total

---

## Spherical Gate Coordinate Definition

```
rel = R_inv @ (gate_pos - drone_pos)   # relative position in body frame
r   = ||rel||                           # distance (metres)
θ   = atan2(rel_y, rel_x)              # azimuth [-π, π]
φ   = arcsin(rel_z / r)                # elevation [-π/2, π/2]
```

Observation encodes `r/10` (normalised) to keep scale consistent.

---

## Why Spherical Coordinates?

**Cartesian relative position** `[dx, dy, dz]`:
- Scale varies: gate at 1m vs 10m has very different magnitudes
- No explicit direction encoding

**Spherical `(r, θ, φ)`**:
- `r` → how far (scales naturally)
- `θ` → which way to turn (azimuth)
- `φ` → altitude adjustment needed
- **Generalizes across track shapes**: same angular representation regardless of track layout
- **Unknown track compatible**: IROS21 showed this enables zero-shot transfer to unseen tracks

---

## Gate Index Encoding (RSS24_Geles style)

```python
ic = current_gate_idx + continuous_fraction
gate_enc = [sin(2π·ic/n_gates), cos(2π·ic/n_gates)]
```

This gives the policy a periodic sense of "where in the lap" it is, enabling multi-lap behaviour without discontinuities at gate 0 ↔ gate N.

---

## Asymmetric Critic Extension (+20-dim privileged)

When `use_asym=True`, `AsymmetricWrapper` appends a 20-dim privileged state:

| Index | Dims | Name |
|-------|------|------|
| 50:53 | 3 | `pos_world` — exact drone position |
| 53:56 | 3 | `vel_world` — velocity in world frame |
| 56:60 | 4 | `quaternion` — duplicate for critic |
| 60:63 | 3 | `omega_body` — angular velocity |
| 63:66 | 3 | `gate1_xyz_world` — current gate world coords |
| 66:69 | 3 | `gate2_xyz_world` — next gate world coords |
| 69 | 1 | `gate_distance` — metres to current gate |

**Total with privileged: 70-dim** (actor uses only [0:50])
