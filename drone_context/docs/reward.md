# Reward Function — v2 (Arc-length Progress)

**Source:** IROS21_Yunlong (progress reward) + CPC/ScienceRobotics21 (arc-length)  
**File:** `AIGPRaceAviary._computeReward()`

---

## Components

```
r(t) = r_prog + r_gate + r_rate + r_tilt + r_time
```

| Component | Formula | Weight | Purpose |
|-----------|---------|--------|---------|
| `r_prog` | arc-length progress × 2.0 | ~2 | Main training signal: fly toward gate |
| `r_gate` | 10 × (1 − centre_err/half) if passing | 0–10 | Gate crossing bonus |
| `r_rate` | −3×10⁻⁴ × ‖ω‖² | small | Smooth flight |
| `r_tilt` | −0.05 × (roll² + pitch²) | small | Stay level |
| `r_time` | −0.005 per step | tiny | Incentivise speed |

---

## Arc-length Progress (IROS21 / CPC style)

**Old approach (v1):** `r_prog = 2 × clip(dist_prev − dist_curr, −0.5, 0.5)`  
Problem: only rewards getting closer to gate, ignores path direction.

**New approach (v2):** Project movement onto path segment between gates.

```
path_dir = normalize(gate_k − gate_{k-1})
s_curr   = dot(pos_curr  − gate_{k-1}, path_dir)
s_prev   = dot(pos_prev  − gate_{k-1}, path_dir)
r_prog   = 2 × clip(s_curr − s_prev, −v_max·dt, v_max·dt)
```

**Why this is better:**
- Rewards moving in the *correct direction* along the track, not just proximity
- `clip(−v_max·dt, v_max·dt)` prevents teleportation exploitation  
- Natural reset when gate is passed (prev_gate advances, new path segment begins)
- Matches the progress variable in CPC time-optimal planner (compatible objective)

**CPC connection:** The time-optimal planner minimizes lap time by maximizing progress variables. Training with arc-length reward produces a policy whose objective aligns with the optimizer — easier to combine at competition time.

---

## Gate Crossing Logic

```python
# Transform to gate-local frame (rotate by gate yaw)
dx_local = (pos - gate_xyz) projected onto gate ±x-axis
dy_local = (pos - gate_xyz) projected onto gate normal (approach direction)

# Crossing: drone crosses the gate plane (dy_local sign change: − → +)
if prev_dy_local < 0 and dy_local >= 0:
    if abs(dx_local) < 0.75 and abs(dz) < 0.75:   # within 1.5m opening
        r_gate = 10 × max(0, 1 − centre_err/0.75)  # scales with accuracy
        advance gate_idx
```

The ±0.75m check matches the A2RL gate inner opening (1.5m × 1.5m).

---

## Preset Policy Variants (mirror MonoRace M16-M23)

From `src/control/reward.py`:

| Variant | `offset` | `rate` | Style |
|---------|----------|--------|-------|
| `reward_aggressive()` | 0.0 | 2×10⁻⁴ | Fastest, M16-style |
| `reward_balanced()` | 0.5 | 5×10⁻⁴ | Competition winner, M17-style |
| `reward_conservative()` | 1.0 | 1×10⁻³ | High success rate, M23-style |
