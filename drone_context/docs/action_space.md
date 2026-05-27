# Action Space — CTBR (Collective Thrust + Body Rates)

**Source:** ICRA22_Kaufmann — benchmark shows CTBR > VEL > SRT for sim-to-real  
**File:** `AIGPRaceAviary._ctbr_to_rpm()` + `_preprocessAction()`

---

## Action Format

```
action = [c, ωx_des, ωy_des, ωz_des]   ∈ [-1, 1]^4
```

| Index | Name | Meaning | Physical range |
|-------|------|---------|---------------|
| 0 | `c` | Collective thrust fraction | 0 → 0 N, 1 → MAX_THRUST |
| 1 | `ωx_des` | Desired roll rate | ±6 rad/s (~340°/s) |
| 2 | `ωy_des` | Desired pitch rate | ±6 rad/s |
| 3 | `ωz_des` | Desired yaw rate | ±6 rad/s |

---

## Conversion: CTBR → RPM

### Step 1: Scale action to physical units
```python
F_total = clip((c+1)/2, 0, 1) × MAX_THRUST
ω_des   = [ωx, ωy, ωz] × MAX_BODY_RATE   # MAX_BODY_RATE = 6 rad/s
```

### Step 2: Angular rate P-controller (inner loop)
```python
ω_err  = ω_des - ω_curr          # error vs current angular velocity
τ      = Kp_rates × ω_err        # proportional torque
# Kp_rates = [6.0, 6.0, 2.0] for [roll, pitch, yaw]
```

### Step 3: Allocation matrix (CF2X X-config)
```
F₀ = 0.25 × (F + τx/l - τy/l - τz × KF/KM)
F₁ = 0.25 × (F + τx/l + τy/l + τz × KF/KM)
F₂ = 0.25 × (F - τx/l + τy/l - τz × KF/KM)
F₃ = 0.25 × (F - τx/l - τy/l + τz × KF/KM)

RPM_i = sqrt(max(0, F_i / KF))
```
Where `l = L/√2` (arm_length in X configuration).

---

## Why CTBR?

ICRA22_Kaufmann benchmarked 3 action spaces with 50M PPO training steps:

| Action Space | Real-world performance | Latency sensitivity |
|-------------|----------------------|---------------------|
| **CTBR** ✓ | **Best** | Moderate |
| Linear Velocity (VEL) | Worst (inner PID limits agility) | High |
| Single Rotor Thrusts (SRT) | Medium | Low |

**CTBR key advantage:** bypasses position/velocity PID loop, allows exploiting full aerodynamic envelope. The inner angular rate loop runs at high frequency (≥500Hz on real hardware), enabling aggressive maneuvers.

---

## Switching Between VEL (legacy) and CTBR

```python
# Legacy mode (default for compatibility):
env = AIGPRaceAviary(use_ctbr=False)

# CTBR mode (recommended for competition):
env = AIGPRaceAviary(use_ctbr=True)
```

Both modes use the same 4-dim action space `[-1, 1]^4`. The `_preprocessAction()` method dispatches internally based on `use_ctbr` flag.

---

## Hover in CTBR

```python
action = [0.0, 0.0, 0.0, 0.0]
# c = (0+1)/2 = 0.5 → F_total ≈ 0.5 × MAX_THRUST ≈ hover thrust (if t2w=2.25)
# All rates = 0 → maintain current attitude
```
