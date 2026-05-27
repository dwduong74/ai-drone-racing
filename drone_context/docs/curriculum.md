# Curriculum Strategy — Crash-Ratio Adaptive (IROS21)

**Source:** IROS21_Yunlong — Random Track Curriculum  
**File:** `gym-pybullet-drones/train_aigp.py::CurriculumCallback`

---

## Design Principle

> "Adapt difficulty based on crash ratio — not fixed schedules."
> — IROS21_Yunlong

IROS21 showed that a **crash-ratio signal** is more informative than a fixed schedule because it directly measures whether the agent is operating within or outside its current capability.

---

## Algorithm

```
Every check_freq steps (100,000):
  crash_ratio = mean(crashes[-window:])   # rolling window of 200 episodes
  mean_gates  = mean(gates[-window:])

  if crash_ratio > 0.75 and level > 0:
      level -= 1   # too hard, simplify
  elif crash_ratio < 0.25 and mean_gates >= gate_thresh[level]:
      level += 1   # mastered, advance
```

**Hysteresis via window:** changes only trigger after 200 episodes, preventing oscillation.

**Gate threshold requirement** prevents the edge case where the drone has low crash rate by hovering without flying through gates.

---

## Curriculum Levels

| Level | Track | Gates | Height var | Radius range |
|-------|-------|-------|-----------|-------------|
| 0 | AIGP fixed track | 12 | Yes (split-S, ladder) | fixed |
| 1 | Random closed loop | 6 | No (flat) | 2.5–4.5m |
| 2 | Random closed loop | 8 | ±0.4m | 2.5–6.0m |
| 3 | Random closed loop | 10 | ±1.0m | 2.5–8.0m |

**Level 0** teaches the policy the specific AIGP track (competition reference).  
**Levels 1–3** teach generalization to arbitrary tracks (unknown gate ordering problem).

---

## Why Random Tracks Solve the Unknown Gate Ordering Problem

The competition track is **unknown before the race**. Training on random tracks:
- Policy learns *relative* gate navigation (not memorized track)
- Spherical observations `(r, θ, φ)` are track-agnostic
- At competition: scan environment → localize gates → present as sequence → policy navigates

From IROS21: "The curriculum generalizes to unseen tracks with >80% success after 100M steps with Flightmare parallel envs."

With 12 envs and 30M steps, expect ~70% on random 6-gate tracks (Level 1-2).

---

## Gate Threshold per Level

```python
GATE_MIN = [3.0, 4.0, 5.0]  # minimum mean gates to advance from level 0, 1, 2
```

These values mean:
- **Level 0 → 1:** consistently passing 3+ gates per episode on AIGP track
- **Level 1 → 2:** passing 4+ gates on random 6-gate flat
- **Level 2 → 3:** passing 5+ gates on random 8-gate with height

---

## Reset on Level Change

When level changes (up or down), episode history is cleared:
```python
self._ep_crashes.clear()
self._ep_gates.clear()
```
This prevents stale statistics from the old difficulty level from influencing the new level's decisions.
