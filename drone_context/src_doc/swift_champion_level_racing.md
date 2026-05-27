# Swift: Champion-Level Drone Racing Using Deep RL

**Nature (2023):** https://www.nature.com/articles/s41586-023-06419-4  
**GitHub:** https://github.com/uzh-rpg/agile_flight  
**Authors:** Elia Kaufmann et al.  
**Lab:** UZH Robotics and Perception Group (RPG)

---

## Abstract

First autonomous system to beat human world-champion FPV pilots in head-to-head races.  
Speed: **~22 m/s** indoors.  
Uses deep RL trained in simulation with privileged state, deployed on real hardware with visual observations.

---

## Architecture

### NOT pixel-to-control

Swift uses **asymmetric actor-critic** (privileged training):

```
Training:
  Critic  → receives full ground-truth state (pos, vel, orientation, gate positions)
  Actor   → receives only visual features (CNN on stereo images + VIO state)

Deployment:
  Only Actor runs — no ground-truth state needed
```

This is the key insight: critic guides learning efficiently with rich information,  
but actor is forced to solve the task with only what's available at test time.

---

## Observation Space

**Actor inputs (deployment):**
- Stereo camera images → CNN features
- VIO state estimate (position, velocity, orientation from visual-inertial odometry)

**Critic inputs (training only):**
- Ground-truth position, velocity, orientation
- Exact gate positions and headings

---

## Action Space

Output: **CTBR** (Collective Thrust + Body Rates)
- 1D collective thrust (normalised)
- 3D body rates [roll rate, pitch rate, yaw rate]
- Inner-loop PID tracks body rates on flight controller

Control frequency: ~100 Hz

---

## RL Training

**Algorithm:** PPO  
**Simulator:** Flightmare (UZH)  
**Training time:** ~1 month simulated flight time (~1 hour wall-clock on desktop)  
**Network:** Simple 2-layer MLP

### Reward Function

```
r = r_progress + λ₁·r_smooth + r_gate + r_crash

r_progress : Δ distance to next gate (most important)
r_smooth   : penalty on angular rate changes (prevents jerky flight)
r_gate     : +bonus for passing gate
r_crash    : large negative on collision (episode terminates)
```

---

## Domain Randomization

Randomized during training:
- Drone mass ±10%
- Motor thrust coefficients ±20%
- Inertia tensor ±20%
- Aerodynamic drag ±25%
- Motor time constant ±30% ← **most critical for sim-to-real**

---

## Sim-to-Real Transfer

Key challenges encountered:
- Morning sunlight entering hangar → gates hard to see → slowed down autonomously
- VIO drift at high speeds → gate-based correction critical
- Motor saturation during aggressive maneuvers

Mitigations:
- Asymmetric actor-critic (actor never sees privileged state → forced to be robust)
- Conservative domain randomization
- On-site fine-tuning with motion capture ground truth

---

## Competition Results

- Beat 3 world-champion FPV pilots in head-to-head races
- Pilots: Alex Vanover (World Champion 2019), Thomas Bitmatta, Marvin Schaepper
- Drone won majority of races
- Key: **consistent** faster lap times, not necessarily fastest single lap

---

## Relevance to AI Grand Prix

### What we can directly use:
1. **Asymmetric actor-critic pattern** — add privileged critic to our G&CNet training
2. **CTBR action space** as alternative to direct motor commands
3. **Reward structure** — very similar to what we already have
4. **Domain randomization ranges** — consistent with MonoRace findings

### Hardware mismatch:
- Swift uses **stereo camera + dedicated VIO** — AI Grand Prix allows **monocular only**
- Our MonoRace-style pipeline is more appropriate for the hardware constraint

### Speed comparison:
- Swift: 22 m/s (stereo + VIO)
- MonoRace: 28 m/s (monocular only, same hardware class as competition)
- MonoRace approach is more relevant

---

## agile_flight GitHub

The public repo (`uzh-rpg/agile_flight`) contains:
- Flightmare-based training environment
- Flight API (ROS-based)  
- Obstacle avoidance RL examples
- CTBR control interface

**Note:** This is primarily the DodgeDrone competition framework, not the full Swift codebase.  
Swift-specific training code is partially integrated but not fully open-sourced.
