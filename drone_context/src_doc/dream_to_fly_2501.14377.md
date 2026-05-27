# Dream to Fly: Model-Based RL for Vision-Based Drone Flight

**arXiv:** https://arxiv.org/abs/2501.14377  
**Venue:** IEEE ICRA 2026  
**Authors:** Angel Romero, Ashwin Shenai, Ismail Geles, Elie Aljalbout, Davide Scaramuzza  
**Lab:** UZH Robotics and Perception Group (RPG)

---

## Abstract

First demonstration of pixel-to-command drone racing using DreamerV3 (model-based RL).  
No intermediate representations (no gate detection, no state estimation).  
PPO and SAC completely fail to learn from raw pixels — DreamerV3 succeeds.  
Achieves up to **9 m/s** in simulation and hardware-in-the-loop validation.

---

## Problem Formulation

POMDP where agent maps RGB images directly to control commands:

```
π_θ = argmax_π E[Σ γ^k r_k]
```

- **Observation:** RGB images, resized to **64×64**, normalised to [0,1]
- **Action:** 4D vector `[c, ω_x, ω_y, ω_z]` in CTBR format (mass-normalised collective thrust + body rates), clipped to [-1, 1]⁴
- No IMU, no state estimation, no gate detection

---

## DreamerV3 Architecture

### World Model (learns to predict future in latent space)

```
Encoder:               image → stochastic latent z_k
Recurrent model:       (h_{k-1}, z_k) → h_k       (GRU)
Dynamics predictor:    h_k → ẑ_k                   (predicts z without image)
Reward predictor:      (h_k, z_k) → r̂_k
Continue predictor:    (h_k, z_k) → γ̂_k
Decoder:               (h_k, z_k) → x̂_k           (reconstruction for training)
```

Training loss:
```
L = β_pred·L_pred + β_dyn·L_dyn + β_rep·L_rep
β_pred=1, β_dyn=1, β_rep=0.1
```

### Actor-Critic (trained on imagined trajectories)

- Prediction horizon T=16 steps (imagined in latent space — no real env interaction needed)
- Actor maximises λ-returns
- Entropy regularisation for exploration

---

## Reward Function

```
r_k = b₁·(‖g_k − p_{k-1}‖ − ‖g_k − p_k‖) − b₂·‖ω_k‖
      + r_collision·1[crash] + r_passed·1[gate_passed]
```

| Term | Value |
|------|-------|
| b₁ (progress weight) | 1.0 |
| b₂ (angular rate penalty) | 0.01 |
| r_collision | −4.0 |
| r_passed | +10.0 |

**Note:** No explicit perception-aware term — camera steering toward gates emerged automatically.

---

## Key Results

### Simulation (3 tracks: Circle, Kidney, Figure-8)

| Method | Learns? | Convergence |
|--------|---------|-------------|
| DreamerV3 | ✅ | All 3 tracks |
| PPO | ❌ | Failed completely |
| SAC | ❌ | Failed completely |

### Real-World (Hardware-in-the-loop)

- Platform: Modified **Agilicious** quadrotor
- Setup: Rendered images fed into network (not real camera yet)
- Max speed: **~9 m/s**
- Sim-to-real gap: minimal for trajectory shape; camera orientation behaviour consistent

### Emergent Perception-Aware Behaviour

When extra (non-required) gates were added to the render, the policy **distributed camera view across multiple gates** — adaptive perception without any explicit guidance.

---

## Training Cost

- ~**240 hours** on a single GPU (significant overhead)
- Sample-efficient in environment steps, but wall-clock time is high

---

## Limitations

1. Max speed **9 m/s** — well below competition level (25+ m/s)
2. Validated with **rendered images**, not real camera feed
3. 64×64 input — very low resolution, may not distinguish complex gate textures
4. 240h training time per policy
5. No explicit crash recovery or robustness mechanisms

---

## What Makes This Different

| | Prior work (MonoRace/Swift) | Dream to Fly |
|-|---------------------------|--------------|
| Perception | GateNet → corner detection | Raw 64×64 RGB |
| State estimation | EKF + PnP | None |
| Control | G&CNet (motor cmds) | CTBR via DreamerV3 actor |
| RL algorithm | PPO | DreamerV3 (MBRL) |
| Max speed | 28 m/s | 9 m/s |
| Training time | ~hours | ~240h |
| Sim-to-real | Proven at competition | HIL only |

---

## Relevance to AI Grand Prix

**Strengths for our use:**
- Virtual Round 1 (highlighted gates, simple track): 9 m/s may be sufficient to qualify
- No need to build/tune perception pipeline for virtual rounds
- Emergent perception behaviour handles varying gate appearances naturally

**Weaknesses:**
- Speed ceiling likely insufficient for finals (~25+ m/s needed)
- 240h training cost is high given May deadline
- Low-res 64×64 input may struggle with realistic 3D environments (Round 2)
