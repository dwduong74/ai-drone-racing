# AI Grand Prix — Implementation Tasks

**Mục tiêu:** Xây dựng hệ thống autonomous drone racing cho AI Grand Prix 2026  
**Deadline:** Tháng 5/2026  
**Stack:** gym-pybullet-drones + PPO (SB3) + Gate detection (HSV/GateNet)

---

## Kiến trúc tổng quan (từ phân tích 38 bài báo)

```
Camera → Gate Detector → Obs (spherical coords) → PPO Actor → CTBR → Inner Loop → RPM
                                                        ↑
                                          Privileged State → Asymmetric Critic (training only)
```

**Nguồn tham khảo chính:**
| Component | Paper | Key insight |
|-----------|-------|-------------|
| Spherical obs | IROS21_Yunlong | Relative gate coords → generalize unknown track |
| CTBR action | ICRA22_Kaufmann | Best robustness + sim-to-real transfer |
| Arc-length reward | TimeOptimal/CPC | Progress on path segment, không phải Euclidean dist |
| Crash-ratio curriculum | IROS21_Yunlong | Adapt difficulty theo crash rate thực tế |
| Asymmetric critic | CoRL24_Xing, RSS24_Geles | Privileged info chỉ dùng khi train |

---

## Tasks

### ✅ DONE (trước session này)
- [x] Train GateNet trên AU-DR dataset — F1=0.849
- [x] `detect_gate.py` — live webcam + bounding box + pose panel
- [x] `detect_a2rl.py` — HSV color segmentation A2RL purple LED gates + PnP 6DOF pose
- [x] `AIGPRaceAviary.py` — base env với curriculum (4 levels), 42-dim obs, VEL action
- [x] `src/control/reward.py` — modular RewardFunction (6 components, 3 presets)
- [x] `train_aigp.py` — PPO + SB3 + CurriculumCallback (gate-count threshold)
- [x] Phân tích 38 bài báo RPG drone racing (2018-2026)

### ✅ DONE (session 2 — gap fixes từ IROS21 paper)
- [x] **Distributed Initialization** — `reset()`: 70% spawn random gate, 30% gate 0; noise xy/z/yaw
- [x] **Network arch** — `train_aigp.py`: 3×64 ReLU → **2×128 Tanh** (exact IROS21)
- [x] **CTBR default ON** — `use_ctbr=True` trong v3 config (direct rotor thrusts như paper)
- [x] **Model name** — `aigp_drone_model_v3` (tách biệt với v2 đang chạy)

### ✅ DONE (session 1 — core impl)
- [x] **Task 1: Spherical Gate Observation** — `_computeObs()` 50-dim (25×2), spherical `(r/10, θ, φ)` + gate_idx_enc
- [x] **Task 2: CTBR Action Space** — `_ctbr_to_rpm()`, inner P-ctrl + CF2X allocation matrix, `use_ctbr` flag
- [x] **Task 3: Arc-length Progress Reward** — `_computeReward()` signed projection lên path segment gate[k-1]→gate[k]
- [x] **Task 4: Crash-ratio Curriculum** — `CurriculumCallback` rolling window 200 eps, up/down thresholds 0.25/0.75
- [x] **Task 5: Asymmetric Critic** — `src/control/asym_policy.py`: Actor 3×64, Critic 3×128, AsymmetricWrapper
- [x] **Task 6: Training Upgrade** — 12 envs, ReLU, `n_steps=4096`, `batch_size=1024`, 30M steps, `use_ctbr`/`use_asym` flags
- [x] **Docs** — `docs/obs_space.md`, `docs/action_space.md`, `docs/reward.md`, `docs/curriculum.md`, `docs/training.md`, `docs/asymmetric_critic.md`

---

### 🔄 ĐANG TRIỂN KHAI

#### Task 1: Spherical Gate Observation
**File:** `gym-pybullet-drones/gym_pybullet_drones/envs/AIGPRaceAviary.py`  
**Thay đổi:** `_computeObs()` — thêm spherical coords (p_r, p_θ, p_φ) cho current + next gate  
**Lý do:** Relative cartesian → relative spherical giúp policy học tổng quát hơn với unknown tracks  
**Obs mới (30-dim):**
```
gyro_body(3) + quat(4) + vel_body(3)         # drone state = 10
+ gate1_spherical(3) + gate1_yaw_err(1)      # current gate = 4
+ gate2_spherical(3) + gate2_yaw_err(1)      # next gate = 4
+ prev_action(4)                              # history = 4
+ vel_magnitude(1) + gate_idx_enc(2)         # extras = 3
+ PREV_FRAME (same 25)                        # frame stack → 50-dim total
```

#### Task 2: CTBR Action Space
**File:** `gym-pybullet-drones/gym_pybullet_drones/envs/AIGPRaceAviary.py`  
**Thay đổi:** `_preprocessAction()` — implement CTBR → RPM conversion  
**CTBR format:** `[c, ωx_des, ωy_des, ωz_des]` normalized [-1, 1]  
**Scaling:**
- c → thrust ∈ [0, MAX_THRUST] (normalized collective)
- ω_des → body rates ∈ [-MAX_RATE, MAX_RATE] rad/s
- Inner angular rate controller: τ = Kp × (ω_des − ω_curr)
- Allocation matrix → 4 RPM values

#### Task 3: Arc-length Progress Reward
**File:** `gym-pybullet-drones/gym_pybullet_drones/envs/AIGPRaceAviary.py`  
**Thay đổi:** `_computeReward()` — progress = signed projection lên line segment gate[k] → gate[k+1]  
**Formula (IROS21):**
```
r_prog = s(pos_curr) − s(pos_prev)
s(pos) = dot(pos − gate_prev, gate_dir_normalized)  # arc-length along path
```
Capped tại `v_max × dt` để tránh teleport exploit

#### Task 4: Crash-ratio Curriculum
**File:** `gym-pybullet-drones/train_aigp.py`  
**Thay đổi:** `CurriculumCallback` — track crash_count/episode_count rolling window  
**Logic (IROS21):**
- crash_ratio > 0.8 → decrease difficulty  
- crash_ratio < 0.3 → increase difficulty  
- Window size: 100 episodes

#### Task 5: Asymmetric Critic
**File:** `gym-pybullet-drones/train_aigp.py` + new `src/control/asym_policy.py`  
**Thay đổi:** Custom SB3 ActorCriticPolicy — critic nhận thêm privileged_obs  
**Privileged obs (RSS24_Geles style):** full simulation state [pos, vel, quat, omega, gate_xyz] = 20-dim  
**Actor:** chỉ nhận spherical obs (deployable)  
**Critic:** nhận obs + privileged (training only, không dùng khi deploy)

#### Task 6: Training Upgrade
**File:** `gym-pybullet-drones/train_aigp.py`  
**Thay đổi:**
- `num_envs`: 4 → 12 (SubprocVecEnv)  
- Network: `pi=[64,64,64]`, `vf=[128,128,128]` (IROS21/MonoRace)  
- Activation: `Tanh → ReLU` (papers dùng ReLU cho racing)  
- `n_steps`: 2048 → 4096  
- `batch_size`: 512 → 1024  
- `ent_coef`: 0.001 → adaptive schedule

---

## 🔜 TIẾP THEO (chưa làm)

### ✅ Task 7: Gate Localization Module
**File:** `src/perception/gate_localizer.py`  
**Mục tiêu:** Từ detect_a2rl.py output (tx, ty, tz per gate) → world frame XYZ  
**Input:** Camera pose (từ IMU/VIO) + PnP pose estimate  
**Output:** `List[(x_world, y_world, z_world, yaw)]` — tất cả gates đã thấy  
**Dùng:** KF để fuse multiple observations của cùng 1 gate  

### ✅ Task 8: Gate Ordering (Greedy Nearest-Gate)
**File:** `src/planning/gate_ordering.py`  
**Mục tiêu:** Từ unordered set of gate positions → ordered sequence  
**Strategy:** Greedy nearest-neighbor (đủ cho unknown track) thay vì TSP  
**Input:** `List[gate_xyz]` từ Task 7  
**Output:** `List[gate_xyz]` ordered + yaw angles  

### ✅ Task 9: Integration Test (Sim)
**File:** `gym-pybullet-drones/test_full_pipeline.py`  
**Mục tiêu:** Chạy trained model + gate localizer + ordering trong pybullet  
**Metrics:** lap time, gates passed, crash rate  

### Task 10: Competition Deployment
**Mục tiêu:** Export model → run inference trên hardware  
**Checklist:**
- [ ] Camera calibration (thay placeholder trong detect_a2rl.py)
- [ ] Latency profiling (inference time < 20ms)
- [ ] Failsafe: nếu không detect gate → hover/slow down
- [ ] Dry run trên actual competition simulator

---

## Files cần tạo mới

| File | Mô tả |
|------|-------|
| `src/control/asym_policy.py` | Asymmetric Actor-Critic SB3 custom policy |
| `docs/obs_space.md` | Mô tả observation space |
| `docs/action_space.md` | Mô tả action space + CTBR conversion |
| `docs/reward.md` | Mô tả reward function đầy đủ |
| `docs/curriculum.md` | Mô tả curriculum strategy |
| `docs/training.md` | Hướng dẫn training + hyperparams |

---

## Thứ tự ưu tiên triển khai

1. **Task 1** (Obs) — impact cao nhất cho generalization
2. **Task 3** (Reward) — impact cao nhất cho speed/efficiency  
3. **Task 4** (Curriculum) — ổn định training
4. **Task 2** (CTBR) — sim-to-real transfer
5. **Task 5** (Asym Critic) — sample efficiency
6. **Task 6** (Training) — throughput

---

## Kết quả mong đợi

| Metric | Hiện tại | Mục tiêu |
|--------|---------|---------|
| Gates/episode | ~3-4 | >8 |
| Success rate | ~60% | >85% |
| Lap time (sim) | N/A | <30s |
| Unknown track generalization | 0% | >70% |
| Training time to threshold | ~20M steps | <15M steps |
