# AI Grand Prix 2026 — Plan & Context

**Cập nhật:** 2026-05-10  
**Mục tiêu:** Top 10 Vòng 1 Virtual Qualifier (Tháng 5/2026)  
**Giải thưởng:** $500,000 | **Website:** https://www.theaigrandprix.com/

---

## 1. Tổng quan cuộc thi

| Vòng | Thời gian | Hình thức |
|------|-----------|-----------|
| **Vòng 1 Virtual** | Tháng 5/2026 ⚡ | Simulator — đua trên track ảo |
| Vòng 2 Virtual | Tháng 7/2026 | Simulator — 3D-scan track thực |
| Physical Qualifier | Tháng 9/2026 | Tại Nam California |
| **Chung kết** | Tháng 11/2026 | Ohio, indoor |

**Phần cứng cuộc thi (cố định, không thay đổi):**
- Drone Neros Technology (như nhau cho tất cả đội)
- Camera: 1× FPV ~12MP, góc rộng, rolling shutter
- IMU: Accelerometer + Gyroscope
- Compute: ~100 TOPS AI (tương đương NVIDIA Jetson Orin NX)
- Ngôn ngữ: Python (C/Cython được phép)
- **Không có:** LiDAR, stereo camera, motion capture

---

## 2. Kiến trúc hệ thống

```
Camera (90Hz) ──→ Gate Detector (GateNet/HSV) ──→ PnP Pose (6DOF)
                                                         │
IMU (1000Hz)  ──→ EKF State Estimator  ←────────────────┘
                         │
                         ▼
              Gate Localizer (KF fusion)
                         │
                         ▼
              Gate Ordering (Greedy NN)
                         │
                         ▼
Camera/Obs (50-dim spherical) ──→ PPO Actor (2×128 Tanh) ──→ VEL action
                                        ↑
                          Privileged State (training only) ──→ Asymmetric Critic
```

**Nguồn tham khảo chính (phân tích 38 bài báo 2018–2026):**

| Component | Paper | Insight |
|-----------|-------|---------|
| Spherical obs | IROS21_Yunlong | (r,θ,φ) → generalize unknown track |
| VEL/CTBR action | ICRA22_Kaufmann | Best robustness + sim-to-real |
| Arc-length reward | CPC/IROS21 | Progress on path, không Euclidean |
| Crash-ratio curriculum | IROS21_Yunlong | Adapt difficulty theo crash rate |
| Asymmetric critic | CoRL24_Xing, RSS24_Geles | Privileged info chỉ khi train |
| Distributed init | IROS21_Yunlong | 70% random gate spawn |

---

## 3. Cấu trúc thư mục

```
AI_drone/
├── PLAN_CONTEXT.md                    ← file này
├── 260508_Technical_Spec_0002.pdf     ← spec cuộc thi
├── 260508_Technical_Spec_0002_VI.md   ← spec (bản dịch tiếng Việt)
└── drone_context/
    ├── TASKS.md                       ← chi tiết task breakdown
    ├── COMPETITION_PLAN.md            ← kế hoạch thi đấu
    ├── detect_gate.py                 ← live webcam + GateNet detection
    ├── detect_a2rl.py                 ← HSV segmentation A2RL purple LED + PnP 6DOF
    ├── requirements.txt
    │
    ├── gym-pybullet-drones/           ← môi trường training chính
    │   ├── train_aigp.py              ← PPO training script (v3 config)
    │   ├── test_full_pipeline.py      ← integration test (5 tests)
    │   ├── training_v3.log            ← log training hiện tại
    │   ├── aigp_drone_model_v2.zip    ← best model (22M steps, reward~154)
    │   ├── checkpoints/               ← checkpoint mỗi 2M steps
    │   │   ├── aigp_v2_21999912_steps.zip          ← checkpoint mới nhất
    │   │   └── aigp_v2_vecnormalize_21999912_steps.pkl ← VecNorm stats
    │   ├── logs/best_model/           ← best model từ EvalCallback
    │   ├── tb_logs/PPO_2/             ← TensorBoard logs
    │   └── gym_pybullet_drones/envs/
    │       └── AIGPRaceAviary.py      ← môi trường racing chính
    │
    ├── src/
    │   ├── perception/
    │   │   └── gate_localizer.py      ← KF-based gate fusion (Task 7) ✅
    │   ├── planning/
    │   │   └── gate_ordering.py       ← Greedy NN ordering (Task 8) ✅
    │   └── control/
    │       └── asym_policy.py         ← Asymmetric Actor-Critic (Task 5) ✅
    │
    ├── GateNet/                       ← trained gate detector (F1=0.849)
    ├── docs/                          ← tài liệu kỹ thuật
    │   ├── obs_space.md
    │   ├── action_space.md
    │   ├── reward.md
    │   ├── curriculum.md
    │   ├── training.md
    │   └── asymmetric_critic.md
    └── data/                          ← dataset (AU-DR được bỏ để tiết kiệm dung lượng)
```

---

## 4. Trạng thái hiện tại (2026-05-10)

### ✅ Đã hoàn thành

| Component | File | Chi tiết |
|-----------|------|---------|
| GateNet | `GateNet/` | F1=0.849 trên AU-DR dataset |
| HSV Gate detector | `detect_a2rl.py` | A2RL purple LED + PnP 6DOF pose |
| **AIGPRaceAviary** | `envs/AIGPRaceAviary.py` | Env chính với đầy đủ features |
| Spherical obs (50-dim) | env | 25-dim×2 stack: gyro+quat+vel+gate1+gate2+action |
| VEL action space | env | ActionType.VEL (CTBR flag cũng có sẵn) |
| Arc-length reward | env | Signed projection lên gate segment |
| Crash-ratio curriculum | `train_aigp.py` | Rolling window 200 eps, 4 levels |
| Distributed init | env | 70% random gate spawn (bật lại ở step 25M) |
| Asymmetric critic | `src/control/asym_policy.py` | Actor 3×64, Critic 3×128 |
| Gate Localizer | `src/perception/gate_localizer.py` | KF fusion, confirm sau 3 obs |
| Gate Ordering | `src/planning/gate_ordering.py` | Greedy NN từ start position |
| Integration test | `test_full_pipeline.py` | 5 tests pass, 1021 FPS headless |
| Docs | `docs/` | 6 file documentation |

### 🔄 Đang chạy

**Training v3** — đang chạy tại `/media/.../AI_drone/drone_context/gym-pybullet-drones/`

```
PID: 4037 (nohup python train_aigp.py > training_v3.log 2>&1)
Config: VEL actions | pi=[128,128] Tanh | vf=[256,256] | 12 envs
Resume từ: aigp_v2_21999912_steps.zip (22M steps)
VecNorm: aigp_v2_vecnormalize_21999912_steps.pkl ✅ loaded
DistInit: OFF → bật lại tại step 25,000,000
Reward trend: 5.97 → 9.62 → 10.1 → 11 (đang recover ✅)
```

### 🔜 Còn lại

| Task | Mô tả | Ưu tiên |
|------|-------|---------|
| **Task 10** | Competition deployment checklist | 🔴 CRITICAL |
| Camera calibration | Thay placeholder trong `detect_a2rl.py` | 🔴 |
| Latency profiling | Inference < 20ms trên target hardware | 🔴 |
| Failsafe logic | Hover nếu không detect gate | 🟡 |
| Dry run | Chạy trên competition simulator khi phát hành | 🔴 |

---

## 5. Kết quả training

### v2 (22M steps, reward plateau ~150–161)
```
peak reward:     161.34  @step 22,265,856
final reward:    154.00  @step 22,659,072
ep_len_mean:     834 steps
explained_var:   0.989 (critic tốt)
avg FPS:         1,310
```

### v3 (đang train — resume từ 22M)
```
step hiện tại:   ~23M
reward trend:    5.97 → 11 (recovering, kỳ vọng >100 sau 25M steps)
DistInit:        OFF đến step 25M, sau đó ON
```

---

## 6. Lệnh quan trọng

```bash
# Chuyển đến thư mục làm việc
cd /media/dwduong74/608E22C58E229416/AI_drone/drone_context/gym-pybullet-drones

# Kiểm tra training log
strings training_v3.log | grep "ep_rew_mean" | tail -10

# Kiểm tra TensorBoard
tensorboard --logdir=tb_logs/

# Chạy integration test
python test_full_pipeline.py

# Chạy test với model tốt nhất
python test_full_pipeline.py --model checkpoints/aigp_v2_21999912_steps.zip

# Chạy test có GUI
python test_full_pipeline.py --gui --steps 500

# Train từ đầu (xóa checkpoints trước)
python train_aigp.py

# Gate detector live cam
python ../detect_a2rl.py      # A2RL purple LED (cuộc thi)
python ../detect_gate.py       # GateNet (general)
```

---

## 7. Observation Space (50-dim)

```
Frame t (25-dim):
  [0:3]   gyro_body (rad/s) — angular velocity
  [3:7]   quaternion (w,x,y,z) — orientation
  [7:10]  vel_body (m/s) — velocity in body frame
  [10:12] gate1_spherical (r/10, θ) — current gate distance + azimuth
  [12]    gate1_phi (φ) — elevation
  [13]    gate1_yaw_err — heading error to current gate
  [14:16] gate2_spherical (r/10, θ) — next gate
  [16]    gate2_phi (φ)
  [17]    gate2_yaw_err
  [18:22] prev_action (4) — action history
  [22]    vel_magnitude — speed
  [23:25] gate_idx_enc (sin, cos) — gate position encoding

Frame t-1 (25-dim): same structure, previous timestep
```

---

## 8. Reward Function

```python
r = r_progress + r_gate + r_rate + r_tilt + r_crash

r_progress = 2.0 × dot(Δpos, gate_dir)     # arc-length progress (main signal)
r_gate     = 10.0 × (1 - angle_err/0.75)  # gate passing bonus
r_rate     = -0.01 × ||ω||²               # angular rate penalty
r_tilt     = -0.5 × (1 - cos(tilt))       # tilt penalty
r_crash    = -10.0                         # crash/out-of-bounds
```

---

## 9. Curriculum Levels

| Level | Track | Gates | Height |
|-------|-------|-------|--------|
| 0 | AIGP fixed track | 14 gates | 0.6–2.0m |
| 1 | Random flat loop | 6 gates | ~1.0m |
| 2 | Random với height | 8 gates | 0.5–2.0m |
| 3 | Full complexity | 10 gates | 0.3–3.0m |

**Advance:** crash_ratio < 0.25 + mean_gates ≥ threshold  
**Retreat:** crash_ratio > 0.75

---

## 10. Hyperparameters (v3)

```python
# PPO (SB3)
algorithm       = PPO
policy          = MlpPolicy
net_arch        = dict(pi=[128, 128], vf=[256, 256])
activation_fn   = nn.Tanh          # IROS21 exact architecture
n_envs          = 12               # SubprocVecEnv
n_steps         = 4096             # rollout buffer per env
batch_size      = 1024
n_epochs        = 10
learning_rate   = linear(3e-4 → 1e-6)
ent_coef        = 0.005
gamma           = 0.99
gae_lambda      = 0.95
clip_range      = 0.2
max_grad_norm   = 0.5
total_timesteps = 30_000_000
```

---

## 11. Files tham khảo thêm (không copy sang ổ mới)

Nếu cần, có thể tìm tại `/home/dwduong74/drone_context/`:
- `awesome-autonomous-drone-racing/` — 38 bài báo PDF
- `rpg_time_optimal/` — time-optimal trajectory references
- `mav_trajectory_generation/` — trajectory generation tools
- `data/AU-DR/` — dataset gốc để retrain GateNet

---

*Tạo tự động bởi Claude — cập nhật khi có thay đổi lớn*
