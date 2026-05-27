# Kế hoạch thi AI Grand Prix 2026

**Website:** https://www.theaigrandprix.com/
**Giải thưởng:** $500,000 | **Deadline gần nhất:** Tháng 5/2026 (Vòng 1 Qualifier)

---

## Tổng quan timeline

| Thời gian | Sự kiện | Trạng thái |
|-----------|---------|-----------|
| Mid-March 2026 | Interface specs phát hành | ✅ Đã qua |
| **Tháng 5/2026** | Simulator phát hành + Vòng 1 Virtual Qualifier | ⚡ SẮP TỚI |
| Tháng 7/2026 | Vòng 2 Virtual Qualifier (môi trường 3D-scan thực tế) | 🔲 |
| Tháng 9/2026 | Physical Qualifier tại Nam California | 🔲 |
| Tháng 11/2026 | **Chung kết** tại Ohio (indoor) | 🔲 |

---

## Phần cứng cuộc thi (không được thay đổi)

- **Drone:** Neros Technology (giống nhau cho tất cả đội)
- **Camera:** 1x FPV camera ~12MP, góc rộng (rolling shutter)
- **IMU:** Accelerometer + Gyroscope tích hợp
- **Compute:** ~100 TOPS AI module (tương đương NVIDIA Jetson Orin NX)
- **Software:** Python (C/Cython được phép)
- **Không có:** LiDAR, stereo camera, motion capture

---

## Kiến trúc kỹ thuật đề xuất

Dựa trên chiến lược đoạt giải của **MonoRace (TU Delft, A2RL 2025)** — đây là hệ thống gần nhất với yêu cầu của cuộc thi này (monocular camera + IMU, không có external tracking).

```
Camera (90Hz) → Adaptive Crop → GateNet (U-Net) → QuAdGate corners
                                                         ↓
IMU (1000Hz) ──────────────────────────────────→ EKF State Estimator
                                                         ↓
                                               G&CNet (500Hz) → Motor Commands
```

### Module 1: Perception
- **GateNet:** U-Net encoder-decoder, output segmentation mask của gate
- **Adaptive cropping:** Crop 384×384 dựa trên vị trí gate dự đoán → xử lý ~30% ảnh gốc
- **QuAdGate:** Phát hiện 4 góc gate với sub-pixel accuracy qua LSD + RANSAC
- **Multi-gate tracking:** Track tất cả gate nhìn thấy, không chỉ gate tiếp theo

### Module 2: State Estimation
- **EKF 16-dim:** position, velocity, quaternion, accelerometer bias, gyro bias
- **Measurement:** PnP pose từ corners + IMU pre-integration
- **IMU saturation handling:** Khi >22 m/s² diverge → dùng model prediction thay thế
- **Outlier rejection:** Kalman gating, RANSAC trong QuAdGate

### Module 3: Control (G&CNet)
- **Architecture:** 3 fully-connected layers × 64 neurons, ReLU, output 4 motor commands
- **Input (24-dim):** vị trí/vận tốc trong gate frame, Euler angles, angular velocity, RPM, next gate
- **Training:** PPO trong sim, chạy 500Hz trên flight controller
- **Reward:** progress + gate bonus - angular rate - crash penalty

---

## Kế hoạch theo giai đoạn

### Giai đoạn 0: Chuẩn bị (Ngay bây giờ — tháng 5)

**Mục tiêu:** Đăng ký + setup môi trường dev trước khi simulator ra

- [ ] **Đăng ký** tại theaigrandprix.com (miễn phí, team 1-8 người)
- [ ] Lập team (nếu muốn) — lý tưởng: 1 người ML/RL, 1 người CV/perception, 1 người systems
- [ ] Cài đặt môi trường: Python, PyTorch, CUDA toolkit
- [ ] Đọc kỹ [MonoRace paper](../src_doc/monorace_2601.15222v1.md) + [research notes](../awesome-autonomous-drone-racing/ai-research/winning-autonomous-drone-racing.md)
- [ ] Setup Flightmare simulator (ETH Zurich): `github.com/uzh-rpg/flightmare`
- [ ] Chờ interface specs + simulator package từ ban tổ chức

**Repos cần clone ngay:**
```bash
git clone https://github.com/uzh-rpg/flightmare          # Sim RL training
git clone https://github.com/uzh-rpg/agilicious           # Hardware stack
git clone https://github.com/rpng/open_vins               # VIO baseline
```

---

### Giai đoạn 1: Virtual Qualifier Vòng 1 (Tháng 5–6/2026)

**Format:** Course đơn giản, gate có highlight rõ ràng → ưu tiên tốc độ + hoàn thành

**Checklist kỹ thuật:**
- [ ] Tích hợp simulator chính thức của cuộc thi vào pipeline
- [ ] Train GateNet với synthetic data (gate highlight rõ → dễ segment)
- [ ] Train G&CNet với PPO, domain randomization 20-30%
- [ ] Kiểm tra sim-to-sim transfer: Flightmare → simulator cuộc thi
- [ ] Target: hoàn thành track ổn định, pass tất cả gate

**Metrics cần đạt:**
- Success rate ≥ 80% trong sim
- Latency pipeline < 50ms (perception → actuation)
- Không crash liên tiếp 5 lần

---

### Giai đoạn 2: Virtual Qualifier Vòng 2 (Tháng 6–7/2026)

**Format:** Môi trường 3D-scan thực tế, visual phức tạp hơn → perception khó hơn nhiều

**Checklist kỹ thuật:**
- [ ] Re-train GateNet với diverse backgrounds, lighting augmentation
- [ ] Thêm photometric augmentation: brightness ±30%, hue/saturation, motion blur
- [ ] Test robustness: 50% image corruption (như MonoRace)
- [ ] Fine-tune reward function cho track phức tạp hơn
- [ ] Curriculum learning: bắt đầu chậm → tăng dần tốc độ

**Điểm khác biệt cần tập trung:**
- Gate detection trong điều kiện backlight / shadow
- Multi-gate tracking khi có nhiều gate trong view
- Graceful degradation khi mất perception

---

### Giai đoạn 3: Physical Qualifier (Tháng 8–9/2026)

**Location:** Nam California

**Trước khi đến:**
- [ ] Đặt vé máy bay + khách sạn sớm
- [ ] Chuẩn bị laptop + cable + storage (SSD backup)
- [ ] Test pipeline trên Jetson Orin NX thực tế (nếu có thể mượn/mua)
- [ ] Đóng gói code gọn, dễ deploy

**On-site:**
- [ ] Camera calibration ngay khi nhận drone (dùng Bayesian optimization như MonoRace)
- [ ] Test flight nhẹ để validate sim-to-real transfer
- [ ] Fine-tune nếu cần (MAVLab đã điều chỉnh network ngay tại cuộc thi A2RL)
- [ ] Chọn policy: fastest vs. most reliable tùy tình huống

---

### Giai đoạn 4: Chung kết Ohio (Tháng 11/2026)

**Format:** Indoor, consistent lighting → perception dễ hơn vòng 2

**Strategy:**
- Warm up với policy conservative, quan sát track
- Nếu dẫn trước: giữ policy reliable (như MAVLab đã làm ở A2RL)
- Nếu cần đuổi: switch sang policy aggressive
- Monitor: success rate trong training runs quyết định policy nào dùng

---

## Stack công nghệ

| Layer | Tool | Lý do |
|-------|------|-------|
| RL Training | PPO (Stable-Baselines3) | Industry standard, tương thích Gym |
| Simulation | Flightmare (ETH) | Parallel envs, photorealistic rendering |
| Gate Detection | PyTorch + TensorRT FP16 | 2x speedup, chạy được trên Orin |
| State Estimation | Custom EKF (Numba @njit) | 10-100x faster than pure Python |
| VIO Baseline | OpenVINS | Tốt nhất open-source, đến 23 m/s |
| Control | G&CNet (Python → ONNX → deploy) | 500Hz, proven winner |
| Communication | MAVSDK (Python) | Pure Python, dễ dùng |

---

## Rủi ro và cách giảm thiểu

| Rủi ro | Xác suất | Mitigation |
|--------|----------|-----------|
| Sim-to-real gap lớn | Cao | Domain randomization ≥20%, validate sớm |
| IMU saturation khi maneuver mạnh | Trung bình | Model-based fallback (MonoRace approach) |
| Gate detection fail trong backlight | Cao | Diverse training data, multi-layer failsafe |
| Camera calibration drift | Trung bình | Bayesian optimization tự động on-site |
| Compute budget vượt 50ms | Trung bình | TensorRT FP16 + Numba JIT |

---

## Tài liệu tham khảo chính

- [MonoRace Paper](../src_doc/monorace_2601.15222v1.md) — chiến lược gần nhất với cuộc thi này
- [Research Analysis](../awesome-autonomous-drone-racing/ai-research/winning-autonomous-drone-racing.md) — tổng hợp các approach đoạt giải
- ETH Zurich RPG repos: `uzh-rpg/flightmare`, `uzh-rpg/agilicious`
- OpenVINS: `rpng/open_vins`
