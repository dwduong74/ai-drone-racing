# Phân tích: Nên dùng approach nào cho AI Grand Prix?

**Ngày:** 2026-04-30  
**Deadline tiếp theo:** Tháng 5/2026 — Virtual Round 1

---

## So sánh 3 approaches

| | MonoRace (pipeline hiện tại) | Swift (asymmetric AC) | Dream to Fly (DreamerV3) |
|-|-----------------------------|-----------------------|--------------------------|
| **Tốc độ thực tế** | 28 m/s ✅ | 22 m/s ✅ | 9 m/s ⚠️ |
| **Hardware fit** | Monocular ✅ | Stereo ❌ | Monocular ✅ |
| **Sim-to-real** | Proven (A2RL 2025) ✅ | Proven (Nature 2023) ✅ | HIL only ⚠️ |
| **Training time** | ~hours | ~hours | ~240h ❌ |
| **Image corruption 50%** | Survives ✅ | Unknown | Unknown |
| **Debug khi fail** | Dễ (modular) ✅ | Trung bình | Rất khó ❌ |
| **Virtual R1 ready** | ✅ | ✅ | ✅ (9m/s đủ R1) |
| **Finals ready** | ✅ | ✅ | ❌ |

---

## Phân tích chi tiết

### Dream to Fly — Tại sao KHÔNG dùng làm approach chính

Kết quả thực nghiệm của paper là bằng chứng rõ ràng nhất: PPO hoàn toàn **không học được** từ raw pixels trong drone racing. DreamerV3 học được nhờ world model — nhưng đổi lại:

1. **9 m/s** không đủ cho finals. Competition ở A2RL đạt 28 m/s. Gap 3x này không phải điều chỉnh nhỏ.
2. **240h training** = ~10 ngày GPU liên tục. Với deadline tháng 5, không có thời gian iterate.
3. **64×64 resolution** — quá thấp cho Round 2 (3D realistic environment với lighting phức tạp).
4. **Chưa validate với real camera** — chỉ HIL với rendered images. Real rolling-shutter camera hoàn toàn khác.

**Kết luận:** Dùng thử cho Virtual Round 1 nếu có GPU nhàn và muốn experiment. Không phải main track.

---

### Swift — Cái đáng lấy: Asymmetric Actor-Critic

Swift không phải pixel-to-control. Điều thực sự hay là pattern training:

```
Critic (training only): nhận ground-truth state → signal học phong phú, converge nhanh
Actor  (deploy):        nhận visual obs → buộc phải robust với noise và uncertainty
```

**Cái này hoàn toàn có thể tích hợp vào pipeline hiện tại:**

```python
# Thay vì:
model = PPO("MlpPolicy", env, ...)

# Dùng:
class AsymmetricACPolicy(ActorCriticPolicy):
    # Actor: nhận obs 24-dim (gate-frame pose từ EKF)
    # Critic: nhận obs 24-dim + privileged (ground truth pos, gate dist, exact velocity)
```

Với Stable-Baselines3, điều này implement được bằng custom policy với `features_extractor` khác nhau cho actor và critic.

**Lợi ích cụ thể cho cuộc thi:**
- Actor học từ noisy EKF state (giống lúc deploy) nhưng critic có signal rõ → converge nhanh hơn PPO thuần
- Không tăng inference cost (actor vẫn là 3×64 MLP)
- Đã proven hoạt động ở competition level

---

### MonoRace — Tại sao vẫn là foundation tốt nhất

Ba lý do cụ thể:

**1. Cùng hardware constraint.**  
Monocular rolling-shutter camera, không có external tracking — đây chính xác là AI Grand Prix. Swift dùng stereo, các paper khác dùng motion capture. MonoRace là case study duy nhất với cùng constraint.

**2. Robustness đã được chứng minh trong thực tế.**  
Survive 50% image corruption, IMU saturation, camera recalibration on-site. Paper có section riêng về từng failure mode và cách fix. Đây là kiến thức không có trong DreamerV3 hay Swift.

**3. Modular = debuggable.**  
Khi crash ở vòng loại, cần biết tại sao: perception fail? EKF diverge? Control quá aggressive? Pipeline modular trả lời được câu này. Black-box end-to-end thì không.

---

## Đề xuất: Hybrid approach

### Main track (để qualify và thắng)

```
Giữ pipeline MonoRace + nâng cấp 2 điểm từ Swift:

1. Asymmetric Actor-Critic cho G&CNet training
   - Critic nhận: obs_24 + [ground_truth_pos, ground_truth_vel, exact_gate_dist]
   - Actor nhận: obs_24 (EKF-derived, như lúc deploy)
   - Implement: custom SB3 policy

2. CTBR thay vì direct motor commands (optional)
   - Output [collective_thrust, roll_rate, pitch_rate, yaw_rate]
   - Inner-loop PID xử lý → bớt sensitive với motor dynamics mismatch
   - Tradeoff: mất tốc độ control (500Hz → 100Hz effective), nhưng sim-to-real tốt hơn
```

### Experiment track (song song, rủi ro thấp)

```
DreamerV3 cho Virtual Round 1:
- Nếu course đơn giản + gate highlight rõ → 9 m/s có thể đủ qualify
- Train overnight với Flightmare, không interrupt main track
- Nếu không đủ nhanh → discard, không mất gì
```

---

## Action plan cụ thể

### Tuần này (trước khi simulator ra):

**Priority 1 — Asymmetric Actor-Critic (2-3 ngày)**
```python
# File mới: src/control/asymmetric_policy.py
# Tích hợp vào train/train_gcnet.py
```

**Priority 2 — CTBR action space (1 ngày)**
```python
# Thêm mode CTBR vào drone_env.py
# So sánh CTBR vs direct motor sau 500k steps
```

**Priority 3 — DreamerV3 experiment (cuối tuần)**
```bash
pip install dreamerv3
# Adapt DroneRacingEnv cho 64×64 RGB observation
```

### Khi simulator chính thức ra (tháng 5):

1. Integrate pipeline vào simulator API
2. Benchmark: MonoRace pipeline vs Asymmetric AC vs DreamerV3
3. Chọn approach dựa trên actual performance, không lý thuyết

---

## Kết luận một câu

**Dùng MonoRace pipeline làm foundation, upgrade G&CNet training lên asymmetric actor-critic từ Swift, thử DreamerV3 song song chỉ cho Virtual Round 1.**
