# Asymmetric Actor-Critic

**Source:** CoRL24_Xing (bootstrap IL→RL) + RSS24_Geles (pixels without state estimation)  
**File:** `src/control/asym_policy.py`

---

## Motivation

Standard PPO: actor và critic nhận cùng 1 observation.

**Vấn đề:** Policy chỉ thấy spherical gate coords (50-dim) — thiếu thông tin để critic ước lượng value function chính xác.

**Giải pháp (asymmetric critic):** Critic nhận thêm **privileged state** từ simulator (position, velocity, gate world coords) — thông tin này *không available* ở deployment nhưng giúp critic học value function chính xác hơn trong training.

```
Training:                           Deployment:
  Actor  ← obs (50-dim)               Actor ← obs (50-dim)
  Critic ← obs + priv (70-dim)        (Critic không dùng)
```

---

## Privileged State (20-dim)

| Dims | Content | Tại sao quan trọng |
|------|---------|-------------------|
| 0:3 | pos_world | Critic biết vị trí chính xác |
| 3:6 | vel_world | Biết tốc độ thực (không bị noise) |
| 6:10 | quaternion | Orientation đầy đủ |
| 10:13 | omega_body | Angular velocity |
| 13:16 | gate1_xyz | Gate position tuyệt đối |
| 16:19 | gate2_xyz | Next gate position |
| 19 | gate_distance | Khoảng cách chính xác |

---

## Kiến trúc

```
Actor (deploy):                    Critic (training only):
obs(50) → Linear(64) → ReLU ×3    [obs(50) + priv(20)] = 70-dim input
        → action_mean(4)           → Linear(128) → ReLU ×3
        + log_std(4)               → value(1)
```

Actor nhỏ hơn (64-dim) → inference nhanh hơn trên embedded hardware.  
Critic lớn hơn (128-dim) → estimate value chính xác hơn với full state.

---

## Sử dụng

### Bật asymmetric critic trong training:
```python
# Trong train_aigp.py:
use_asym = True
```

`AsymmetricWrapper` tự động append privileged state vào obs. Policy tách ra actor/critic phần tương ứng.

### Deploy (chỉ dùng actor):
```python
# Actor chỉ cần 50-dim obs — không cần privileged state
model = PPO.load("best_model.zip")
obs_50dim = get_gate_spherical_obs()
action = model.predict(obs_50dim)
```

---

## Sample Efficiency Impact

CoRL24_Xing báo cáo: asymmetric critic + IL bootstrapping → **3–5× faster convergence** so với standard PPO from scratch.

Với 30M steps và 12 envs dự kiến:
- Standard PPO: Level 2 sau ~20M steps
- Asym critic: Level 2 sau ~12–15M steps
