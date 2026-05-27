"""Quick unit test for _compute_safety_reward logic (no pybullet needed).

Gate setup: gate_xyz=[0,0,1], gate_yaw=0 → gate_normal=[1,0,0] (pointing +X)
  - d_p = distance ALONG +X (along gate normal / across gate plane)
  - d_n = distance in YZ plane (LATERAL from gate centre, in gate plane)
"""
import numpy as np

_SAFETY_D_MAX = 2.5
_GATE_W       = 1.5


def compute_safety_reward(pos, gate_xyz, gate_yaw):
    gate_normal = np.array([np.cos(gate_yaw), np.sin(gate_yaw), 0.0])
    rel  = pos - gate_xyz
    d_p  = abs(float(np.dot(rel, gate_normal)))
    f_p  = max(1.0 - d_p / _SAFETY_D_MAX, 0.0)
    if f_p < 1e-6:
        return 0.0
    lateral = rel - float(np.dot(rel, gate_normal)) * gate_normal
    d_n = float(np.linalg.norm(lateral))
    v   = max((1.0 - f_p) * (_GATE_W / 6.0), 0.05)
    r_s = f_p ** 2 * (1.0 - np.exp(-0.5 * d_n ** 2 / v))
    return float(r_s)


gate_xyz = np.array([0.0, 0.0, 1.0])
gate_yaw = 0.0   # gate normal = [1, 0, 0] (+X)
#
# Coordinate key (gate_yaw=0):
#   Along X (+/-): d_p (across gate plane)
#   Along Y (+/-): d_n lateral (in gate plane, horizontal)
#   Along Z (+/-): d_n lateral (in gate plane, vertical)

cases = [
    # pos                           description                          expect
    (np.array([ 0.0,  0.0, 1.0]),  "d_p=0, d_n=0 (perfect centre)",   "== 0.0"),
    (np.array([ 0.0, -0.5, 1.0]),  "d_p=0, d_n=0.5m (Y lateral)",     "> 0.0"),
    (np.array([ 0.0,  0.0, 1.5]),  "d_p=0, d_n=0.5m (Z vertical)",    "> 0.0"),
    (np.array([-3.0,  0.0, 1.0]),  "d_p=3m, d_n=0 (beyond d_max=2.5)","== 0.0"),
    (np.array([-1.0, -0.3, 1.0]),  "d_p=1m, d_n=0.3m (approaching)",  "> 0.0"),
    (np.array([-1.0, -0.5, 1.5]),  "d_p=1m, d_n≈0.71m (mixed)",       "> 0.0"),
    (np.array([-2.4,  0.0, 1.0]),  "d_p=2.4m (near d_max, on axis)",  "== 0.0"),
]

print("=== Safety Reward Unit Test ===")
print(f"gate @ {gate_xyz}, yaw={gate_yaw} rad (normal=[1,0,0], +X direction)")
print(f"d_max={_SAFETY_D_MAX}, w_g={_GATE_W}\n")

all_ok = True
for pos, desc, expect in cases:
    r = compute_safety_reward(pos, gate_xyz, gate_yaw)
    if expect == "== 0.0":
        ok = abs(r) < 1e-6
    else:
        ok = r > 0.0
    status = "OK  " if ok else "FAIL"
    if not ok:
        all_ok = False
    print(f"  [{status}]  {desc}")
    print(f"           r_s = {r:.6f}  (expected {expect})")

print()

# Monotonicity: larger d_n → larger penalty (at d_p=0, i.e. drone at gate plane)
rvals = [compute_safety_reward(np.array([0., -x, 1.]), gate_xyz, gate_yaw)
         for x in [0.0, 0.1, 0.3, 0.5, 0.75]]
mono = all(rvals[i] <= rvals[i+1] for i in range(len(rvals)-1))
status = "OK  " if mono else "FAIL"
if not mono:
    all_ok = False
print(f"  [{status}]  Monotonicity: larger d_n → larger penalty")
print(f"           r_s at d_n=[0, 0.1, 0.3, 0.5, 0.75]: {[round(r,4) for r in rvals]}")

# Decay: penalty decreases as drone moves away from gate plane (larger d_p)
rvals2 = [compute_safety_reward(np.array([-dp, -0.5, 1.]), gate_xyz, gate_yaw)
          for dp in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]]
decay = all(rvals2[i] >= rvals2[i+1] for i in range(len(rvals2)-1))
status = "OK  " if decay else "FAIL"
if not decay:
    all_ok = False
print(f"\n  [{status}]  Decay: penalty decreases as drone moves away from gate plane")
print(f"           r_s at d_p=[0, 0.5, 1, 1.5, 2, 2.5, 3]: {[round(r,4) for r in rvals2]}")

print()
print(f">>> Result: {'ALL PASS' if all_ok else 'SOME FAILED'} <<<")
