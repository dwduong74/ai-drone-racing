import os
import numpy as np
import pybullet as p
from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType
from gymnasium import spaces

# ── AI Speed Race track (from competition image) ───────────────────────────────
# Format: [x, y, z, yaw_rad]  —  origin = START/Finish line
# Scale: ~10m wide × 8m deep, heights 0.7–1.8m
# Special: Gate 7&8 = Split S (vertical S-curve), Gate 11&12 = Ladder (stacked)

def _make_aigp_track() -> np.ndarray:
    """Build AIGP-style track. Yaw auto-computed toward next gate.

    Double-tier gates (Split S, Ladder) share the same x,y — one tall frame,
    two openings stacked vertically. The drone passes through lower first,
    then loops/climbs to upper (or vice-versa for Split S).
    """
    pts = np.array([
        # x       y      z      note
        [ 0.0,  -4.0,  1.0],   # Gate 1  — just past start
        [-5.5,   0.0,  1.0],   # Gate 2
        [-9.0,   4.5,  1.0],   # Gate 3
        [-9.0,  10.0,  1.0],   # Gate 4
        [-5.0,  14.0,  1.0],   # Gate 5  — top-left hairpin
        [-1.0,   7.0,  1.0],   # Gate 6  — chicane inside
        [ 1.5,  12.0,  0.6],   # Gate 7  — Split S  LOWER  (same xy as G8)
        [ 1.5,  12.0,  2.0],   # Gate 8  — Split S  UPPER
        [ 8.0,  10.0,  1.2],   # Gate 9
        [ 8.0,   2.5,  1.2],   # Gate 10
        [ 5.0,  -3.0,  0.6],   # Gate 11 — Ladder   LOWER  (same xy as G12)
        [ 5.0,  -3.0,  1.9],   # Gate 12 — Ladder   UPPER
    ], dtype=np.float64)

    gates = []
    n = len(pts)
    for i in range(n):
        nx, ny = pts[(i + 1) % n, 0], pts[(i + 1) % n, 1]
        dx, dy = nx - pts[i, 0], ny - pts[i, 1]
        # Degenerate case: stacked gates share same (x,y) → inherit approach yaw from prev gate
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            px, py = pts[i, 0] - pts[i - 1, 0], pts[i, 1] - pts[i - 1, 1]
            yaw = np.arctan2(py, px)
        else:
            yaw = np.arctan2(dy, dx)
        gates.append([pts[i, 0], pts[i, 1], pts[i, 2], yaw])
    return np.array(gates, dtype=np.float64)


TRACK_AIGP = _make_aigp_track()


# ── Random closed-loop track generator ────────────────────────────────────────
# IROS21 §III-C.3: continuous-complexity track generation.
# Instead of discrete levels, a single scalar `complexity ∈ [0, 1]` scales the
# range of relative gate poses (Δp, ΔR), number of gates, and height variation.
#
# Crash ratio adapts complexity automatically (see CurriculumCallback):
#   crash_ratio > UP   → complexity ↓  (track gets easier)
#   crash_ratio < DOWN → complexity ↑  (track gets harder)
#
#   complexity = 0.00 → AIGP fixed reference track
#   complexity = 0.20 → 7 gates, small jitter, flat
#   complexity = 0.50 → 9 gates, moderate jitter + height
#   complexity = 1.00 → 12 gates, max jitter, large height changes


def _generate_random_track(rng, complexity: float = 0.0) -> np.ndarray:
    """Generate a closed-loop race track with continuous IROS21-style complexity.

    Args:
        rng: numpy RNG
        complexity: scalar in [0, 1]. 0 → fixed AIGP track. 1 → max randomness.

    Returns:
        Gate array of shape (N, 4) with [x, y, z, yaw].
    """
    c = float(np.clip(complexity, 0.0, 1.0))
    if c < 1e-3:
        return TRACK_AIGP.copy()

    # Number of gates: 6 → 12 with complexity
    n = int(round(6 + c * 6))

    # Radius range (Δp scale): wider as complexity grows
    r_base   = 3.5
    r_spread = 0.5 + c * 3.5            # 0.5 m → 4.0 m
    r_min    = max(r_base - r_spread * 0.5, 2.0)
    r_max    = r_base + r_spread

    # Angle jitter (ΔR analogue around the circle): up to ±π/(2n) at c=1
    angle_jitter = c * (np.pi / n) * 0.5

    # Height variation
    dz = c * 1.5                         # 0 → ±1.5 m around 1.0 m base

    base   = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, n, endpoint=False)
    jitter = rng.uniform(-angle_jitter, angle_jitter, n)
    angles = base + jitter
    radii  = rng.uniform(r_min, r_max, n)

    x = radii * np.cos(angles)
    y = radii * np.sin(angles)
    z = np.clip(rng.uniform(0.8, 1.2) + rng.uniform(-dz, dz, n), 0.5, 2.5)

    gates = []
    for i in range(n):
        nx, ny = x[(i + 1) % n], y[(i + 1) % n]
        yaw = np.arctan2(ny - y[i], nx - x[i])
        gates.append([x[i], y[i], z[i], yaw])
    return np.array(gates, dtype=np.float64)


class AIGPRaceAviary(BaseRLAviary):
    """
    AI Grand Prix race environment — v3 with IROS21 improvements.

    Changes vs v2 (based on Song et al. IROS21 paper analysis):
      - Safety reward: penalise off-centre gate crossing (reduces crashes 47→26 on random tracks)
      - Rotation-matrix obs option: use R(3×3) instead of quaternion to avoid discontinuity
      - Trajectory-buffer distributed init (Phase 2): sample from previous trajectory states
        instead of random hover, maintaining exploration without high-speed hover starts

    Existing features (v2):
      - Spherical gate observation: (r, θ, φ) per gate (IROS21_Yunlong)
      - CTBR/VEL action space (ICRA22_Kaufmann)
      - Arc-length progress reward (CPC/IROS21)
      - 50-dim obs (25-dim × 2 frame stack) — default, checkpoint-compatible
      - 60-dim obs when use_rot_matrix=True (30-dim × 2)
    """

    # ── CTBR inner-loop ──────────────────────────────────────────────────────
    _KP_RATES    = np.array([6.0, 6.0, 2.0])  # [roll, pitch, yaw] rad/s → Nm
    _MAX_BODY_RATE = 6.0                        # rad/s (~340°/s)

    # ── Safety reward (IROS21 Song et al.) ───────────────────────────────────
    # r_s = f_p² * (1 - exp(-0.5 * d_n²/v))   ← penalty, subtracted from reward
    # f_p = max(1 - d_p/d_max, 0)              ← activation by proximity to gate plane
    # v   = max((1-f_p) * (w_g/6), 0.05)      ← variance (sharp near gate)
    # Paper-faithful: coefficient 'a' in IROS21 Eq.4 (table V uses ~0.5).
    # Now safe because we removed the conflicting gate-bonus + racing-line bonus,
    # so safety reward is the primary "stay on centre" signal as in the paper.
    _SAFETY_COEFF = 0.5   # IROS21 eq.4 hyperparameter 'a'
    _SAFETY_D_MAX = 2.5    # [m] gate-plane activation threshold (Table V best config)
    _GATE_W       = 1.5    # [m] inner gate opening (competition spec)

    # ── Trajectory buffer for Phase-2 distributed init ───────────────────────
    _TRAJ_BUF_MAX  = 5000   # max trajectory states to keep
    _TRAJ_BUF_MIN  = 500    # min states before Phase-2 activates

    # ── Observation dimensions ───────────────────────────────────────────────
    # Quaternion mode (default): 3+4+3+3+1+3+1+4+1+2 = 25 per frame → 50 total
    # Rot-matrix mode:           3+9+3+3+1+3+1+4+1+2 = 30 per frame → 60 total
    OBS_DIM_QUAT = 25
    OBS_DIM_RMAT = 30
    OBS_STACK    = 2

    def __init__(self,
                 drone_model: DroneModel=DroneModel.CF2X,
                 num_drones: int=1,
                 neighbourhood_radius: float=np.inf,
                 initial_xyzs=None,
                 initial_rpys=None,
                 physics: Physics=Physics.PYB,
                 pyb_freq: int=120,
                 ctrl_freq: int=60,
                 gui=False,
                 record=False,
                 obs: ObservationType=ObservationType.KIN,
                 act: ActionType=ActionType.VEL,
                 complexity: float=0.0,
                 use_ctbr: bool=False,
                 distributed_init: bool=True,
                 use_rot_matrix: bool=False,
                 use_safety_reward: bool=True,
                 ):
        """
        Args:
            complexity:        Continuous track complexity in [0, 1] (IROS21 §III-C.3).
                               0.0 → fixed AIGP reference track
                               1.0 → max randomness (12 gates, large pose jitter)
                               Adapted automatically by CurriculumCallback based on
                               crash_ratio across parallel environments.
            use_rot_matrix:    If True, use rotation matrix R(3×3)=9-dim instead of
                               quaternion 4-dim in obs. Changes total obs 50→60-dim.
                               ⚠ Incompatible with 50-dim checkpoints — use for fresh training.
            use_safety_reward: If True, subtract safety penalty r_s for off-centre gate
                               crossing (IROS21). Recommended: True.
        """
        self._complexity       = float(np.clip(complexity, 0.0, 1.0))
        self._use_ctbr         = use_ctbr
        self._distributed_init = distributed_init
        self._use_rot_matrix   = use_rot_matrix
        self._use_safety_reward = use_safety_reward
        self._rng              = np.random.default_rng()

        # Observation dimension depends on attitude representation
        self.OBS_DIM = self.OBS_DIM_RMAT if use_rot_matrix else self.OBS_DIM_QUAT

        self.GATE_POSITIONS  = _generate_random_track(self._rng, self._complexity)
        self.current_gate_idx = 0
        self.gates_this_ep   = 0
        self.crashes_this_ep = 0
        self.prev_action     = np.zeros(4)
        self.prev_obs        = np.zeros(self.OBS_DIM)
        self.gate_ids        = []
        self.prev_dx_local   = None
        self._prev_pos       = None
        # Racing-line tracking: start point of current segment.
        # At episode start: drone's spawn position. After each gate pass: that gate.
        self._segment_start_pos = None

        # ── Trajectory buffer (Phase-2 distributed init) ─────────────────────
        # Each entry: (pos[3], vel[3], yaw_float, gate_idx_int)
        self._traj_buffer    = []
        self._use_traj_init  = False   # flip via set_trajectory_init()

        super().__init__(drone_model=drone_model,
                         num_drones=num_drones,
                         neighbourhood_radius=neighbourhood_radius,
                         initial_xyzs=initial_xyzs,
                         initial_rpys=initial_rpys,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=obs,
                         act=act)

        self.SPEED_LIMIT = 0.5 * self.MAX_SPEED_KMH * (1000/3600)
        total_dim = self.OBS_DIM * self.OBS_STACK
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(total_dim,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.GATE_POSITIONS = _generate_random_track(self._rng, self._complexity)
        n = len(self.GATE_POSITIONS)

        # ── Phase-2 Trajectory-based Init (IROS21 §III-C.2) ─────────────────
        # Once the policy can pass gates reliably, sample init states from
        # *previous trajectory* data instead of pure hover. This avoids starting
        # from hover in high-speed regions of the track (which is unrepresentative).
        if (self._use_traj_init
                and len(self._traj_buffer) >= self._TRAJ_BUF_MIN
                and self._rng.random() < 0.70):
            idx = int(self._rng.integers(0, len(self._traj_buffer)))
            t_pos, t_yaw, t_gate = self._traj_buffer[idx]    # buffer stores 3-tuple (see _store_traj_state)
            self.current_gate_idx = int(t_gate)
            noise_xy = self._rng.uniform(-0.15, 0.15, 2)
            noise_z  = self._rng.uniform(-0.08, 0.08)
            self.INIT_XYZS = np.array([[
                t_pos[0] + noise_xy[0],
                t_pos[1] + noise_xy[1],
                float(np.clip(t_pos[2] + noise_z, 0.3, 3.0)),
            ]])
            self.INIT_RPYS = np.array([[0, 0, t_yaw + self._rng.uniform(-0.15, 0.15)]])

        # ── Phase-1 Distributed Init (IROS21 §III-C.2) ──────────────────────
        # 70% spawn anywhere along track (hover BEHIND a gate), 30% start.
        # AIGP track has some tight gate pairs (e.g. gate 6->7 only 1.4m).
        # Naive "2-3.5m behind gate i" would spawn drone INSIDE gate (i-1) and
        # crash PyBullet. We compute the distance to the previous gate and cap
        # the offset to leave clearance (>= 0.8m from the prev gate plane).
        elif self._distributed_init and self._rng.random() < 0.70:
            gate_idx = int(self._rng.integers(0, n))
            self.current_gate_idx = gate_idx
            g    = self.GATE_POSITIONS[gate_idx]
            yaw0 = float(g[3])
            # Max offset = (dist to prev gate - clearance), clipped to [0.8, 3.5]
            prev_g    = self.GATE_POSITIONS[(gate_idx - 1) % n]
            d_prev    = float(np.linalg.norm(g[:3] - prev_g[:3]))
            max_off   = float(np.clip(d_prev - 0.8, 0.8, 3.5))
            min_off   = min(0.8, max_off)
            offset    = float(self._rng.uniform(min_off, max_off))
            noise_mag = 0.15 if max_off > 1.5 else 0.05          # less noise in tight spots
            noise_xy  = self._rng.uniform(-noise_mag, noise_mag, 2)
            noise_z   = float(self._rng.uniform(-0.10, 0.10))
            spawn_x = g[0] - np.cos(yaw0) * offset + noise_xy[0]
            spawn_y = g[1] - np.sin(yaw0) * offset + noise_xy[1]
            spawn_z = float(np.clip(g[2] + noise_z, 0.5, 2.5))
            self.INIT_XYZS = np.array([[spawn_x, spawn_y, spawn_z]])
            self.INIT_RPYS = np.array([[0.0, 0.0, yaw0 + float(self._rng.uniform(-0.2, 0.2))]])

        # ── Default: start position ──────────────────────────────────────────
        else:
            self.current_gate_idx = 0
            g    = self.GATE_POSITIONS[0]
            yaw0 = g[3]
            self.INIT_XYZS = np.array([[g[0] - np.cos(yaw0) * 2.0, g[1] - np.sin(yaw0) * 2.0, g[2]]])
            self.INIT_RPYS = np.array([[0, 0, yaw0]])

        obs, info = super().reset(seed=seed, options=options)
        self.gates_this_ep   = 0
        self.crashes_this_ep = 0
        self.prev_dx_local   = None
        self.prev_obs        = np.zeros(self.OBS_DIM)
        # Racing-line segment starts at drone's spawn position. Updates to the
        # most recently passed gate after each gate crossing event.
        self._segment_start_pos = self.INIT_XYZS[0].copy()
        self.prev_action     = np.zeros(4)
        pos = self._getDroneStateVector(0)[0:3]
        self._prev_pos = pos.copy()
        return self._computeObs(), info

    def set_complexity(self, complexity: float):
        """Set continuous track complexity in [0, 1] (IROS21 §III-C.3).

        Called from CurriculumCallback based on rolling-window crash_ratio.
        """
        self._complexity = float(np.clip(complexity, 0.0, 1.0))

    # Backward-compat alias (old code/callbacks may call set_curriculum)
    def set_curriculum(self, complexity):
        self.set_complexity(float(complexity))

    def set_distributed_init(self, enabled: bool):
        """Enable or disable Phase-1 distributed initialization from callback."""
        self._distributed_init = bool(enabled)

    def set_trajectory_init(self, enabled: bool):
        """Enable Phase-2 trajectory-based initialization (IROS21 §III-C.2).

        Should be enabled only after the policy has learned to pass gates
        reliably (e.g. crash_ratio < 0.3), so the trajectory buffer contains
        high-quality state samples across the full track.
        """
        self._use_traj_init = bool(enabled)

    def _store_traj_state(self, pos: np.ndarray, yaw: float, gate_idx: int):
        """Reservoir-sample the current state into the trajectory buffer."""
        entry = (pos.copy(), float(yaw), int(gate_idx))
        if len(self._traj_buffer) < self._TRAJ_BUF_MAX:
            self._traj_buffer.append(entry)
        elif self._rng.random() < 0.05:          # ~5% replacement rate
            idx = int(self._rng.integers(0, self._TRAJ_BUF_MAX))
            self._traj_buffer[idx] = entry

    @property
    def traj_buffer_size(self) -> int:
        return len(self._traj_buffer)

    # ── Action helpers ────────────────────────────────────────────────────────

    ACTION_CLIP = 0.95

    def _ctbr_to_rpm(self, action: np.ndarray, ang_vel_body: np.ndarray) -> np.ndarray:
        """Convert CTBR action to 4 motor RPMs.

        action = [c, wx_des, wy_des, wz_des]  all in [-1, 1]
        c → collective thrust fraction [0, 1]
        ω_des → desired body angular rates in [-MAX_BODY_RATE, MAX_BODY_RATE]

        Inner angular rate P-controller → torques → RPM via allocation matrix.
        """
        c = float(np.clip((action[0] + 1.0) * 0.5, 0.0, 1.0))
        F_total = c * self.MAX_THRUST

        omega_des = action[1:4] * self._MAX_BODY_RATE
        omega_err = omega_des - ang_vel_body
        torques = self._KP_RATES * omega_err  # [τx, τy, τz]

        # Clamp torques to physical limits
        torques[0] = np.clip(torques[0], -self.MAX_XY_TORQUE, self.MAX_XY_TORQUE)
        torques[1] = np.clip(torques[1], -self.MAX_XY_TORQUE, self.MAX_XY_TORQUE)
        torques[2] = np.clip(torques[2], -self.MAX_Z_TORQUE,  self.MAX_Z_TORQUE)

        # CF2X allocation (X-config):
        # F_total = KF*(w0²+w1²+w2²+w3²)
        # τx = (L/√2)*KF*(w0²+w1²-w2²-w3²)
        # τy = (L/√2)*KF*(-w0²+w1²+w2²-w3²)
        # τz = KM*(-w0²+w1²-w2²+w3²)
        l = self.L / np.sqrt(2)
        f0 = 0.25 * (F_total + torques[0]/l - torques[1]/l - torques[2]*self.KF/self.KM)
        f1 = 0.25 * (F_total + torques[0]/l + torques[1]/l + torques[2]*self.KF/self.KM)
        f2 = 0.25 * (F_total - torques[0]/l + torques[1]/l - torques[2]*self.KF/self.KM)
        f3 = 0.25 * (F_total - torques[0]/l - torques[1]/l + torques[2]*self.KF/self.KM)

        rpms = np.sqrt(np.maximum(np.array([f0, f1, f2, f3]) / self.KF, 0.0))
        return np.clip(rpms, 0, self.MAX_RPM)

    def _preprocessAction(self, action):
        """Dispatch to CTBR or legacy VEL controller."""
        state = self._getDroneStateVector(0)
        act = np.clip(action[0], -self.ACTION_CLIP, self.ACTION_CLIP)

        if self._use_ctbr:
            ang_vel_body = np.array(p.getMatrixFromQuaternion(state[3:7])).reshape(3,3).T @ state[13:16]
            return self._ctbr_to_rpm(act, ang_vel_body)

        # Legacy VEL mode (body-frame velocity commands via PID)
        R = np.array(p.getMatrixFromQuaternion(state[3:7])).reshape(3, 3)
        v_world_target = R @ act[:3] * self.SPEED_LIMIT
        target_rpy = np.array([0, 0, state[9] + act[3] * 3.14 * self.CTRL_TIMESTEP])
        rpm, _, _ = self.ctrl[0].computeControl(
            control_timestep=self.CTRL_TIMESTEP,
            cur_pos=state[0:3], cur_quat=state[3:7],
            cur_vel=state[10:13], cur_ang_vel=state[13:16],
            target_pos=state[0:3],
            target_vel=v_world_target,
            target_rpy=target_rpy,
        )
        return rpm

    def _addObstacles(self):
        super()._addObstacles()
        assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'assets')
        gate_urdf = os.path.join(assets_dir, "square_gate.urdf")
        self.gate_ids = []

        # Double-tier gates share one physical frame → upper gate inherits lower gate's yaw
        # Key: upper_gate_index → lower_gate_index
        n = len(self.GATE_POSITIONS)
        double_upper = {}
        for i in range(n):
            xi, yi = self.GATE_POSITIONS[i, 0], self.GATE_POSITIONS[i, 1]
            j = (i - 1) % n
            xj, yj = self.GATE_POSITIONS[j, 0], self.GATE_POSITIONS[j, 1]
            if abs(xi - xj) < 1e-4 and abs(yi - yj) < 1e-4:
                double_upper[i] = j   # i is upper, j is lower

        for i, pos in enumerate(self.GATE_POSITIONS):
            # Use lower gate's yaw for visual orientation if this is an upper gate
            visual_yaw = self.GATE_POSITIONS[double_upper[i], 3] if i in double_upper else pos[3]
            # Gate URDF normal is +Y by default → subtract π/2 so normal aligns with flight direction
            g_id = p.loadURDF(gate_urdf, pos[:3],
                              p.getQuaternionFromEuler([0, 0, visual_yaw - np.pi/2]),
                              physicsClientId=self.CLIENT, useFixedBase=1)
            self.gate_ids.append(g_id)

    # ── Observation helpers ───────────────────────────────────────────────────

    def _gate_spherical(self, R_inv: np.ndarray, pos: np.ndarray,
                        gate: np.ndarray) -> np.ndarray:
        """Return (r, azimuth θ, elevation φ) of gate centre in body frame.

        r      : distance in metres (normalised by dividing by 10 for obs)
        theta  : azimuth angle in body xy-plane  [-π, π]
        phi    : elevation angle                  [-π/2, π/2]
        """
        rel = R_inv @ (gate[:3] - pos)
        r = float(np.linalg.norm(rel)) + 1e-6
        theta = float(np.arctan2(rel[1], rel[0]))
        phi   = float(np.arcsin(np.clip(rel[2] / r, -1.0, 1.0)))
        return np.array([r / 10.0, theta, phi], dtype=np.float32)

    def _gate_yaw_error(self, rpy: np.ndarray, gate: np.ndarray) -> float:
        """Signed yaw error between drone heading and gate yaw."""
        err = (gate[3] - rpy[2] + np.pi) % (2 * np.pi) - np.pi
        return float(err)

    def _computeObs(self):
        """Observation vector (IROS21-style spherical gate coords + stacked frames).

        Quaternion mode (default, checkpoint-compatible):
          [0:3]   gyro_body        — angular velocity in body frame
          [3:7]   quaternion        — orientation (w,x,y,z)
          [7:10]  vel_body          — velocity in body frame
          [10:13] gate1_spherical   — (r/10, θ, φ) current gate
          [13]    gate1_yaw_err     — heading error to current gate
          [14:17] gate2_spherical   — (r/10, θ, φ) next gate
          [17]    gate2_yaw_err     — heading error to next gate
          [18:22] prev_action       — last action
          [22]    vel_magnitude     — speed / MAX_SPEED (0-1)
          [23:25] gate_idx_enc      — sine/cosine encoding of gate index
          → 25-dim × 2 frames = 50-dim total

        Rotation-matrix mode (use_rot_matrix=True, fresh training only):
          [0:3]   gyro_body        — angular velocity in body frame
          [3:12]  R_WB (flattened) — rotation matrix 3×3 = 9-dim (IROS21 avoids
                                     quaternion discontinuity near gimbal lock)
          [12:15] vel_body
          [15:18] gate1_spherical
          [18]    gate1_yaw_err
          [19:22] gate2_spherical
          [22]    gate2_yaw_err
          [23:27] prev_action
          [27]    vel_magnitude
          [28:30] gate_idx_enc
          → 30-dim × 2 frames = 60-dim total
        """
        state  = self._getDroneStateVector(0)
        pos    = state[0:3]
        quat   = state[3:7]
        rpy    = state[7:10]
        vel_w  = state[10:13]
        gyro_w = state[13:16]
        R_mat  = np.array(p.getMatrixFromQuaternion(quat)).reshape(3, 3)  # R_WB
        R_inv  = R_mat.T                                                    # R_BW = R_WB⁻¹

        gyro_body = R_inv @ gyro_w
        vel_body  = R_inv @ vel_w
        vel_mag   = float(np.linalg.norm(vel_w)) / (self.MAX_SPEED_KMH * 1000/3600 + 1e-6)

        n  = len(self.GATE_POSITIONS)
        g1 = self.GATE_POSITIONS[self.current_gate_idx]
        g2 = self.GATE_POSITIONS[(self.current_gate_idx + 1) % n]

        # Sine/cosine gate index encoding (RSS24_Geles style)
        ic       = float(self.current_gate_idx)
        gate_enc = np.array([np.sin(2 * np.pi * ic / n),
                              np.cos(2 * np.pi * ic / n)], dtype=np.float32)

        # ── Attitude representation ───────────────────────────────────────────
        if self._use_rot_matrix:
            # Rotation matrix R_WB flattened row-major: 9-dim
            # Paper (IROS21): "we use rotation matrices to describe the quadrotor
            # attitude to avoid ambiguities and discontinuities in the representation"
            attitude_obs = R_mat.flatten().astype(np.float32)   # 9-dim
        else:
            attitude_obs = quat.astype(np.float32)              # 4-dim (checkpoint-compatible)

        obs_curr = np.concatenate([
            gyro_body.astype(np.float32),                   # 3
            attitude_obs,                                    # 4 (quat) or 9 (R_mat)
            vel_body.astype(np.float32),                    # 3
            self._gate_spherical(R_inv, pos, g1),           # 3
            [self._gate_yaw_error(rpy, g1)],                # 1
            self._gate_spherical(R_inv, pos, g2),           # 3
            [self._gate_yaw_error(rpy, g2)],                # 1
            self.prev_action.astype(np.float32),            # 4
            [vel_mag],                                       # 1
            gate_enc,                                        # 2
        ])  # 25-dim (quat) or 30-dim (R_mat)

        assert len(obs_curr) == self.OBS_DIM, \
            f"obs_curr={len(obs_curr)} ≠ OBS_DIM={self.OBS_DIM}"

        full_obs = np.concatenate([obs_curr, self.prev_obs]).astype(np.float32)
        self.prev_obs = obs_curr
        return full_obs

    # ── Safety reward (IROS21 Song et al. §III-B.1) ──────────────────────────

    def _compute_safety_reward(self, pos: np.ndarray,
                                gate_xyz: np.ndarray,
                                gate_yaw: float) -> float:
        """Compute safety penalty for flying off-centre through a gate.

        Formula (IROS21 eq. 3):
            f_p = max(1 - d_p / d_max, 0)
            v   = max((1 - f_p) * (w_g / 6), 0.05)
            r_s = f_p² * (1 - exp(-0.5 * d_n² / v))

        Where:
            d_p  : distance to gate plane (along gate normal direction)
                   — controls *when* the penalty activates
            d_n  : lateral distance from gate centre axis
                   — controls *how much* penalty (0 at perfect centre)
            w_g  : gate inner opening [m]
            d_max: activation threshold [m]

        Interpretation:
            r_s = 0   when d_n = 0 (drone on gate centre axis)  ← no penalty ✓
            r_s > 0   when d_n > 0 (off-centre)                 ← subtracted  ✓
            r_s = 0   when d_p > d_max (drone not near gate)    ← not active  ✓

        Returns:
            Penalty value in [0, 1]. Caller subtracts: reward -= _SAFETY_COEFF * r_s
        """
        # Gate-normal vector (unit vector pointing in flight direction through gate)
        gate_normal = np.array([np.cos(gate_yaw), np.sin(gate_yaw), 0.0])

        rel = pos - gate_xyz                                   # drone relative to gate

        # d_p: signed distance to gate plane (along normal)
        d_p = abs(float(np.dot(rel, gate_normal)))

        # Activation factor — 0 when far from gate plane, 1 when at gate plane
        f_p = max(1.0 - d_p / self._SAFETY_D_MAX, 0.0)
        if f_p < 1e-6:
            return 0.0                                         # not near gate → skip

        # d_n: lateral displacement from gate centre (in gate plane)
        lateral = rel - float(np.dot(rel, gate_normal)) * gate_normal
        d_n = float(np.linalg.norm(lateral))

        # Variance: small at gate plane (sharp penalty), large far away (gentle)
        v = max((1.0 - f_p) * (self._GATE_W / 6.0), 0.05)

        # Safety penalty: 0 at centre, rises quickly for off-centre crossings
        r_s = f_p ** 2 * (1.0 - np.exp(-0.5 * d_n ** 2 / v))
        return float(r_s)

    def _computeReward(self):
        """Reward function (IROS21 Song et al. + CPC arc-length progress).

        r(t) = r_prog + r_gate - a·r_safety - b·||ω||² - r_tilt - r_time

        Components:
          r_prog   : arc-length progress along gate path segment [main signal]
          r_gate   : gate passage bonus (scales with centre accuracy)
          r_safety : off-centre penalty (IROS21 eq.3) — subtracted, coeff=_SAFETY_COEFF
          r_rate   : angular rate smoothness penalty
          r_tilt   : excessive roll/pitch penalty
          r_time   : small constant time penalty (incentivise speed)
        """
        state    = self._getDroneStateVector(0)
        pos      = state[0:3]
        n        = len(self.GATE_POSITIONS)

        gate_xyz = self.GATE_POSITIONS[self.current_gate_idx][:3]
        gate_yaw = self.GATE_POSITIONS[self.current_gate_idx][3]

        # No time penalty (paper-faithful — IROS21 doesn't have one).
        # A constant per-step penalty would create the "crash early to minimise
        # accumulated penalty" failure mode we just escaped. Instead, a small
        # alive bonus scaled by drone velocity rewards forward motion and
        # makes "staying alive doing something useful" the dominant strategy.
        state_v_world = self._getDroneStateVector(0)[10:13]
        vel_mag       = float(np.linalg.norm(state_v_world))
        vel_norm      = min(vel_mag / (self.MAX_SPEED_KMH * (1000/3600)), 1.0)
        reward        = 0.005 * vel_norm     # +0 hovering, +0.005 at max speed

        # ── Arc-length progress reward (IROS21 eq.2 / CPC) ───────────────────
        # r_p(t) = s(p_c(t)) - s(p_c(t-1))
        # s(p) = dot(p - g1, g2 - g1) / ||g2 - g1||   projection onto g1→g2 segment
        prev_gate_idx = (self.current_gate_idx - 1) % n
        prev_gate_xyz = self.GATE_POSITIONS[prev_gate_idx][:3]
        path_vec = gate_xyz - prev_gate_xyz
        path_len = float(np.linalg.norm(path_vec)) + 1e-6
        path_dir = path_vec / path_len

        v_max_dt = self.MAX_SPEED_KMH * (1000/3600) * self.CTRL_TIMESTEP
        if self._prev_pos is not None:
            # Cap progress at segment length: drone can't earn progress reward
            # beyond the current gate's position. Forces the policy to actually
            # CROSS the gate plane to keep earning (otherwise it learns to fly
            # forever along segment 0 without ever passing through any gate).
            s_curr   = min(float(np.dot(pos            - prev_gate_xyz, path_dir)), path_len)
            s_prev   = min(float(np.dot(self._prev_pos - prev_gate_xyz, path_dir)), path_len)
            progress = np.clip(s_curr - s_prev, -v_max_dt, v_max_dt)
            reward  += progress * 1.0    # paper-faithful weight (IROS21 eq.2)
        self._prev_pos = pos.copy()

        # ── Safety reward — penalise off-centre gate crossing (IROS21 eq.3) ──
        if self._use_safety_reward:
            r_s     = self._compute_safety_reward(pos, gate_xyz, gate_yaw)
            reward -= self._SAFETY_COEFF * r_s

        # ── Gate crossing check ───────────────────────────────────────────────
        # Rotation by -yaw expresses drone position in the gate's local frame:
        #   dx_local = projection on gate's FORWARD axis (along yaw, +ve = in front)
        #   dy_local = projection on gate's LATERAL axis (perpendicular)
        # A gate-pass event is when drone crosses the gate PLANE forward
        # (dx_local goes from <0 to >=0) while staying inside the gate opening
        # (|dy_local| < half_width and |z-offset| < half_height).
        rel_pos  = pos - gate_xyz
        cy, sy   = np.cos(-gate_yaw), np.sin(-gate_yaw)
        dx_local = rel_pos[0] * cy - rel_pos[1] * sy   # FORWARD
        dy_local = rel_pos[0] * sy + rel_pos[1] * cy   # LATERAL

        # ── Gate crossing detection (no bonus, paper-faithful) ────────────────
        # IROS21 doesn't reward gate passing directly — the policy is shaped
        # entirely by progress reward + safety reward + crash penalty (Eq.4).
        # We still detect crossings to advance current_gate_idx and reset the
        # progress reference, but DON'T add a one-shot bonus.
        if self.prev_dx_local is not None and self.prev_dx_local < 0 and dx_local >= 0:
            half = 0.75   # gate half-opening (1.5 m / 2)
            if abs(dy_local) < half and abs(rel_pos[2]) < half:
                self.current_gate_idx = (self.current_gate_idx + 1) % n
                self.gates_this_ep   += 1
                self._prev_pos        = None
                self.prev_dx_local    = None
                self._segment_start_pos = gate_xyz.copy()

        self.prev_dx_local = dx_local

        # ── Smoothness + tilt penalties ───────────────────────────────────────
        reward -= 3e-4 * float(np.sum(state[13:16] ** 2))   # -b·||ω||²
        reward -= 0.05  * float(state[7] ** 2 + state[8] ** 2)  # tilt penalty

        if self.GUI:
            p.addUserDebugLine(pos, gate_xyz, [1, 0, 0], lineWidth=2, lifeTime=0.05)
        return reward

    def _computeTerminated(self):
        state = self._getDroneStateVector(0)
        if state[2] < 0.1:
            self.crashes_this_ep += 1
            return True
        if abs(state[7]) > 1.5 or abs(state[8]) > 1.5:
            self.crashes_this_ep += 1
            return True
        for g_id in self.gate_ids:
            if len(p.getContactPoints(bodyA=self.DRONE_IDS[0], bodyB=g_id)) > 0:
                self.crashes_this_ep += 1
                return True
        return False

    def _computeTruncated(self):
        return self.step_counter / self.CTRL_FREQ > 480

    def step(self, action):
        self.prev_action = np.array(action).flatten()
        obs, reward, terminated, truncated, info = super().step(action)

        # ── Terminal crash penalty r_T (IROS21 Eq.5) ─────────────────────────
        # r_T = -min((d_g / w_g)^2, 20.0)
        # where d_g = distance from crash position to current gate centre.
        # Penalises crashes farther from the gate more harshly, so the policy
        # cannot game the system by crashing early to avoid accumulated penalty.
        if terminated and self.crashes_this_ep > 0:
            crash_pos = self._getDroneStateVector(0)[0:3]
            gate_xyz  = self.GATE_POSITIONS[self.current_gate_idx][:3]
            d_g       = float(np.linalg.norm(crash_pos - gate_xyz))
            r_T       = -min((d_g / self._GATE_W) ** 2, 20.0)
            reward   += r_T

        # ── Collect trajectory states for Phase-2 distributed init ───────────
        # Sample every 10 ctrl steps to keep diversity without redundancy.
        # Always collect (even before Phase-2 activates) so the buffer warms up.
        if self.step_counter % 10 == 0:
            state = self._getDroneStateVector(0)
            if state[2] > 0.3:   # only store states above ground
                self._store_traj_state(
                    pos      = state[0:3],
                    yaw      = float(state[9]),        # rpy[2]
                    gate_idx = self.current_gate_idx,
                )

        return obs, reward, terminated, truncated, info

    def _computeInfo(self):
        return {
            "current_gate":    self.current_gate_idx,
            "gates_this_ep":   self.gates_this_ep,
            "crashes_this_ep": self.crashes_this_ep,
            "complexity":      self._complexity,
            "n_gates":         len(self.GATE_POSITIONS),
            "crashed":         self.crashes_this_ep > 0,
            "traj_buf_size":   len(self._traj_buffer),
            "use_traj_init":   self._use_traj_init,
        }
