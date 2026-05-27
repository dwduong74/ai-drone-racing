import numpy as np
# NumPy 2.0 removed maximum_sctype — patch before any gym_pybullet_drones import
if not hasattr(np, 'maximum_sctype'):
    np.maximum_sctype = lambda x: np.finfo(x).max

import os
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import (
    CheckpointCallback, EvalCallback, CallbackList, BaseCallback
)
from gym_pybullet_drones.envs.AIGPRaceAviary import AIGPRaceAviary
from gym_pybullet_drones.utils.enums import ObservationType, ActionType


def linear_schedule(initial_value, final_value):
    def func(progress_remaining: float) -> float:
        return progress_remaining * (initial_value - final_value) + final_value
    return func


# ── Distributed-init enabler callback ────────────────────────────────────────

class EnableDistInitCallback(BaseCallback):
    """Re-enable Phase-1 distributed initialization after `enable_at` steps.

    When resuming from a checkpoint trained without distributed init,
    we first let the policy stabilize (3M steps), then flip the flag.
    """

    def __init__(self, enable_at: int, verbose: int = 1):
        super().__init__(verbose)
        self.enable_at = enable_at
        self._enabled  = False

    def _on_step(self) -> bool:
        if not self._enabled and self.num_timesteps >= self.enable_at:
            self._enabled = True
            self.training_env.env_method("set_distributed_init", True)
            if self.verbose:
                print(f"\n[DistInit-P1] Step {self.num_timesteps:,} — enabling Phase-1 (hover) distributed init ✓")
        return True


# ── Trajectory-init enabler callback (IROS21 Phase-2) ────────────────────────

class EnableTrajInitCallback(BaseCallback):
    """Enable Phase-2 trajectory-based initialization (IROS21 §III-C.2).

    Waits until:
      (a) `enable_at` steps have passed, AND
      (b) crash_ratio < `crash_thresh` over the last `window` episodes, AND
      (c) trajectory buffer has at least `min_buf` states

    Phase-2 replaces random hover with states sampled from real trajectory
    history, so the policy never starts from hover in high-speed regions.
    """

    def __init__(self,
                 enable_at:    int   = 25_000_000,
                 crash_thresh: float = 0.30,
                 window:       int   = 100,
                 min_buf:      int   = 500,
                 verbose:      int   = 1):
        super().__init__(verbose)
        self.enable_at    = enable_at
        self.crash_thresh = crash_thresh
        self.window       = window
        self.min_buf      = min_buf
        self._enabled     = False
        self._ep_crashes  = []

    def _on_step(self) -> bool:
        # Collect crash stats from episodic infos
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if done:
                self._ep_crashes.append(1 if info.get("crashed", False) else 0)
                if len(self._ep_crashes) > self.window:
                    self._ep_crashes.pop(0)

        if self._enabled or self.num_timesteps < self.enable_at:
            return True

        if len(self._ep_crashes) < 20:
            return True

        crash_ratio = float(np.mean(self._ep_crashes))

        # Query buffer size via get_attr (proxies through Monitor wrapper);
        # env_method("__getattribute__") fails because Monitor doesn't override it.
        try:
            buf_sizes = self.training_env.get_attr("traj_buffer_size")
        except Exception as e:
            if self.verbose:
                print(f"[TrajInit-P2] get_attr failed: {e}; skipping check")
            return True
        buf_ok = any(s >= self.min_buf for s in buf_sizes)

        if crash_ratio < self.crash_thresh and buf_ok:
            self._enabled = True
            self.training_env.env_method("set_trajectory_init", True)
            if self.verbose:
                print(f"\n[TrajInit-P2] Step {self.num_timesteps:,} — enabling Phase-2 "
                      f"trajectory init ✓ (crash={crash_ratio:.2f}, buf≥{self.min_buf})")
        elif self.verbose and self.num_timesteps % 1_000_000 < 10_000:
            buf_min = min(buf_sizes)
            print(f"\n[TrajInit-P2] waiting… crash={crash_ratio:.2f}/{self.crash_thresh} "
                  f"buf={buf_min}/{self.min_buf}")

        return True


# ── Curriculum callback ───────────────────────────────────────────────────────

class CurriculumCallback(BaseCallback):
    """Continuous-complexity curriculum (IROS21_Yunlong §III-C.3).

    Maintains a single scalar `complexity ∈ [0, 1]` and adapts it based on
    the rolling-window crash_ratio across all parallel envs.

      crash_ratio > CRASH_UP   → complexity ↓ by STEP (track gets easier)
      crash_ratio < CRASH_DOWN → complexity ↑ by STEP (track gets harder)

    No discrete levels — pure continuous adjustment, exactly as in the paper:
        "We use the crash ratio computed across all parallel environments
         to adapt the complexity of the sampled tracks by allowing for
         more diverse relative gate poses."
    """

    CRASH_UP   = 0.50    # too hard → reduce complexity
    CRASH_DOWN = 0.20    # easy enough → increase complexity
    STEP       = 0.05    # complexity adjustment per check (5%)
    MIN_COMPLEX = 0.0
    MAX_COMPLEX = 1.0

    def __init__(self,
                 check_freq: int   = 100_000,
                 window:     int   = 200,
                 init_complexity: float = 0.0,
                 verbose:    int   = 1):
        super().__init__(verbose)
        self.check_freq  = check_freq
        self.window      = window
        self.complexity  = float(init_complexity)
        self.last_check  = 0
        self._ep_crashes = []   # rolling window: 1=crashed, 0=completed
        self._ep_gates   = []   # rolling window: gates passed per ep

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if done:
                self._ep_crashes.append(1 if info.get("crashed", False) else 0)
                self._ep_gates.append(info.get("gates_this_ep", 0))
                if len(self._ep_crashes) > self.window:
                    self._ep_crashes.pop(0)
                    self._ep_gates.pop(0)

        if self.num_timesteps - self.last_check < self.check_freq:
            return True
        if len(self._ep_crashes) < 20:
            return True
        self.last_check = self.num_timesteps

        crash_ratio = float(np.mean(self._ep_crashes))
        mean_gates  = float(np.mean(self._ep_gates))

        old = self.complexity
        if crash_ratio > self.CRASH_UP:
            self.complexity = max(self.MIN_COMPLEX, self.complexity - self.STEP)
        elif crash_ratio < self.CRASH_DOWN:
            self.complexity = min(self.MAX_COMPLEX, self.complexity + self.STEP)

        if self.verbose:
            arrow = "↓" if self.complexity < old else ("↑" if self.complexity > old else "=")
            print(f"\n[Curriculum] Step {self.num_timesteps:,} | "
                  f"complexity {old:.2f} {arrow} {self.complexity:.2f} | "
                  f"crash={crash_ratio:.2f} | gates={mean_gates:.2f}")

        if abs(self.complexity - old) > 1e-6:
            self.training_env.env_method("set_complexity", self.complexity)
            self._ep_crashes.clear()
            self._ep_gates.clear()

        return True


# ── Training ──────────────────────────────────────────────────────────────────

def _find_latest_checkpoint(checkpoint_dir: str, required_obs_dim: int = 50):
    """Return (model_zip, vecnorm_pkl) of the latest compatible checkpoint, or (None, None).

    Skips checkpoints whose saved observation space doesn't match required_obs_dim
    (e.g. old 42-dim checkpoints are incompatible with new 50-dim env).
    """
    if not os.path.exists(checkpoint_dir):
        return None, None
    zips = [f for f in os.listdir(checkpoint_dir) if f.endswith(".zip")]
    if not zips:
        return None, None

    def _steps(name):
        parts = name.replace(".zip", "").split("_")
        for p in reversed(parts):
            if p.isdigit():
                return int(p)
        return 0

    for latest in sorted(zips, key=_steps, reverse=True):
        model_path = os.path.join(checkpoint_dir, latest)
        try:
            import zipfile, json
            with zipfile.ZipFile(model_path) as zf:
                with zf.open("data") as f:
                    data = json.load(f)
            obs_space = data.get("observation_space", {})
            shape = obs_space.get("_shape", None)
            if shape and shape[0] != required_obs_dim:
                print(f"[Resume] Skip {latest} — obs dim {shape[0]} ≠ {required_obs_dim}")
                continue
        except Exception:
            pass  # Can't inspect → try loading anyway
        # Try both naming patterns:
        #   CheckpointCallback saves: aigp_v2_vecnormalize_21999912_steps.pkl
        #   Our manual save:          aigp_v2_21999912_steps_vecnormalize.pkl
        step_str = latest.replace(".zip", "").split("_")[-2] + "_steps"  # e.g. "21999912_steps"
        prefix   = latest.replace(".zip", "").rsplit("_", 2)[0]           # e.g. "aigp_v2"
        candidates = [
            model_path.replace(".zip", "_vecnormalize.pkl"),
            os.path.join(checkpoint_dir, f"{prefix}_vecnormalize_{step_str}.pkl"),
            os.path.join(checkpoint_dir, "vecnormalize_final.pkl"),
        ]
        vecnorm_path = next((p for p in candidates if os.path.exists(p)), None)
        if vecnorm_path:
            print(f"[Resume] VecNorm:   {os.path.basename(vecnorm_path)}")
        return model_path, vecnorm_path

    return None, None


def train():
    # ── Config ────────────────────────────────────────────────────────────────
    # v3: VEL actions + IROS21 arch (2×128 tanh) + all paper improvements
    #
    # IROS21 improvements enabled:
    #   use_safety_reward=True  → r_s penalty (off-centre gate), coeff=0.5
    #   TrajInitCallback        → Phase-2 distributed init from trajectory history
    #   use_rot_matrix=False    → keep quaternion (checkpoint-compatible with v2 22M)
    #                             set True only for fresh 30M training run
    #
    num_envs          = 12       # IROS21 uses 100+; 12 for consumer hardware
    use_ctbr          = False    # VEL actions — compatible with v2 checkpoint
    use_asym          = False    # asymmetric critic — enable for +sample efficiency
    use_rot_matrix    = False    # True → 60-dim obs (R 3×3), False → 50-dim (quaternion)
    use_safety_reward = True     # IROS21 safety reward (recommended: True)
    model_name        = "aigp_drone_model_v3"
    checkpoint_dir    = "./checkpoints/"
    total_timesteps   = 30_000_000

    # Obs dim: 60 if rot_matrix, else 50
    required_obs_dim = 60 if use_rot_matrix else 50

    resume_path, vecnorm_path = _find_latest_checkpoint(
        checkpoint_dir, required_obs_dim=required_obs_dim
    )
    if resume_path:
        print(f"[Resume] Model:    {resume_path}")
        print(f"[Resume] VecNorm:  {vecnorm_path or 'not found — fresh stats'}")

    # When resuming from a checkpoint trained without distributed init,
    # disable for first 3M fine-tune steps so policy can stabilise, then re-enable.
    dist_init = (resume_path is None)  # fresh run → dist init immediately

    env_kwargs = dict(
        gui=False,
        obs=ObservationType.KIN,
        act=ActionType.VEL,
        complexity=0.0,                  # starts at fixed AIGP track
        use_ctbr=use_ctbr,
        distributed_init=dist_init,
        use_rot_matrix=use_rot_matrix,
        use_safety_reward=use_safety_reward,
    )

    if use_asym:
        # Asymmetric critic: wrap env to inject privileged state (20-dim)
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        from src.control.asym_policy import AsymmetricWrapper, AsymmetricActorCriticPolicy

        def _make_asym_env():
            return AsymmetricWrapper(AIGPRaceAviary(**env_kwargs))

        train_env = SubprocVecEnv([_make_asym_env] * num_envs)
        policy_cls = AsymmetricActorCriticPolicy
        policy_kwargs = dict(actor_hidden=64, critic_hidden=128)
    else:
        train_env = make_vec_env(AIGPRaceAviary, n_envs=num_envs,
                                 env_kwargs=env_kwargs, vec_env_cls=SubprocVecEnv)
        # MlpPolicy — 2×128 tanh (IROS21 paper architecture)
        # Actor 2×128 tanh matches paper exactly; critic slightly larger (256) for better value est.
        policy_cls = "MlpPolicy"
        policy_kwargs = dict(
            activation_fn=nn.Tanh,
            net_arch=dict(pi=[128, 128], vf=[256, 256]),
        )

    if vecnorm_path:
        train_env = VecNormalize.load(vecnorm_path, train_env)
        train_env.training = True
    else:
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

    eval_env = VecNormalize(
        make_vec_env(AIGPRaceAviary, n_envs=1, env_kwargs=env_kwargs),
        norm_obs=True, norm_reward=True, clip_reward=10.0, training=False,
    )

    if resume_path:
        print(f"*** Resume from: {resume_path} ***")
        # Higher LR when resuming with NEW reward components (safety reward),
        # otherwise policy can't adapt. 3e-4 = fresh-training LR.
        model = PPO.load(
            resume_path, env=train_env,
            tensorboard_log="./tb_logs/",
            learning_rate=linear_schedule(3e-4, 1e-5),
            custom_objects={"learning_rate": 3e-4, "lr_schedule": lambda _: 3e-4},
        )
    else:
        print("*** Init NEW model (v3: 30M steps, 12 envs) ***")
        model = PPO(
            policy_cls,
            train_env,
            policy_kwargs=policy_kwargs,
            verbose=1,
            tensorboard_log="./tb_logs/",
            learning_rate=linear_schedule(3e-4, 1e-6),
            n_steps=4096,          # larger rollout buffer (was 2048)
            batch_size=1024,       # larger minibatch (was 512)
            n_epochs=10,
            ent_coef=0.0005,       # reduced 10x to prevent std blowup (was 0.005)
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            max_grad_norm=0.5,
            device="auto",
        )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(2_000_000 // num_envs, 1),
        save_path=checkpoint_dir,
        name_prefix="aigp_v2",
        save_vecnormalize=True,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="./logs/best_model/",
        log_path="./logs/",
        eval_freq=max(500_000 // num_envs, 1),
        deterministic=True,
        render=False,
    )
    # Continuous-complexity curriculum (IROS21 §III-C.3)
    # Resume case: start near where we left off; fresh case: start at 0.0
    init_complex = 0.10 if resume_path else 0.0
    curriculum_cb = CurriculumCallback(
        check_freq=100_000, window=200,
        init_complexity=init_complex, verbose=1,
    )

    callbacks = [checkpoint_cb, eval_cb, curriculum_cb]

    # ── Phase-1: Re-enable hover-based distributed init (when resuming) ───────
    # Postponed: policy hasn't passed gates yet — dist init only helps once the
    # policy can already do laps. Enabling too early can spawn drone near gate
    # frames, causing PyBullet collision crashes on reset. Re-enable later.
    if resume_path and not dist_init:
        enable_dist_step = 28_000_000   # was 25M — wait for gates>5 first
        dist_init_cb = EnableDistInitCallback(enable_at=enable_dist_step, verbose=1)
        callbacks.append(dist_init_cb)
        print(f" DistInit P1: OFF (re-enables at step {enable_dist_step:,} after policy stabilizes)")

    # ── Phase-2: Trajectory-based distributed init (IROS21 §III-C.2) ─────────
    # Activates when crash_ratio < 0.30 AND buffer has >= 500 states
    traj_init_cb = EnableTrajInitCallback(
        enable_at    = 29_000_000,   # was 25M — only late in training, if at all
        crash_thresh = 0.30,
        window       = 100,
        min_buf      = 500,
        verbose      = 1,
    )
    callbacks.append(traj_init_cb)

    obs_dim = 60 if use_rot_matrix else 50
    print(f"{'='*60}")
    print(f" TRAINING v3: {total_timesteps:,} steps | {num_envs} envs")
    print(f" CTBR: {use_ctbr} | AsymCritic: {use_asym} | DistInit: {dist_init}")
    print(f" Obs: {obs_dim}-dim ({'R(3x3)' if use_rot_matrix else 'quaternion'}) | "
          f"SafetyReward: {use_safety_reward}")
    print(f" Reward: arc-length progress + gate bonus - safety_penalty(coeff=0.5)")
    print(f" Curriculum: continuous complexity [0,1] (init={init_complex:.2f}) "
          f"adapted by crash_ratio")
    print(f" DistInit Phase-2 (traj-based): activates after step 25M + crash<0.30")
    print(f" Resume: {resume_path or 'No -- starting fresh'}")
    print(f"{'='*60}")

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=CallbackList(callbacks),
            reset_num_timesteps=(resume_path is None),
        )
    except KeyboardInterrupt:
        print("\n[!] Interrupted — saving current state...")

    model.save(model_name)
    train_env.save(os.path.join(checkpoint_dir, "vecnormalize_final.pkl"))
    print(f"Saved: {model_name}.zip")


if __name__ == "__main__":
    train()
