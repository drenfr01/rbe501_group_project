"""SAC training, checkpoint repository, paired evaluation, and sim acceptance gate for `SO101PickPlaceReal-v0`."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from rbe_501_so101.config import (
    GripperConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceDynamicsConfig,
    RealPickPlaceRLConfig,
    RealPickPlaceTrainConfig,
    SimAcceptanceGateConfig,
)
from rbe_501_so101.core.primitives import to_json_value
from rbe_501_so101.envs.pick_place_real_env import SO101PickPlaceRealEnv
from rbe_501_so101.envs.real_pick_place_obs import (
    ARM_DOF,
    RealPickPlaceObservationBuilder,
    ResidualPolicy,
    ZeroResidualPolicy,
)

REPO_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class RealPickPlaceEpisodeMetrics:
    """Outcome diagnostics collected from one complete evaluation episode."""

    seed: int
    grasped: bool
    success: bool
    final_xy_error_mm: float | None
    descend_xy_err_mm: float
    descend_z_err_mm: float
    mean_abs_action_delta_deg: float
    episode_return: float
    steps: int
    cube_mass_kg: float


@dataclass(frozen=True)
class RealPickPlaceEvalSummary:
    """Aggregate statistics across `n_episodes` paired evaluation rollouts."""

    label: str
    n_episodes: int
    grasp_rate: float
    success_rate: float
    mean_xy_error_mm: float | None
    p90_xy_error_mm: float | None
    mean_descend_xy_err_mm: float
    mean_descend_z_err_mm: float
    mean_action_delta_deg: float
    mean_return: float
    episodes: tuple[RealPickPlaceEpisodeMetrics, ...]


@dataclass(frozen=True)
class GateCheck:
    """Single pass/fail criterion in the pre-hardware sim acceptance gate."""

    name: str
    passed: bool
    actual: float | None
    threshold: str


@dataclass(frozen=True)
class SimAcceptanceResult:
    """Full paired nominal + DR evaluation comparing an RL policy against the classical baseline."""

    passed: bool
    checks: tuple[GateCheck, ...]
    nominal_policy: RealPickPlaceEvalSummary
    nominal_baseline: RealPickPlaceEvalSummary
    dr_policy: RealPickPlaceEvalSummary
    dr_baseline: RealPickPlaceEvalSummary


class SB3ResidualPolicy:
    """`ResidualPolicy` adapter wrapping a trained SB3 `SAC` model and frozen `VecNormalize` stats."""

    def __init__(self, model: SAC, vec_norm: VecNormalize | None, *, history_len: int, max_residual_rad: float) -> None:
        """Bind loaded SAC model, optional observation normalizer, and deployment metadata."""
        self._model = model
        self._vec_norm = vec_norm
        self.history_len = history_len
        self.max_residual_rad = max_residual_rad
        self.obs_dim = RealPickPlaceObservationBuilder(history_len).obs_dim

    def reset(self) -> None:
        """Stateless MLP policy; no per-episode hidden state to reset."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Normalize `obs` if statistics are attached and return deterministic 5D action in `[-1, 1]`."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape != (self.obs_dim,):
            raise ValueError(f"Expected obs shape {(self.obs_dim,)}, got {arr.shape}")
        normed = self._vec_norm.normalize_obs(arr) if self._vec_norm is not None else arr
        action, _ = self._model.predict(normed, deterministic=True)
        return np.clip(np.asarray(action, dtype=np.float32).reshape(ARM_DOF), -1.0, 1.0)


@dataclass(frozen=True)
class RealPickPlacePolicyRepository:
    """Repository owning run metadata, SAC checkpoints, `VecNormalize` stats, and eval artifacts."""

    root: Path

    def save_run_config(self, rl_cfg: RealPickPlaceRLConfig, train_cfg: RealPickPlaceTrainConfig) -> Path:
        """Persist schema-versioned RL and training configuration beside checkpoints."""
        self.root.mkdir(parents=True, exist_ok=True)
        obs_dim = RealPickPlaceObservationBuilder(rl_cfg.history_len).obs_dim
        payload = {
            "schema": REPO_SCHEMA_VERSION,
            "obs_dim": obs_dim,
            "action_dim": ARM_DOF,
            "rl_config": to_json_value(rl_cfg),
            "train_config": to_json_value(train_cfg),
        }
        path = self.root / "run_config.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load_run_config(self) -> dict[str, Any]:
        """Load and validate the saved run configuration dictionary."""
        raw = json.loads((self.root / "run_config.json").read_text(encoding="utf-8"))
        if raw.get("schema") != REPO_SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema version: {raw.get('schema')}")
        return raw

    def load_rl_config(self) -> RealPickPlaceRLConfig:
        """Reconstruct `RealPickPlaceRLConfig` from saved `run_config.json`."""
        raw = self.load_run_config()["rl_config"]
        dyn_raw = raw["dynamics"]
        dyn = RealPickPlaceDynamicsConfig(
            **{
                **dyn_raw,
                "kp_scale_range": tuple(dyn_raw["kp_scale_range"]),
                "stiction_scale_range": tuple(dyn_raw["stiction_scale_range"]),
                "delay_steps_range": tuple(dyn_raw["delay_steps_range"]),
                "cube_mass_range_kg": tuple(dyn_raw["cube_mass_range_kg"]),
                "calibration_path": str(dyn_raw["calibration_path"]),
            }
        )
        return RealPickPlaceRLConfig(
            **{
                **raw,
                "pickup_radial_range_m": tuple(raw["pickup_radial_range_m"]),
                "dest_radial_range_m": tuple(raw["dest_radial_range_m"]),
                "dynamics": dyn,
            }
        )

    def save_checkpoint(self, model: SAC, vec_norm: VecNormalize | None, tag: str = "final") -> Path:
        """Save SB3 `model.zip` and optional `vecnormalize.pkl` under `root/<tag>/`."""
        folder = self.root / tag
        folder.mkdir(parents=True, exist_ok=True)
        model.save(str(folder / "model.zip"))
        if vec_norm is not None:
            vec_norm.save(str(folder / "vecnormalize.pkl"))
        return folder

    def load_policy(self, tag: str = "best", *, device: str = "cpu") -> SB3ResidualPolicy:
        """Load `tag` checkpoint (falling back to `final` if requested explicitly) with frozen normalizer."""
        meta = self.load_run_config()
        history_len = int(meta["rl_config"]["history_len"])
        max_res = float(meta["rl_config"]["max_residual_rad"])
        obs_dim = int(meta["obs_dim"])
        folder = self.root / tag
        model = SAC.load(str(folder / "model.zip"), device=device)
        vec_path = folder / "vecnormalize.pkl"
        vec_norm = _load_frozen_vecnorm(vec_path, obs_dim) if vec_path.is_file() else None
        return SB3ResidualPolicy(model, vec_norm, history_len=history_len, max_residual_rad=max_res)

    def save_json(self, filename: str, payload: Any) -> Path:
        """Write a JSON artifact (`eval_history.json`, `eval_report.json`, etc.) into `root`."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / filename
        path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
        return path


def make_env_factory(
    rl_cfg: RealPickPlaceRLConfig,
    seed: int,
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    pp_cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    gripper_cfg: GripperConfig = GripperConfig(),
) -> Callable[[], gym.Env]:
    """Build a picklable Gymnasium factory for `SubprocVecEnv` or `DummyVecEnv` workers."""

    def _init() -> gym.Env:
        env = SO101PickPlaceRealEnv(env_cfg=env_cfg, rl_cfg=rl_cfg, pp_cfg=pp_cfg, gripper_cfg=gripper_cfg)
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def build_training_vec_env(rl_cfg: RealPickPlaceRLConfig, train_cfg: RealPickPlaceTrainConfig) -> VecEnv:
    """Create vectorized `SO101PickPlaceReal-v0` (wrapping in `VecNormalize` only if `norm_obs=True`)."""
    worker_rl_cfg = replace(rl_cfg, plan_pool_size=train_cfg.plan_pool_size)
    factories = [make_env_factory(worker_rl_cfg, train_cfg.seed + i * 101) for i in range(train_cfg.n_envs)]
    vec_env: VecEnv = SubprocVecEnv(factories) if (train_cfg.use_subproc and train_cfg.n_envs > 1) else DummyVecEnv(factories)
    if train_cfg.norm_obs:
        return VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=train_cfg.obs_clip)
    return vec_env


def evaluate_policy(
    policy: ResidualPolicy,
    rl_cfg: RealPickPlaceRLConfig,
    *,
    n_episodes: int,
    seed_offset: int,
    label: str,
) -> RealPickPlaceEvalSummary:
    """Evaluate any `ResidualPolicy` across `n_episodes` fresh, unpooled, deterministically seeded tasks."""
    eval_cfg = replace(rl_cfg, plan_pool_size=0)
    env = SO101PickPlaceRealEnv(rl_cfg=eval_cfg)
    try:
        episodes = tuple(_run_eval_episode(env, policy, seed_offset + i) for i in range(n_episodes))
    finally:
        env.close()
    return _summarize_episodes(label, episodes)


def evaluate_sim_acceptance_gate(
    policy: ResidualPolicy,
    rl_cfg: RealPickPlaceRLConfig,
    gate_cfg: SimAcceptanceGateConfig = SimAcceptanceGateConfig(),
) -> SimAcceptanceResult:
    """Run paired baseline vs. RL evaluation on nominal and DR dynamics and verify all hardware gate checks."""
    nom_cfg = replace(rl_cfg, dynamics=rl_cfg.dynamics.for_nominal())
    dr_cfg = rl_cfg
    baseline = ZeroResidualPolicy()
    n, s0 = gate_cfg.n_eval_episodes, gate_cfg.seed_offset
    nom_base = evaluate_policy(baseline, nom_cfg, n_episodes=n, seed_offset=s0, label="nominal_baseline")
    nom_pol = evaluate_policy(policy, nom_cfg, n_episodes=n, seed_offset=s0, label="nominal_policy")
    dr_base = evaluate_policy(baseline, dr_cfg, n_episodes=n, seed_offset=s0 + 1_000, label="dr_baseline")
    dr_pol = evaluate_policy(policy, dr_cfg, n_episodes=n, seed_offset=s0 + 1_000, label="dr_policy")
    checks = _build_gate_checks(nom_pol, dr_pol, gate_cfg)
    return SimAcceptanceResult(
        passed=all(c.passed for c in checks),
        checks=checks,
        nominal_policy=nom_pol,
        nominal_baseline=nom_base,
        dr_policy=dr_pol,
        dr_baseline=dr_base,
    )


class RealPickPlaceEvalCallback(BaseCallback):
    """Periodic paired nominal + DR evaluator saving the best checkpoint and logging paper curves."""

    def __init__(
        self,
        repo: RealPickPlacePolicyRepository,
        rl_cfg: RealPickPlaceRLConfig,
        train_cfg: RealPickPlaceTrainConfig,
        vec_norm: VecNormalize | None,
    ) -> None:
        super().__init__(verbose=1)
        self._repo = repo
        self._rl_cfg = rl_cfg
        self._train_cfg = train_cfg
        self._vec_norm = vec_norm
        self._next_eval_step = train_cfg.eval_freq
        self._best_score: tuple[float, float, float] = (-1.0, -1e9, -1e9)
        self.history: list[dict[str, Any]] = []

    def _on_step(self) -> bool:
        """Trigger validation whenever total environment timesteps cross the next `eval_freq` boundary."""
        if self.num_timesteps < self._next_eval_step:
            return True
        self._next_eval_step += self._train_cfg.eval_freq
        self._run_validation()
        return True

    def _run_validation(self) -> None:
        """Evaluate current deterministic policy on nominal + DR slices and checkpoint if best."""
        policy = self._snapshot_policy()
        nom_cfg = replace(self._rl_cfg, dynamics=self._rl_cfg.dynamics.for_nominal())
        n, s0 = self._train_cfg.eval_episodes, self._train_cfg.eval_seed_offset
        nom = evaluate_policy(policy, nom_cfg, n_episodes=n, seed_offset=s0, label="val_nominal")
        dr = evaluate_policy(policy, self._rl_cfg, n_episodes=n, seed_offset=s0 + 500, label="val_dr")
        entry = _eval_history_entry(self.num_timesteps, nom, dr)
        self.history.append(entry)
        self._repo.save_json("eval_history.json", self.history)
        score = (
            0.5 * (nom.success_rate + dr.success_rate),
            -(dr.mean_xy_error_mm if dr.mean_xy_error_mm is not None else 999.0),
            dr.mean_return,
        )
        is_best = score > self._best_score
        if is_best:
            self._best_score = score
            self._repo.save_checkpoint(self.model, self._vec_norm, tag="best")
        print(_format_eval_line(self.num_timesteps, nom, dr, is_best), flush=True)

    def _snapshot_policy(self) -> SB3ResidualPolicy:
        """Build a frozen inference wrapper around the live SAC model and optional obs normalizer."""
        frozen_norm = _clone_frozen_vecnorm(self._vec_norm) if self._vec_norm is not None else None
        return SB3ResidualPolicy(
            self.model, frozen_norm, history_len=self._rl_cfg.history_len, max_residual_rad=self._rl_cfg.max_residual_rad
        )


def train_real_pick_place_sac(
    repo: RealPickPlacePolicyRepository,
    rl_cfg: RealPickPlaceRLConfig = RealPickPlaceRLConfig(),
    train_cfg: RealPickPlaceTrainConfig = RealPickPlaceTrainConfig(),
    gate_cfg: SimAcceptanceGateConfig = SimAcceptanceGateConfig(),
) -> SimAcceptanceResult:
    """Train SAC on `SO101PickPlaceReal-v0`, save best/final checkpoints, and run the sim acceptance gate."""
    repo.save_run_config(rl_cfg, train_cfg)
    vec_env = build_training_vec_env(rl_cfg, train_cfg)
    vec_norm = vec_env if isinstance(vec_env, VecNormalize) else None
    try:
        model = SAC(
            "MlpPolicy",
            vec_env,
            learning_rate=train_cfg.learning_rate,
            buffer_size=train_cfg.buffer_size,
            learning_starts=train_cfg.learning_starts,
            batch_size=train_cfg.batch_size,
            gamma=train_cfg.gamma,
            tau=train_cfg.tau,
            train_freq=train_cfg.train_freq,
            gradient_steps=train_cfg.gradient_steps,
            policy_kwargs={"net_arch": list(train_cfg.net_arch)},
            seed=train_cfg.seed,
            device=train_cfg.device,
            verbose=0,
        )
        cb = RealPickPlaceEvalCallback(repo, rl_cfg, train_cfg, vec_norm)
        model.learn(total_timesteps=train_cfg.total_timesteps, callback=cb, progress_bar=False)
        repo.save_checkpoint(model, vec_norm, tag="final")
        repo.save_json("eval_history.json", cb.history)
    finally:
        vec_env.close()

    eval_tag = "best" if (repo.root / "best" / "model.zip").is_file() else "final"
    best_policy = repo.load_policy(eval_tag, device=train_cfg.device)
    result = evaluate_sim_acceptance_gate(best_policy, rl_cfg, gate_cfg)
    repo.save_json("eval_report.json", {"evaluated_tag": eval_tag, "acceptance": asdict(result)})
    return result


def format_acceptance_report(result: SimAcceptanceResult) -> str:
    """Format a compact plain-text A/B summary and gate verdict for terminal output."""
    lines = [
        f"=== Sim Acceptance Gate: {'PASS' if result.passed else 'FAIL'} ===",
        _format_summary_row(result.nominal_baseline),
        _format_summary_row(result.nominal_policy),
        _format_summary_row(result.dr_baseline),
        _format_summary_row(result.dr_policy),
        "--- Gate Checks ---",
    ]
    for c in result.checks:
        val = "N/A" if c.actual is None else f"{c.actual:.2f}"
        lines.append(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: actual={val} (req {c.threshold})")
    return "\n".join(lines)


def _run_eval_episode(
    env: SO101PickPlaceRealEnv, policy: ResidualPolicy, seed: int
) -> RealPickPlaceEpisodeMetrics:
    """Roll out a single episode with `policy` on `seed` and extract structured metrics."""
    policy.reset()
    obs, info = env.reset(seed=seed)
    total_r, steps, done = 0.0, 0, False
    while not done:
        action = policy.predict(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_r += float(reward)
        steps += 1
        done = terminated or truncated
    return RealPickPlaceEpisodeMetrics(
        seed=seed,
        grasped=bool(info["grasped"]),
        success=bool(info["success"]),
        final_xy_error_mm=None if info["final_xy_error_mm"] is None else float(info["final_xy_error_mm"]),
        descend_xy_err_mm=float(info["descend_xy_err_mm"] or 0.0),
        descend_z_err_mm=float(info["descend_z_err_mm"] or 0.0),
        mean_abs_action_delta_deg=float(info["mean_abs_action_delta_deg"]),
        episode_return=total_r,
        steps=steps,
        cube_mass_kg=float(info["episode_dynamics"]["cube_mass_kg"]),
    )


def _summarize_episodes(label: str, episodes: tuple[RealPickPlaceEpisodeMetrics, ...]) -> RealPickPlaceEvalSummary:
    """Compute aggregate grasp/success rates, placement accuracy, smoothness, and mean return."""
    n = len(episodes)
    xy = [e.final_xy_error_mm for e in episodes if e.final_xy_error_mm is not None]
    return RealPickPlaceEvalSummary(
        label=label,
        n_episodes=n,
        grasp_rate=float(np.mean([e.grasped for e in episodes])),
        success_rate=float(np.mean([e.success for e in episodes])),
        mean_xy_error_mm=float(np.mean(xy)) if xy else None,
        p90_xy_error_mm=float(np.percentile(xy, 90)) if xy else None,
        mean_descend_xy_err_mm=float(np.mean([e.descend_xy_err_mm for e in episodes])),
        mean_descend_z_err_mm=float(np.mean([abs(e.descend_z_err_mm) for e in episodes])),
        mean_action_delta_deg=float(np.mean([e.mean_abs_action_delta_deg for e in episodes])),
        mean_return=float(np.mean([e.episode_return for e in episodes])),
        episodes=episodes,
    )


def _build_gate_checks(
    nom: RealPickPlaceEvalSummary, dr: RealPickPlaceEvalSummary, cfg: SimAcceptanceGateConfig
) -> tuple[GateCheck, ...]:
    """Evaluate all pre-hardware sim acceptance criteria."""
    xy_ok = dr.mean_xy_error_mm is not None and dr.mean_xy_error_mm <= cfg.max_mean_xy_error_mm
    return (
        GateCheck("nominal_success_rate", nom.success_rate >= cfg.nominal_min_success_rate, nom.success_rate, f">= {cfg.nominal_min_success_rate:.2f}"),
        GateCheck("dr_success_rate", dr.success_rate >= cfg.dr_min_success_rate, dr.success_rate, f">= {cfg.dr_min_success_rate:.2f}"),
        GateCheck("dr_mean_xy_error_mm", xy_ok, dr.mean_xy_error_mm, f"<= {cfg.max_mean_xy_error_mm:.2f} mm"),
        GateCheck("dr_mean_descend_z_err_mm", dr.mean_descend_z_err_mm <= cfg.max_descend_z_err_mm, dr.mean_descend_z_err_mm, f"<= {cfg.max_descend_z_err_mm:.2f} mm"),
        GateCheck("dr_mean_action_delta_deg", dr.mean_action_delta_deg <= cfg.max_mean_action_delta_deg, dr.mean_action_delta_deg, f"<= {cfg.max_mean_action_delta_deg:.2f} deg"),
    )


def _load_frozen_vecnorm(vec_path: Path, obs_dim: int) -> VecNormalize:
    """Load saved `VecNormalize` stats onto a lightweight dummy Box space without constructing MuJoCo."""
    dummy = DummyVecEnv([lambda: _ObsOnlyEnv(obs_dim)])
    vn = VecNormalize.load(str(vec_path), dummy)
    vn.training = False
    vn.norm_reward = False
    return vn


def _clone_frozen_vecnorm(src: VecNormalize) -> VecNormalize:
    """Clone running observation mean/var from an active training `VecNormalize` for inference."""
    obs_dim = int(src.observation_space.shape[0])
    dummy = DummyVecEnv([lambda: _ObsOnlyEnv(obs_dim)])
    vn = VecNormalize(dummy, norm_obs=src.norm_obs, norm_reward=False, clip_obs=src.clip_obs)
    vn.obs_rms.mean = src.obs_rms.mean.copy()
    vn.obs_rms.var = src.obs_rms.var.copy()
    vn.obs_rms.count = float(src.obs_rms.count)
    vn.training = False
    return vn


class _ObsOnlyEnv(gym.Env[np.ndarray, np.ndarray]):
    """Zero-cost space stub so `VecNormalize.load` never spawns MuJoCo during inference or on hardware."""

    def __init__(self, obs_dim: int) -> None:
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ARM_DOF,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}


def _eval_history_entry(step: int, nom: RealPickPlaceEvalSummary, dr: RealPickPlaceEvalSummary) -> dict[str, Any]:
    """Compact per-checkpoint summary dictionary for `eval_history.json`."""
    return {
        "timesteps": step,
        "nominal_grasp_rate": nom.grasp_rate,
        "nominal_success_rate": nom.success_rate,
        "nominal_mean_xy_mm": nom.mean_xy_error_mm,
        "nominal_descend_z_mm": nom.mean_descend_z_err_mm,
        "nominal_return": nom.mean_return,
        "dr_grasp_rate": dr.grasp_rate,
        "dr_success_rate": dr.success_rate,
        "dr_mean_xy_mm": dr.mean_xy_error_mm,
        "dr_descend_z_mm": dr.mean_descend_z_err_mm,
        "dr_action_delta_deg": dr.mean_action_delta_deg,
        "dr_return": dr.mean_return,
    }


def _format_eval_line(step: int, nom: RealPickPlaceEvalSummary, dr: RealPickPlaceEvalSummary, is_best: bool) -> str:
    """Format one single-line progress update printed during SAC training."""
    xy_s = "N/A" if dr.mean_xy_error_mm is None else f"{dr.mean_xy_error_mm:4.2f}mm"
    star = " [BEST]" if is_best else ""
    return (
        f"[step {step:7d}] nom_succ={nom.success_rate*100:5.1f}% | "
        f"dr_grasp={dr.grasp_rate*100:5.1f}% dr_succ={dr.success_rate*100:5.1f}% "
        f"xy={xy_s} |desc_z|={dr.mean_descend_z_err_mm:4.1f}mm "
        f"smooth={dr.mean_action_delta_deg:4.2f}deg ret={dr.mean_return:+6.1f}{star}"
    )


def _format_summary_row(s: RealPickPlaceEvalSummary) -> str:
    """Format one row of the A/B comparison table."""
    xy_s = "N/A" if s.mean_xy_error_mm is None else f"{s.mean_xy_error_mm:5.2f}mm (p90 {s.p90_xy_error_mm:5.2f}mm)"
    return (
        f"  {s.label:18s}: grasp={s.grasp_rate*100:5.1f}% succ={s.success_rate*100:5.1f}% | "
        f"xy={xy_s:22s} | |desc_z|={s.mean_descend_z_err_mm:4.1f}mm | "
        f"smooth={s.mean_action_delta_deg:4.2f}deg | ret={s.mean_return:+6.1f}"
    )


def _json_safe(obj: Any) -> Any:
    """Convert Path and NumPy scalar/array values recursively to JSON-serializable Python types."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj
