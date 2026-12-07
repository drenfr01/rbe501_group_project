"""Domain configuration for RL training, dynamics randomization, and acceptance gates (Layer 3)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import pi, radians
from pathlib import Path
from typing import Literal, Self

from rbe_501_so101.core.config import (
    CHECKPOINTS_DIR,
    DEFAULT_CALIBRATION_FILE,
    validate_range,
)


class RlAlgorithm(StrEnum):
    """Supported reinforcement learning algorithms."""

    SAC = "sac"
    PPO = "ppo"


class BaselineName(StrEnum):
    """Classical baseline controller names for reach/manipulation benchmarks."""

    IK_HOLD = "ik_hold"
    GRAVITY_COMP = "gravity_comp"
    INTEGRAL = "integral"


class CorrectionKind(StrEnum):
    """Classification of a learned residual policy's compensation mechanism."""

    FEEDBACK = "feedback"
    FEEDFORWARD = "feedforward"
    INCONCLUSIVE = "inconclusive"


class CheckpointTag(StrEnum):
    """Standard RL checkpoint selection tags."""

    BEST = "best"
    FINAL = "final"


@dataclass(frozen=True)
class TrainConfig:
    """RL training hyperparameters, evaluation protocol, and success thresholds."""

    algo: RlAlgorithm | str = RlAlgorithm.SAC
    timesteps: int = 300_000
    seeds: tuple[int, ...] = (0, 1, 2)
    learning_rate: float = 3e-4
    batch_size: int = 256
    gamma: float = 0.98
    model_dir: Path = field(default=CHECKPOINTS_DIR / "reach")
    eval_episodes: int = 20
    eval_seed_offset: int = 10_000
    holding_window_steps: int = 30
    success_mean_m: float = 0.005
    success_p95_m: float = 0.010
    holding_joint_speed_max_rad_s: float = 0.05
    model_filename: str = "model.zip"
    vecnormalize_filename: str = "vecnormalize.pkl"
    checkpoint_freq_steps: int = 25_000
    checkpoint_dirname: str = "checkpoint"
    checkpoint_log_filename: str = "checkpoint_log.json"
    replay_buffer_filename: str = "replay_buffer.pkl"
    run_config_filename: str = "run_config.json"
    monitor_stem: str = "train"


@dataclass(frozen=True)
class SacTuning:
    """Vectorization and SAC settings that vary between experiment presets."""

    n_envs: int = 1
    gradient_steps: int = 1
    buffer_size: int = 300_000
    target_entropy: float | Literal["auto"] = "auto"
    use_sde: bool = False
    norm_reward: bool = False


@dataclass(frozen=True)
class RealPickPlaceDynamicsConfig:
    """Hardware-identified dynamics and domain randomization for `SO101PickPlaceReal-v0`."""

    kp_scale_range: tuple[float, float] = (0.85, 1.35)
    stiction_scale_range: tuple[float, float] = (0.75, 1.55)
    stiction_transition_ratio: float = 0.15
    delay_steps_range: tuple[int, int] = (1, 2)
    relative_clip_rad: float | None = radians(10.0)
    quantization_rad: float = 2.0 * pi / 4096.0
    cube_mass_range_kg: tuple[float, float] = (0.005, 0.025)
    table_z_jitter_m: float = 0.003
    enable_stiction: bool = True
    use_actuator_calibration: bool = True
    calibration_path: str = DEFAULT_CALIBRATION_FILE
    nominal_kp_scale: float = 1.15
    nominal_stiction_scale: float = 1.15
    nominal_delay_steps: int = 2

    def __post_init__(self) -> None:
        """Validate all randomization ranges and non-negative physical parameters."""
        validate_range("kp_scale_range", self.kp_scale_range, min_val=1e-3)
        validate_range("stiction_scale_range", self.stiction_scale_range, min_val=0.0)
        validate_range("cube_mass_range_kg", self.cube_mass_range_kg, min_val=1e-4)
        if self.delay_steps_range[0] < 0 or self.delay_steps_range[0] > self.delay_steps_range[1]:
            raise ValueError("delay_steps_range must satisfy 0 <= low <= high")
        if self.table_z_jitter_m < 0.0 or self.quantization_rad < 0.0 or self.stiction_transition_ratio < 0.0:
            raise ValueError("table_z_jitter_m, quantization_rad, and stiction_transition_ratio must be >= 0")

    def for_nominal(self) -> Self:
        """Return deterministic hardware-matched dynamics (zero jitter) for replay and evaluation."""
        return replace(
            self,
            kp_scale_range=(self.nominal_kp_scale, self.nominal_kp_scale),
            stiction_scale_range=(self.nominal_stiction_scale, self.nominal_stiction_scale),
            delay_steps_range=(self.nominal_delay_steps, self.nominal_delay_steps),
            table_z_jitter_m=0.0,
        )


@dataclass(frozen=True)
class RealPickPlaceRLConfig:
    """Configuration for `SO101PickPlaceReal-v0` hardware-observable 5D residual RL."""

    history_len: int = 6
    max_residual_rad: float = radians(8.0)
    pickup_radial_range_m: tuple[float, float] = (0.140, 0.270)
    pickup_azimuth_max_deg: float = 55.0
    dest_radial_range_m: tuple[float, float] = (0.160, 0.230)
    dest_azimuth_max_deg: float = 45.0
    min_transfer_dist_m: float = 0.080
    end_settle_steps: int = 6
    close_steps: int = 40
    release_steps: int = 25
    post_retreat_settle_steps: int = 12
    plan_pool_size: int = 0
    w_joint_track: float = 1.0
    joint_track_scale_rad: float = 0.05
    w_cart_track: float = 1.0
    cart_track_scale_m: float = 0.012
    w_action_delta: float = 0.50
    w_action_norm: float = 0.05
    w_table_violation: float = 2.0
    w_shield_clip: float = 1.0
    grasp_bonus: float = 10.0
    drop_penalty: float = 15.0
    place_exp_scale_m: float = 0.010
    place_exp_bonus: float = 15.0
    place_success_bonus: float = 15.0
    place_tight_bonus: float = 10.0
    success_tol_m: float = 0.010
    tight_tol_m: float = 0.005
    dynamics: RealPickPlaceDynamicsConfig = field(default_factory=RealPickPlaceDynamicsConfig)

    def __post_init__(self) -> None:
        """Validate history length, residual cap, workspace bounds, and positive counts."""
        if self.history_len < 1 or self.max_residual_rad <= 0.0:
            raise ValueError("history_len >= 1 and max_residual_rad > 0 required")
        validate_range("pickup_radial_range_m", self.pickup_radial_range_m, min_val=0.05)
        validate_range("dest_radial_range_m", self.dest_radial_range_m, min_val=0.05)
        if self.end_settle_steps < 0 or self.plan_pool_size < 0:
            raise ValueError("end_settle_steps and plan_pool_size must be >= 0")


@dataclass(frozen=True)
class RealPickPlaceTrainConfig:
    """SAC hyperparameters and vectorization settings for `SO101PickPlaceReal-v0`."""

    total_timesteps: int = 100_000
    n_envs: int = 4
    use_subproc: bool = True
    plan_pool_size: int = 64
    seed: int = 0
    learning_rate: float = 3e-4
    buffer_size: int = 100_000
    learning_starts: int = 2_000
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    train_freq: int = 1
    gradient_steps: int = 2
    net_arch: tuple[int, ...] = (256, 256)
    eval_freq: int = 10_000
    eval_episodes: int = 20
    eval_seed_offset: int = 10_000
    norm_obs: bool = False
    obs_clip: float = 10.0
    device: str = "cpu"

    def __post_init__(self) -> None:
        """Validate positive budgets, worker counts, and discount factor."""
        if self.total_timesteps < 1 or self.n_envs < 1 or self.batch_size < 1:
            raise ValueError("total_timesteps, n_envs, and batch_size must be >= 1")
        if self.eval_freq < 1 or self.eval_episodes < 1 or self.plan_pool_size < 0:
            raise ValueError("eval_freq >= 1, eval_episodes >= 1, plan_pool_size >= 0 required")
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")


TaskTrainConfig = RealPickPlaceTrainConfig


@dataclass(frozen=True)
class SimAcceptanceGateConfig:
    """Sim-to-real deployment readiness thresholds checked before real hardware transfer."""

    n_eval_episodes: int = 30
    seed_offset: int = 20_000
    nominal_min_success_rate: float = 0.90
    dr_min_success_rate: float = 0.80
    max_mean_xy_error_mm: float = 5.0
    max_mean_action_delta_deg: float = 2.0
    max_descend_z_err_mm: float = 5.0

    def __post_init__(self) -> None:
        """Validate rates in [0, 1] and positive geometric tolerances."""
        if self.n_eval_episodes < 1:
            raise ValueError("n_eval_episodes must be >= 1")
        for name, rate in (
            ("nominal_min_success_rate", self.nominal_min_success_rate),
            ("dr_min_success_rate", self.dr_min_success_rate),
        ):
            if not (0.0 <= rate <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {rate}")
        if (
            self.max_mean_xy_error_mm <= 0.0
            or self.max_mean_action_delta_deg <= 0.0
            or self.max_descend_z_err_mm <= 0.0
        ):
            raise ValueError("Acceptance tolerances must be strictly positive")
