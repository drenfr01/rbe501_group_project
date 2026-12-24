"""Compatibility facade re-exporting domain-owned configs plus legacy reach/pick-lift presets.

Active modules should prefer importing directly from their domain config module:
- `rbe_501_so101.core.config`
- `rbe_501_so101.kinematics.config`
- `rbe_501_so101.safety.config`
- `rbe_501_so101.perception.config`
- `rbe_501_so101.planning.config`
- `rbe_501_so101.calibration.config`
- `rbe_501_so101.rl.config`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from math import radians
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

from rbe_501_so101.calibration.config import (
    DEFAULT_CHECK_POSES,
    CalibratedSimGateConfig,
    CheckPose,
    GripperCalibrationConfig,
    HardwareConfig,
    JointMappingEntry,
    MirrorConfig,
    PoseCheckConfig,
    SagCheckConfig,
    SagFitConfig,
)
from rbe_501_so101.core.config import (
    CALIBRATION_DIR,
    CHECKPOINTS_DIR,
    CONFIGS_DIR,
    DATA_DIR,
    DEFAULT_CALIBRATION_FILE,
    DEFAULT_CAMERA_CALIBRATION_FILE,
    DEFAULT_CAMERA_WARMUP_FRAMES,
    DEFAULT_GRIPPER_CALIBRATION_FILE,
    DEFAULT_JOINT_MAPPING_FILE,
    DEFAULT_PHYSICAL_SETUP_FILE,
    ENCODER_COUNTS_PER_REV,
    ENCODER_QUANTIZATION_RAD,
    EXPERIMENTS_DIR,
    MEASURED_SETUP_STATUS,
    MODELS_DIR,
    PHYSICAL_CUBE_SIDE_M,
    PICK_LIFT_CHECKPOINTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SIM_CUBE_SIDE_M,
    SIM_PAN_AXIS_XY,
    SIM_ROBOT_MOUNT_POS_M,
    SIM_TABLE_Z_BASE_M,
    SIM_TABLE_Z_WORLD_M,
    AnomalyThresholdsConfig,
    ContactSolverConfig,
    CubeCvConfig,
    CubeDetectorMode,
    DynamicsRandomizationConfig,
    GripperConfig,
    ObjectConfig,
    PathCheckConfig,
    PerturbationConfig,
    RenderConfig,
    ServoEffectsConfig,
    SimConfig,
    resolve_project_path,
)
from rbe_501_so101.kinematics.config import IKConfig, PinchIKConfig
from rbe_501_so101.planning.config import PhysicalPickPlaceConfig, PlannerConfig
from rbe_501_so101.rl.config import (
    RealPickPlaceDynamicsConfig,
    RealPickPlaceRLConfig,
    RealPickPlaceTrainConfig,
    SacTuning,
    SimAcceptanceGateConfig,
    TrainConfig,
)
from rbe_501_so101.safety.config import SafetyConfig

ActionMode = Literal["delta", "residual_ik"]
MassMode = Literal["fixed", "random"]


def _require_finite_scalar(value: float, name: str, *, strictly_positive: bool = False) -> None:
    """Validate that a numeric config scalar is finite and either > 0 or >= 0."""
    if strictly_positive and (not np.isfinite(value) or value <= 0.0):
        raise ValueError(f"{name} must be finite and positive")
    if not strictly_positive and (not np.isfinite(value) or value < 0.0):
        raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class PhysicalEnvironmentConfig:
    """Measured physical desk, cube, clearance, and camera defaults.

    Load verified desk geometry from `calibration.setup.PhysicalSetupRepository`
    (or `calibration.bundle.CalibrationBundleRepository`) rather than duplicating constants.
    """

    robot_mount_pos_m: tuple[float, float, float] = SIM_ROBOT_MOUNT_POS_M
    pan_axis_xy_world_m: tuple[float, float] = SIM_PAN_AXIS_XY
    table_z_base_m: float = 0.00491
    cube_side_m: float = PHYSICAL_CUBE_SIDE_M
    manipulation_table_clearance_m: float = 0.004
    reach_table_clearance_m: float = 0.020
    abort_retreat_z_m: float = 0.050
    camera_device: int = 0
    camera_focus: int = 50
    camera_fourcc: str = "MJPG"
    camera_warmup_frames: int = DEFAULT_CAMERA_WARMUP_FRAMES
    camera_exposure: int | None = None
    setup_path: Path = field(default_factory=lambda: resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE))

    def __post_init__(self) -> None:
        """Reject non-finite geometry, non-positive cube/retreat sizes, or invalid camera warmup."""
        if len(self.robot_mount_pos_m) != 3 or not np.all(np.isfinite(self.robot_mount_pos_m)):
            raise ValueError("robot_mount_pos_m must contain three finite coordinates")
        if len(self.pan_axis_xy_world_m) != 2 or not np.all(np.isfinite(self.pan_axis_xy_world_m)):
            raise ValueError("pan_axis_xy_world_m must contain two finite coordinates")
        if not np.isfinite(self.table_z_base_m):
            raise ValueError("table_z_base_m must be finite")
        _require_finite_scalar(self.cube_side_m, "cube_side_m", strictly_positive=True)
        _require_finite_scalar(self.manipulation_table_clearance_m, "manipulation_table_clearance_m")
        _require_finite_scalar(self.reach_table_clearance_m, "reach_table_clearance_m")
        _require_finite_scalar(self.abort_retreat_z_m, "abort_retreat_z_m", strictly_positive=True)
        if self.camera_warmup_frames < 1:
            raise ValueError("camera_warmup_frames must be at least 1")

    @property
    def pan_axis_xy_base_m(self) -> np.ndarray:
        """`shoulder_pan` XY offset in the `robot_mount` frame (m)."""
        return np.asarray(self.pan_axis_xy_world_m, dtype=float) - np.asarray(self.robot_mount_pos_m[:2], dtype=float)

    @property
    def table_z_world_m(self) -> float:
        """Physical tabletop height expressed in MuJoCo world coordinates (m)."""
        return float(self.robot_mount_pos_m[2] + self.table_z_base_m)

    @property
    def table_z_offset_m(self) -> float:
        """Vertical difference between the physical tabletop and nominal `so101.xml` (m)."""
        return float(self.table_z_world_m - SIM_TABLE_Z_WORLD_M)

    @property
    def cube_rest_z_world_m(self) -> float:
        """World Z of the physical cube center when resting flat on the desk (m)."""
        return float(self.table_z_world_m + self.cube_side_m / 2.0)

    @property
    def cube_rest_z_base_m(self) -> float:
        """`robot_mount`-frame Z of the physical cube center when resting flat on the desk (m)."""
        return float(self.table_z_base_m + self.cube_side_m / 2.0)

    def sim_config(self, parked_bodies: tuple[str, ...] = ("cube",)) -> SimConfig:
        """`SimConfig` shifted to the measured physical table height."""
        return SimConfig(parked_bodies=parked_bodies, table_z_world_m=self.table_z_world_m)

    def object_config(self) -> ObjectConfig:
        """`ObjectConfig` sized to the measured physical cube."""
        return ObjectConfig(side_m=self.cube_side_m)

    def safety_config(self, *, manipulation: bool = False) -> SafetyConfig:
        """`SafetyConfig` tuned for either reaching or close-to-table manipulation."""
        if manipulation:
            return SafetyConfig.for_manipulation(table_clearance_m=self.manipulation_table_clearance_m)
        return SafetyConfig(table_clearance_m=self.reach_table_clearance_m, use_geom_clearance=False)

    def hardware_config(self, *, manipulation: bool = False) -> HardwareConfig:
        """`HardwareConfig` with manipulation-grade joint-limit margin when requested."""
        return HardwareConfig.for_manipulation() if manipulation else HardwareConfig()


@dataclass(frozen=True)
class ProvenanceConfig:
    """Run-manifest file names and the packages whose versions are recorded."""

    manifest_filename: str = "manifest.json"
    patch_filename: str = "uncommitted.patch"
    packages: tuple[str, ...] = ("rbe_501_so101", "mujoco", "lerobot", "torch")


@dataclass(frozen=True)
class ReachTaskConfig:
    """Action interface, episode length, observation extras, and gripper angle."""

    delta_q_max_rad: float = 0.07
    max_episode_steps: int = 150
    gripper_hold_deg: float = 40.0
    action_mode: ActionMode = "delta"
    action_exponent: float = 1.0
    residual_max_rad: float = 0.1
    fine_error_obs: bool = False
    fine_error_clip_m: float = 0.02


@dataclass(frozen=True)
class TargetSamplerConfig:
    """Clearance, radial band (from the shoulder-pan axis), and joint-limit margin."""

    clearance_m: float = 0.025
    radial_min_m: float = 0.12
    radial_max_m: float = 0.32
    joint_limit_margin_rad: float = 0.15
    max_attempts: int = 10_000
    joint_window_rad: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class RewardConfig:
    """Weights of the reach reward."""

    bonus_weight: float = 1.0
    bonus_sigma_m: float = 0.005
    action_penalty: float = 0.01
    distance_scale: float = 100.0
    smoothness_penalty: float = 0.01
    precision_weight: float = 0.0
    precision_eps_m: float = 0.001
    velocity_penalty: float = 0.0
    velocity_radius_m: float = 0.02


@dataclass(frozen=True)
class BenchmarkConfig:
    """Headless throughput benchmark and viewer smoke-test settings."""

    throughput_steps: int = 10_000
    throughput_target_steps_per_s: float = 1_500.0
    smoke_episodes: int = 3
    seed: int = 0


@dataclass(frozen=True)
class EnvOptions:
    """Simulator options a preset (or an evaluation) builds the reach env with."""

    calibration_path: str | None = None
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    randomization: DynamicsRandomizationConfig = field(default_factory=DynamicsRandomizationConfig)
    servo: ServoEffectsConfig = field(default_factory=ServoEffectsConfig)
    target_joint_window_rad: tuple[tuple[float, float], ...] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Inverse of `asdict`, restoring tuples that JSON turned into lists."""
        window = data.get("target_joint_window_rad")
        return cls(
            calibration_path=data["calibration_path"],
            perturbation=PerturbationConfig(**data["perturbation"]),
            randomization=DynamicsRandomizationConfig(**_tuples(data["randomization"])),
            servo=ServoEffectsConfig(**_tuples(data.get("servo", {}))),
            target_joint_window_rad=None if window is None else tuple(tuple(w) for w in window),
        )


def _tuples(data: dict[str, Any]) -> dict[str, Any]:
    """Convert JSON lists back into tuples."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}


@dataclass(frozen=True)
class ExperimentPreset:
    """Everything that defines a reach training variant; saved next to each checkpoint."""

    task: ReachTaskConfig = field(default_factory=ReachTaskConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    sac: SacTuning = field(default_factory=SacTuning)
    env: EnvOptions = field(default_factory=EnvOptions)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable nested dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Inverse of `to_dict`; run configs saved before `env` existed get defaults."""
        env = EnvOptions.from_dict(data["env"]) if "env" in data else EnvOptions()
        return cls(
            task=ReachTaskConfig(**data["task"]),
            reward=RewardConfig(**data["reward"]),
            sac=SacTuning(**data["sac"]),
            env=env,
        )


PARALLEL_SAC = SacTuning(n_envs=4, gradient_steps=2, buffer_size=1_000_000)
LOW_ENTROPY_SAC = SacTuning(**{**asdict(PARALLEL_SAC), "target_entropy": -10.0})
SHAPED_REWARD = RewardConfig(precision_weight=1.0, velocity_penalty=2.0)
CUBIC_ACTION_EXPONENT = 3.0

CALIBRATED_RANDOMIZATION = DynamicsRandomizationConfig(enabled=True)
CALIBRATED_PERTURBATION = PerturbationConfig(
    delay_steps=1, quantization_rad=ENCODER_QUANTIZATION_RAD, randomize_delay=True
)

PRESETS: dict[str, ExperimentPreset] = {
    "legacy": ExperimentPreset(),
    "control_long": ExperimentPreset(sac=PARALLEL_SAC),
    "shaped": ExperimentPreset(
        task=ReachTaskConfig(action_exponent=CUBIC_ACTION_EXPONENT, fine_error_obs=True),
        reward=SHAPED_REWARD,
        sac=LOW_ENTROPY_SAC,
    ),
    "residual_ik": ExperimentPreset(
        task=ReachTaskConfig(action_mode="residual_ik", fine_error_obs=True),
        reward=SHAPED_REWARD,
        sac=LOW_ENTROPY_SAC,
    ),
}
PRESETS["residual_ik_calibrated"] = ExperimentPreset(
    task=PRESETS["residual_ik"].task,
    reward=PRESETS["residual_ik"].reward,
    sac=PRESETS["residual_ik"].sac,
    env=EnvOptions(
        calibration_path=DEFAULT_CALIBRATION_FILE,
        perturbation=CALIBRATED_PERTURBATION,
        randomization=CALIBRATED_RANDOMIZATION,
    ),
)

SIM2REAL_RESIDUAL_MAX_RAD = 0.2
SIM2REAL_KP_SCALE_RANGE = (0.7, 1.4)
SIM2REAL_STICTION_SCALE_RANGE = (0.5, 1.5)
PRESETS["residual_ik_sim2real"] = ExperimentPreset(
    task=replace(
        PRESETS["residual_ik"].task,
        delta_q_max_rad=HardwareConfig().max_command_step_rad,
        residual_max_rad=SIM2REAL_RESIDUAL_MAX_RAD,
    ),
    reward=PRESETS["residual_ik"].reward,
    sac=PRESETS["residual_ik"].sac,
    env=EnvOptions(
        calibration_path=DEFAULT_CALIBRATION_FILE,
        perturbation=CALIBRATED_PERTURBATION,
        randomization=replace(CALIBRATED_RANDOMIZATION, kp_scale_range=SIM2REAL_KP_SCALE_RANGE),
        servo=ServoEffectsConfig(
            stiction=True,
            stiction_scale_range=SIM2REAL_STICTION_SCALE_RANGE,
            relative_clip_rad=radians(HardwareConfig().max_relative_target_deg),
        ),
        target_joint_window_rad=HardwareConfig().sim_joint_window_rad(),
    ),
)

SIM2REAL_SMOOTHNESS_PENALTY = 3.0
PRESETS["residual_ik_sim2real_smooth"] = replace(
    PRESETS["residual_ik_sim2real"],
    reward=replace(PRESETS["residual_ik_sim2real"].reward, smoothness_penalty=SIM2REAL_SMOOTHNESS_PENALTY),
)


@dataclass(frozen=True)
class IntegralControlConfig:
    """Model-free baseline: fraction of the remaining joint error added each step."""

    gain: float = 0.2
    reached_tol_rad: float = 1e-4


@dataclass(frozen=True)
class RobustnessConfig:
    """Phase 2 sweep grid and the transfer-or-retrain thresholds."""

    kp_scales: tuple[float, ...] = (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    delay_steps: tuple[int, ...] = (0, 1)
    quantization_rad: float = ENCODER_QUANTIZATION_RAD
    episodes_per_point: int = 20
    saturation_threshold: float = 0.95
    transfer_max_mean_m: float = 0.002
    max_saturation_fraction: float = 0.05
    experiment_suffix: str = "reach_robustness"


@dataclass(frozen=True)
class AcceptanceConfig:
    """Plan step 15: what a retrained reach policy must pass in calibrated sim."""

    deployment_max_mean_mm: float = 2.0
    max_command_step_deg: float = 0.25
    worst_case_max_mean_mm: float = 5.0
    max_saturation_fraction: float = 0.2
    integral_margin_mm: float = 0.0
    kp_scales: tuple[float, ...] = SIM2REAL_KP_SCALE_RANGE
    stiction_scales: tuple[float, ...] = (SIM2REAL_STICTION_SCALE_RANGE[1],)
    episodes_per_condition: int = 20
    experiment_suffix: str = "acceptance"


@dataclass(frozen=True)
class RealTrialConfig:
    """Phase 3 output naming and the fixed repeatability protocol."""

    experiment_suffix: str = "real_reach"
    repeat_targets: int = 3
    repeats_per_target: int = 10
    fixed_targets_path: Path = DATA_DIR / "targets" / "reach_fixed.json"
    repeat_targets_path: Path = DATA_DIR / "targets" / "reach_repeat.json"
    n_fixed_targets: int = 10


@dataclass(frozen=True)
class ObjectMassConfig:
    """Fixed mass or a uniform per-episode mass range, in kilograms."""

    mode: MassMode = "fixed"
    fixed_kg: float = 0.01
    range_kg: tuple[float, float] = (0.005, 0.02)

    def __post_init__(self) -> None:
        low, high = self.range_kg
        if self.fixed_kg <= 0.0 or low <= 0.0 or low > high:
            raise ValueError(f"masses must be positive with low <= high, got {self}")
        if self.mode not in ("fixed", "random"):
            raise ValueError(f"unknown mass mode {self.mode!r}")

    def sample(self, rng: np.random.Generator) -> float:
        """Choose one object mass for a new episode."""
        if self.mode == "fixed":
            return self.fixed_kg
        return float(rng.uniform(*self.range_kg))


@dataclass(frozen=True)
class ObjectPlacementConfig:
    """Cube spawn radius and azimuth around the pan axis."""

    radial_min_m: float = 0.14
    radial_max_m: float = 0.22
    azimuth_max_deg: float = 40.0


@dataclass(frozen=True)
class PickLiftTaskConfig:
    """Action scaling, episode length, and the lift height that counts as success."""

    delta_q_max_rad: float = 0.07
    delta_gripper_max_rad: float = 0.1
    max_episode_steps: int = 200
    lift_success_m: float = 0.04


@dataclass(frozen=True)
class PickLiftRewardConfig:
    """Weights for reach, grasp, lift, success, and action cost."""

    reach_scale_per_m: float = 10.0
    grasp_bonus: float = 0.25
    lift_weight: float = 1.0
    success_bonus: float = 1.0
    action_penalty: float = 0.01


@dataclass(frozen=True)
class ScriptedPickLiftConfig:
    """Grasp waypoints, phase lengths, and joint rates."""

    pregrasp_height_m: float = 0.05
    grasp_height_m: float = 0.0
    lift_height_m: float = 0.07
    approach_steps: int = 40
    descend_steps: int = 30
    close_steps: int = 30
    arm_rate_rad: float = 0.07
    close_rate_rad: float = 0.05
    lift_rate_rad: float = 0.02


@dataclass(frozen=True)
class ResidualConfig:
    """Residual control: executed action = scripted action + scale * policy action."""

    scale: float = 0.5


@dataclass(frozen=True)
class PickLiftEvalConfig:
    """Mass sweep used to compare fixed-mass and random-mass policies."""

    masses_kg: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02)
    episodes_per_mass: int = 10
    seed_offset: int = 20_000


@dataclass(frozen=True)
class PickLiftConfig:
    """Settings for the pick-and-lift environment."""

    sim: SimConfig = field(
        default_factory=lambda: SimConfig(
            parked_bodies=(), initial_deg=(*SimConfig().initial_deg[:-1], GripperConfig().open_deg)
        )
    )
    task: PickLiftTaskConfig = field(default_factory=PickLiftTaskConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    object: ObjectConfig = field(default_factory=ObjectConfig)
    contact: ContactSolverConfig = field(default_factory=ContactSolverConfig)
    placement: ObjectPlacementConfig = field(default_factory=ObjectPlacementConfig)
    reward: PickLiftRewardConfig = field(default_factory=PickLiftRewardConfig)
    mass: ObjectMassConfig = field(default_factory=ObjectMassConfig)


__all__ = [
    "CALIBRATED_PERTURBATION",
    "CALIBRATED_RANDOMIZATION",
    "CALIBRATION_DIR",
    "CHECKPOINTS_DIR",
    "CONFIGS_DIR",
    "CUBIC_ACTION_EXPONENT",
    "DATA_DIR",
    "DEFAULT_CALIBRATION_FILE",
    "DEFAULT_CAMERA_CALIBRATION_FILE",
    "DEFAULT_CHECK_POSES",
    "DEFAULT_GRIPPER_CALIBRATION_FILE",
    "DEFAULT_JOINT_MAPPING_FILE",
    "DEFAULT_PHYSICAL_SETUP_FILE",
    "ENCODER_COUNTS_PER_REV",
    "ENCODER_QUANTIZATION_RAD",
    "EXPERIMENTS_DIR",
    "LOW_ENTROPY_SAC",
    "MEASURED_SETUP_STATUS",
    "MODELS_DIR",
    "PARALLEL_SAC",
    "PICK_LIFT_CHECKPOINTS_DIR",
    "PRESETS",
    "PROJECT_ROOT",
    "REPORTS_DIR",
    "SHAPED_REWARD",
    "SIM2REAL_KP_SCALE_RANGE",
    "SIM2REAL_RESIDUAL_MAX_RAD",
    "SIM2REAL_SMOOTHNESS_PENALTY",
    "SIM2REAL_STICTION_SCALE_RANGE",
    "SIM_CUBE_SIDE_M",
    "SIM_PAN_AXIS_XY",
    "SIM_ROBOT_MOUNT_POS_M",
    "SIM_TABLE_Z_BASE_M",
    "SIM_TABLE_Z_WORLD_M",
    "AcceptanceConfig",
    "ActionMode",
    "AnomalyThresholdsConfig",
    "BenchmarkConfig",
    "CalibratedSimGateConfig",
    "CheckPose",
    "ContactSolverConfig",
    "CubeCvConfig",
    "CubeDetectorMode",
    "DynamicsRandomizationConfig",
    "EnvOptions",
    "ExperimentPreset",
    "GripperCalibrationConfig",
    "GripperConfig",
    "HardwareConfig",
    "IKConfig",
    "IntegralControlConfig",
    "JointMappingEntry",
    "MassMode",
    "MirrorConfig",
    "ObjectConfig",
    "ObjectMassConfig",
    "ObjectPlacementConfig",
    "PathCheckConfig",
    "PerturbationConfig",
    "PhysicalEnvironmentConfig",
    "PhysicalPickPlaceConfig",
    "PickLiftConfig",
    "PickLiftEvalConfig",
    "PickLiftRewardConfig",
    "PickLiftTaskConfig",
    "PinchIKConfig",
    "PlannerConfig",
    "PoseCheckConfig",
    "ProvenanceConfig",
    "ReachTaskConfig",
    "RealPickPlaceDynamicsConfig",
    "RealPickPlaceRLConfig",
    "RealPickPlaceTrainConfig",
    "RealTrialConfig",
    "RenderConfig",
    "ResidualConfig",
    "RewardConfig",
    "RobustnessConfig",
    "SacTuning",
    "SafetyConfig",
    "SagCheckConfig",
    "SagFitConfig",
    "ScriptedPickLiftConfig",
    "ServoEffectsConfig",
    "SimAcceptanceGateConfig",
    "SimConfig",
    "TargetSamplerConfig",
    "TrainConfig",
    "resolve_project_path",
]
