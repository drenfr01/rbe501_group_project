"""Central configuration: every tunable constant for simulation, tasks, and training."""

from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from math import pi, radians
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"
ENCODER_COUNTS_PER_REV = 4096
PICK_LIFT_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "pick-lift checkpoint"
DEFAULT_PHYSICAL_SETUP_FILE = "configs/vision/physical_setup.json"
MEASURED_SETUP_STATUS = "MEASURED_FOR_LOCALIZATION_VALIDATION"

# Nominal MuJoCo model geometry (models/so101/so101.xml) shared across sim configs.
SIM_ROBOT_MOUNT_POS_M: tuple[float, float, float] = (-0.20, 0.0, 0.4775)
SIM_TABLE_Z_WORLD_M: float = 0.475
SIM_TABLE_Z_BASE_M: float = SIM_TABLE_Z_WORLD_M - SIM_ROBOT_MOUNT_POS_M[2]
SIM_CUBE_SIDE_M: float = 0.025
SIM_PAN_AXIS_XY: tuple[float, float] = (-0.1611647, 0.0)


@dataclass(frozen=True)
class SimConfig:
    """MuJoCo model location, control-loop timing, home pose, and actuator limits."""

    model_path: Path = MODELS_DIR / "so101" / "so101.xml"
    timestep_s: float = 0.001
    n_substeps: int = 33
    initial_deg: tuple[float, ...] = (0.0, -20.0, 40.0, 15.0, 0.0, 40.0)
    stall_torque_nm: float = 2.9
    arm_joints: tuple[str, ...] = (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
    )
    gripper_joint: str = "gripper"
    actuator_suffix: str = "_motor"
    tcp_site: str = "gripper_site"
    target_mocap_body: str = "reach_target"
    target_site: str = "reach_target_site"
    payload_body: str = "gripper_link"
    radial_axis_joint: str = "shoulder_pan"
    robot_root_body: str = "robot_mount"
    table_body: str = "table_frame"
    table_top_geom: str = "table_top"
    parked_bodies: tuple[str, ...] = ("cube",)
    calibration_path: Path | None = None
    table_z_world_m: float | None = None

    @property
    def control_dt(self) -> float:
        """Duration of one policy step in seconds."""
        return self.n_substeps * self.timestep_s

    @property
    def joints(self) -> tuple[str, ...]:
        """All actuated joints: arm joints followed by the gripper."""
        return (*self.arm_joints, self.gripper_joint)


@dataclass(frozen=True)
class RenderConfig:
    """Offscreen image size and default viewer camera placement."""

    width: int = 640
    height: int = 480
    render_fps: int = 30
    lookat: tuple[float, float, float] = (0.02, 0.0, 0.5)
    distance: float = 1.05
    azimuth: float = 135.0
    elevation: float = -22.0


ActionMode = Literal["delta", "residual_ik"]


@dataclass(frozen=True)
class ReachTaskConfig:
    """Action interface, episode length, observation extras, and gripper angle.

    `action_mode="delta"` adds `sign(a)|a|^action_exponent * delta_q_max_rad` to
    the joint command each step. `"residual_ik"` solves IK at reset and drives
    the command (at most `delta_q_max_rad` per step) toward the IK pose plus
    `residual_max_rad * sign(a)|a|^action_exponent`; the IK pose is observed.
    `fine_error_obs` appends the target error clipped to `fine_error_clip_m`
    and scaled to [-1, 1], so millimeter errors survive normalization.
    """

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
    """Clearance, radial band (from the shoulder-pan axis), and joint-limit margin.

    `joint_window_rad` (sim radians, per arm joint) intersects the model's
    joint ranges (minus the margin) when given.
    """

    clearance_m: float = 0.025
    radial_min_m: float = 0.12
    radial_max_m: float = 0.32
    joint_limit_margin_rad: float = 0.15
    max_attempts: int = 10_000
    joint_window_rad: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class RewardConfig:
    """Weights of the reach reward.

    Distance is stored in meters and scaled by `distance_scale` (cm by default)
    so approaching the target has a usable gradient. The 5 mm bonus still only
    pays once sag is being corrected. `smoothness_penalty` damps action chatter.
    `precision_weight * ln(1 + d / precision_eps_m)` is steep at millimeter
    range, and `velocity_penalty * ||q_dot||^2` (faded out beyond about
    `velocity_radius_m`) rewards holding still at the target. Both default off.
    """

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
class DynamicsRandomizationConfig:
    """Per-episode actuator gain, damping, and payload randomization ranges."""

    enabled: bool = False
    kp_scale_range: tuple[float, float] = (0.7, 1.3)
    damping_scale_range: tuple[float, float] = (0.7, 1.3)
    payload_mass_range_kg: tuple[float, float] = (0.0, 0.05)


@dataclass(frozen=True)
class IKConfig:
    """Damped least-squares position IK solver settings.

    `seed_postures_deg` are (shoulder_lift, elbow_flex, wrist_flex) restart
    postures; each is combined with pan angles that face the target directly
    or from behind, so folded and over-the-top configurations are found.
    """

    tolerance_m: float = 0.001
    max_iterations: int = 500
    damping: float = 0.05
    step_gain: float = 0.5
    max_step_rad: float = radians(5.0)
    seed_postures_deg: tuple[tuple[float, float, float], ...] = (
        (-20.0, 40.0, 15.0),
        (-75.0, -75.0, -75.0),
        (80.0, 80.0, 30.0),
    )


@dataclass(frozen=True)
class BenchmarkConfig:
    """Headless throughput benchmark and viewer smoke-test settings."""

    throughput_steps: int = 10_000
    throughput_target_steps_per_s: float = 1_500.0
    smoke_episodes: int = 3
    seed: int = 0


@dataclass(frozen=True)
class TrainConfig:
    """RL training hyperparameters, evaluation protocol, and success thresholds."""

    algo: Literal["sac", "ppo"] = "sac"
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
    """Vectorization and SAC settings that vary between experiment presets.

    `gradient_steps` updates run after every vectorized step of `n_envs`
    transitions. `target_entropy` is SAC's entropy target (`"auto"` = -action
    dim); a lower value means less exploration noise once training settles.
    `norm_reward` rescales rewards with running return statistics.
    """

    n_envs: int = 1
    gradient_steps: int = 1
    buffer_size: int = 300_000
    target_entropy: float | Literal["auto"] = "auto"
    use_sde: bool = False
    norm_reward: bool = False


@dataclass(frozen=True)
class PerturbationConfig:
    """Sensing and timing effects applied around a simulated backend.

    With `randomize_delay`, each episode draws its delay uniformly from
    `0..delay_steps` instead of using `delay_steps` exactly.
    """

    delay_steps: int = 0
    quantization_rad: float = 0.0
    randomize_delay: bool = False

    @property
    def active(self) -> bool:
        """True if any perturbation would change what the policy sees."""
        return self.delay_steps > 0 or self.quantization_rad > 0.0


ENCODER_QUANTIZATION_RAD = 2 * pi / ENCODER_COUNTS_PER_REV


@dataclass(frozen=True)
class ServoEffectsConfig:
    """Real-servo effects between the controller's command and the MuJoCo actuator.

    `stiction` applies the calibration's friction band as play on the servo
    goal: the goal only moves once the command pulls it further than the band,
    which reproduces the real arm's direction-dependent stop (D-03). Each
    episode scales the band by a draw from `stiction_scale_range`.
    `stiction_transition_ratio` rounds the corner of the play (0 = sharp play,
    1 = Dahl): after a reversal the goal starts slipping before the command has
    crossed the whole band. 1.5 fits the 3° and 8° sag checks and the pose
    check together (calibrated-sim gate, 2026-10-31).
    `relative_clip_rad` mimics LeRobot's `max_relative_target`: the goal
    reaching the servo stays within it of the measured position (None = off).
    """

    stiction: bool = False
    stiction_scale_range: tuple[float, float] = (1.0, 1.0)
    stiction_transition_ratio: float = 1.5
    relative_clip_rad: float | None = None

    @property
    def active(self) -> bool:
        """True if any effect changes what reaches the actuator."""
        return self.stiction or self.relative_clip_rad is not None


@dataclass(frozen=True)
class EnvOptions:
    """Simulator options a preset (or an evaluation) builds the reach env with.

    `calibration_path` is stored as a string so presets stay JSON-serializable.
    `randomization.enabled` forces randomization on even without the CLI flag.
    `target_joint_window_rad` (sim radians, per arm joint) further restricts the
    joint ranges reach targets are sampled from, e.g. to the real arm's range.
    """

    calibration_path: str | None = None
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    randomization: DynamicsRandomizationConfig = field(default_factory=DynamicsRandomizationConfig)
    servo: ServoEffectsConfig = field(default_factory=ServoEffectsConfig)
    target_joint_window_rad: tuple[tuple[float, float], ...] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Inverse of `asdict`, restoring tuples that JSON turned into lists (newer fields default)."""
        window = data.get("target_joint_window_rad")
        return cls(
            calibration_path=data["calibration_path"],
            perturbation=PerturbationConfig(**data["perturbation"]),
            randomization=DynamicsRandomizationConfig(**_tuples(data["randomization"])),
            servo=ServoEffectsConfig(**_tuples(data.get("servo", {}))),
            target_joint_window_rad=None if window is None else tuple(tuple(w) for w in window),
        )


def _tuples(data: dict[str, Any]) -> dict[str, Any]:
    """Lists (from JSON) back to tuples."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}


@dataclass(frozen=True)
class ExperimentPreset:
    """Everything that defines a training variant; saved next to each checkpoint."""

    task: ReachTaskConfig = field(default_factory=ReachTaskConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    sac: SacTuning = field(default_factory=SacTuning)
    env: EnvOptions = field(default_factory=EnvOptions)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable nested dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Inverse of `to_dict`; run configs saved before `env` existed get the defaults."""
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

CALIBRATION_DIR = DATA_DIR / "calibration"
DEFAULT_CALIBRATION_FILE = "data/calibration/actuator_calibration.json"
DEFAULT_GRIPPER_CALIBRATION_FILE = "data/calibration/gripper_calibration.json"
CALIBRATED_RANDOMIZATION = DynamicsRandomizationConfig(enabled=True)
CALIBRATED_PERTURBATION = PerturbationConfig(
    delay_steps=1, quantization_rad=ENCODER_QUANTIZATION_RAD, randomize_delay=True
)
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


def resolve_project_path(path: str | Path) -> Path:
    """Absolute path; relative paths are taken from the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class ProvenanceConfig:
    """Run-manifest file names and the packages whose versions are recorded."""

    manifest_filename: str = "manifest.json"
    patch_filename: str = "uncommitted.patch"
    packages: tuple[str, ...] = ("rbe_501_so101", "mujoco", "lerobot", "torch")


@dataclass(frozen=True)
class JointMappingEntry:
    """How one LeRobot joint reading maps onto the matching sim joint."""

    sign: float = 1.0
    offset_rad: float = 0.0


@dataclass(frozen=True)
class HardwareConfig:
    """Physical SO-101 connection, unit mapping, and motion limits.

    `position_p_gain` is the STS3215 `P_Coefficient` LeRobot writes on connect
    (LeRobot default 16, Feetech factory default 32). 24 was chosen from the
    2026-10-31 gain sweep: steady-state error scales as 1/P, and 32 was jerky
    in motion. Every actuator calibration is specific to the gain it was
    measured at.

    `real_half_range_deg` is each arm joint's calibrated half range in LeRobot
    degrees, from LeRobot's `rbe501_follower` calibration file (2026-10-31); the
    live value comes from the bus, this copy lets training use the window offline.

    `rest_deg` is in sim degrees (arm joints, then gripper): the pose ramped to
    before torque is cut. It is the folded, supported pose read from the arm
    on 2026-10-31 (LeRobot -2.42, -73.19, 96.57, 3.25, 2.24, gripper 0.27).
    """

    port: str = "/dev/so101_follower"
    robot_id: str = "rbe501_follower"
    max_relative_target_deg: float = 10.0
    position_p_gain: int = 24
    position_p_gain_range: tuple[int, int] = (1, 254)
    speed_scale: float = 0.5
    home_ramp_s: float = 3.0
    settle_s: float = 1.0
    limit_margin_rad: float = 0.15
    joint_map: tuple[JointMappingEntry, ...] = (
        JointMappingEntry(1.0, radians(1.5)),
        JointMappingEntry(1.0, radians(-26.8)),
        JointMappingEntry(1.0, radians(-6.7)),
        JointMappingEntry(1.0, radians(-0.5)),
        JointMappingEntry(1.0, 0.0),
    )
    gripper_percent_range: tuple[float, float] = (0.0, 100.0)
    mapping_tolerance_deg: float = 0.5
    rest_deg: tuple[float, ...] = (-0.92, -99.99, 89.87, 2.75, 2.24, -9.7)
    rest_ramp_s: float = 3.0
    abort_retreat_z_m: float = 0.050
    abort_low_clearance_margin_m: float = 0.060
    abort_retreat_ramp_s: float = 1.0
    abort_retreat_shoulder_deg: float = -25.0
    max_gripper_step_rad: float = 0.028
    lerobot_degrees_per_count: float = 360.0 / 4095
    real_half_range_deg: tuple[float, ...] = (118.7, 87.8, 97.0, 104.9, 180.0)

    @classmethod
    def for_manipulation(cls, limit_margin_rad: float = radians(2.0)) -> Self:
        """Hardware config with tighter joint-limit margin required for top-down wrist_flex (~93 deg)."""
        return cls(limit_margin_rad=limit_margin_rad)

    @property
    def max_command_step_rad(self) -> float:
        """Largest per-step command change deployed on the arm: the default sim rate times `speed_scale`."""
        return self.speed_scale * ReachTaskConfig().delta_q_max_rad

    def sim_joint_window_rad(self) -> tuple[tuple[float, float], ...]:
        """Real calibrated arm range in sim radians, shrunk by `limit_margin_rad` (what the real backend allows)."""
        window = []
        for half, entry in zip(self.real_half_range_deg, self.joint_map, strict=True):
            ends = sorted(entry.sign * radians(s * half) + entry.offset_rad for s in (-1.0, 1.0))
            window.append((ends[0] + self.limit_margin_rad, ends[1] - self.limit_margin_rad))
        return tuple(window)


# Plan steps 8-12: train on the arm as measured on 2026-10-31. Stiffness from the
# 8° sag check, randomized 0.7-1.4x around it (pan and roll kp are assumed);
# stiction randomized 0.5-1.5x around the fitted band; LeRobot's 10° relative
# clip; reach targets inside the real joint range; the real arm's command rate,
# so deployment needs no slowdown; a 0.2 rad residual, enough for sag plus a
# friction band at the soft end of the stiffness range.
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


# The first retrain dithered (2026-11-01). A 200k-step sweep of the smoothness
# weight: up to 1.0 the command still reversed by ~1-2° every holding step; 3
# stopped it (0.03°/step) at the best error (3.5 mm); 10 and above pinned the
# elbow at the residual cap and lost accuracy.
SIM2REAL_SMOOTHNESS_PENALTY = 3.0
PRESETS["residual_ik_sim2real_smooth"] = replace(
    PRESETS["residual_ik_sim2real"],
    reward=replace(PRESETS["residual_ik_sim2real"].reward, smoothness_penalty=SIM2REAL_SMOOTHNESS_PENALTY),
)


@dataclass(frozen=True)
class SafetyConfig:
    """Abort thresholds checked on every hardware control step."""

    max_temperature_c: float = 55.0
    max_load_fraction: float = 0.8
    max_consecutive_overruns: int = 3
    table_clearance_m: float = 0.02
    status_check_every_steps: int = 10
    clearance_root_body: str = "upper_arm_link"
    use_geom_clearance: bool = False
    distance_search_m: float = 0.05

    @classmethod
    def for_manipulation(cls, table_clearance_m: float = 0.004) -> Self:
        """Safety thresholds for close-to-table grasping using collision-geom clearance."""
        return cls(table_clearance_m=table_clearance_m, use_geom_clearance=True)


@dataclass(frozen=True)
class GripperCalibrationConfig:
    """Parameters for Stage 1 (passive) and Stage 2 (powered) physical gripper calibration."""

    schema_version: int = 1
    passive_samples: int = 10
    passive_read_interval_s: float = 0.02
    powered_settle_s: float = 0.5
    ramp_step_pct: float = 2.0
    ramp_dt_s: float = 0.06
    ramp_max_extra_steps: int = 20
    hold_duration_s: float = 3.0
    hold_poll_s: float = 0.1
    step_pct: float = 2.0
    max_safe_load_fraction: float = 0.60
    min_detection_separation_pct: float = 2.0
    detection_margin_pct: float = 2.0
    min_squeeze_pct: float = 4.0
    open_clearance_pct: float = 15.0
    min_cmd_pct: float = 0.0
    max_cmd_pct: float = 100.0

    def __post_init__(self) -> None:
        """Validate positive step/timing settings and bounded load thresholds."""
        if self.passive_samples < 1 or self.step_pct <= 0.0:
            raise ValueError("passive_samples >= 1 and step_pct > 0 required")
        if self.ramp_step_pct <= 0.0 or self.ramp_dt_s < 0.0 or self.ramp_max_extra_steps < 0:
            raise ValueError("ramp_step_pct > 0, ramp_dt_s >= 0, and ramp_max_extra_steps >= 0 required")
        if self.hold_duration_s <= 0.0 or self.hold_poll_s <= 0.0:
            raise ValueError("hold_duration_s and hold_poll_s must be positive")
        if not 0.0 < self.max_safe_load_fraction < 1.0:
            raise ValueError("max_safe_load_fraction must be in (0, 1)")
        if self.min_detection_separation_pct <= 0.0 or self.detection_margin_pct <= 0.0 or self.min_squeeze_pct < 0.0:
            raise ValueError("detection separation and margin must be positive and min_squeeze_pct >= 0")


@dataclass(frozen=True)
class PhysicalEnvironmentConfig:
    """Single source of truth for measured physical desk, cube, clearance, and camera settings.

    Defaults match `configs/vision/physical_setup.json` (2026-11-29 passive touch-off survey).
    Load live overrides via `PhysicalEnvironmentRepository` rather than duplicating constants.
    """

    robot_mount_pos_m: tuple[float, float, float] = SIM_ROBOT_MOUNT_POS_M
    table_z_base_m: float = 0.00491
    cube_side_m: float = 0.0254
    manipulation_table_clearance_m: float = 0.004
    reach_table_clearance_m: float = 0.020
    abort_retreat_z_m: float = 0.050
    camera_device: int = 0
    camera_focus: int = 50
    camera_fourcc: str = "MJPG"
    camera_warmup_frames: int = 12
    camera_exposure: int | None = None
    setup_path: Path = field(default_factory=lambda: resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE))

    def __post_init__(self) -> None:
        """Reject non-finite geometry, non-positive cube/retreat sizes, or invalid camera warmup."""
        if len(self.robot_mount_pos_m) != 3 or not np.all(np.isfinite(self.robot_mount_pos_m)):
            raise ValueError("robot_mount_pos_m must contain three finite coordinates")
        if not np.isfinite(self.table_z_base_m):
            raise ValueError("table_z_base_m must be finite")
        if not np.isfinite(self.cube_side_m) or self.cube_side_m <= 0.0:
            raise ValueError("cube_side_m must be finite and positive")
        if not np.isfinite(self.manipulation_table_clearance_m) or self.manipulation_table_clearance_m < 0.0:
            raise ValueError("manipulation_table_clearance_m must be finite and non-negative")
        if not np.isfinite(self.reach_table_clearance_m) or self.reach_table_clearance_m < 0.0:
            raise ValueError("reach_table_clearance_m must be finite and non-negative")
        if not np.isfinite(self.abort_retreat_z_m) or self.abort_retreat_z_m <= 0.0:
            raise ValueError("abort_retreat_z_m must be finite and positive")
        if self.camera_warmup_frames < 1:
            raise ValueError("camera_warmup_frames must be at least 1")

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

    def object_config(self) -> "ObjectConfig":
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
class AnomalyThresholdsConfig:
    """Configurable hardware and control anomaly thresholds (Section 4.4 of transfer spec)."""

    encoder_jump_deg: float = 10.0
    max_cmd_step_deg: float = 8.0
    arm_tracking_error_deg: float = 8.0
    jaw_tracking_error_pct: float = 15.0
    stall_error_deg: float = 3.0
    stall_speed_rad_s: float = 0.02
    stall_duration_s: float = 0.5
    dither_step_deg: float = 0.25
    dither_window_steps: int = 8
    dither_min_sign_flips: int = 4
    empty_jaw_jam_load_fraction: float = 0.50
    warn_load_fraction: float = 0.55
    warn_temperature_c: float = 50.0
    warn_voltage_min_v: float = 4.8
    warn_voltage_drop_v: float = 0.6
    warn_loop_dt_ms: float = 40.0
    phase_timeout_warn_fraction: float = 0.80

    def __post_init__(self) -> None:
        """Reject non-positive thresholds or invalid window/fraction settings."""
        positive = (
            self.encoder_jump_deg,
            self.max_cmd_step_deg,
            self.arm_tracking_error_deg,
            self.jaw_tracking_error_pct,
            self.stall_error_deg,
            self.stall_speed_rad_s,
            self.stall_duration_s,
            self.dither_step_deg,
            self.warn_loop_dt_ms,
        )
        if any(v <= 0.0 for v in positive):
            raise ValueError("All anomaly thresholds must be positive")
        if self.dither_window_steps < 2 or self.dither_min_sign_flips < 1:
            raise ValueError("dither_window_steps >= 2 and dither_min_sign_flips >= 1 required")
        if not 0.0 < self.phase_timeout_warn_fraction <= 1.0:
            raise ValueError("phase_timeout_warn_fraction must be in (0, 1]")


class CubeDetectorMode(StrEnum):
    """Selectable cube localization strategy for stationary desk captures."""

    HYBRID = "hybrid"
    CV_ONLY = "cv_only"
    APRILTAG_ONLY = "apriltag_only"


def _validate_hsv_bounds(lower: tuple[int, int, int], upper: tuple[int, int, int]) -> None:
    """Validate OpenCV HSV thresholds (`H in [0, 179]`, `S/V in [0, 255]`, `lower <= upper`)."""
    maxima = (179, 255, 255)
    if len(lower) != 3 or len(upper) != 3:
        raise ValueError("HSV bounds must be 3-tuples (H, S, V)")
    for lo, hi, cap in zip(lower, upper, maxima, strict=True):
        if lo < 0 or hi > cap or lo > hi:
            raise ValueError(f"Invalid HSV range ({lo}, {hi}) for max {cap}")


def _validate_positive_floats(values: tuple[float, ...], label: str) -> None:
    """Ensure every value in `values` is finite and strictly positive."""
    if any(not np.isfinite(v) or v <= 0.0 for v in values):
        raise ValueError(f"{label} must be finite and strictly positive")


@dataclass(frozen=True)
class CubeCvConfig:
    """Tunable thresholds and 3-stage search grid for 3D visible-face blue-cube localization."""

    hsv_lower: tuple[int, int, int] = (90, 55, 45)
    hsv_upper: tuple[int, int, int] = (135, 255, 255)
    white_balance_ref_lab_b: float | None = 138.0
    white_balance_max_shift: float = 40.0
    workspace_r_min_m: float = 0.10
    workspace_r_max_m: float = 0.32
    workspace_az_limit_deg: float = 65.0
    workspace_margin_m: float = 0.02
    workspace_arc_samples: int = 32
    min_blob_area_px: int = 800
    max_blob_area_px: int = 25000
    morph_open_px: int = 3
    morph_close_px: int = 7
    include_top_face: bool = False
    min_iou: float = 0.70
    roi_pad_px: int = 80
    initial_ray_height_fraction: float = 0.45
    initial_ray_offset_fraction: float = 0.35
    coarse_xy_radius_m: float = 0.016
    coarse_xy_step_m: float = 0.004
    coarse_yaw_step_deg: float = 5.0
    fine_xy_radius_m: float = 0.004
    fine_xy_step_m: float = 0.001
    fine_yaw_radius_deg: float = 8.0
    fine_yaw_step_deg: float = 1.0
    polish_xy_radius_m: float = 0.001
    polish_xy_step_m: float = 0.0005
    polish_yaw_radius_deg: float = 4.0
    polish_yaw_step_deg: float = 0.5
    polish_blur_ksize: int = 5
    polish_blur_sigma: float = 1.0
    polish_soft_band: float = 0.003
    polish_soft_temp: float = 0.001

    def __post_init__(self) -> None:
        """Reject invalid HSV bounds, white-balance, workspace geometry, morphology, IoU, or search steps."""
        _validate_hsv_bounds(self.hsv_lower, self.hsv_upper)
        self._validate_white_balance()
        self._validate_workspace()
        self._validate_blob_and_fit()

    def _validate_white_balance(self) -> None:
        """Validate workspace CIE Lab `b*` chromaticity normalization settings."""
        if self.white_balance_max_shift < 0.0 or not np.isfinite(self.white_balance_max_shift):
            raise ValueError("white_balance_max_shift must be finite and >= 0")
        if self.white_balance_ref_lab_b is not None and not 0.0 <= self.white_balance_ref_lab_b <= 255.0:
            raise ValueError("white_balance_ref_lab_b must be in [0, 255]")

    def _validate_workspace(self) -> None:
        """Validate polar workspace bounds around `shoulder_pan`."""
        if not 0.0 < self.workspace_r_min_m < self.workspace_r_max_m:
            raise ValueError("Require 0 < workspace_r_min_m < workspace_r_max_m")
        if not 0.0 < self.workspace_az_limit_deg <= 180.0:
            raise ValueError("workspace_az_limit_deg must be in (0, 180]")
        if self.workspace_margin_m < 0.0 or self.workspace_r_min_m - self.workspace_margin_m < 0.0:
            raise ValueError("workspace_margin_m must be >= 0 and <= workspace_r_min_m")
        if self.workspace_arc_samples < 4:
            raise ValueError("workspace_arc_samples must be >= 4")

    def _validate_blob_and_fit(self) -> None:
        """Validate segmentation area/kernel bounds, IoU threshold, and 3-stage search grids."""
        if self.min_blob_area_px < 1 or self.min_blob_area_px > self.max_blob_area_px:
            raise ValueError("Require 1 <= min_blob_area_px <= max_blob_area_px")
        if self.morph_open_px < 1 or self.morph_close_px < 1 or self.roi_pad_px < 0:
            raise ValueError("morph kernels must be >= 1 and roi_pad_px >= 0")
        if self.polish_blur_ksize < 1 or self.polish_blur_ksize % 2 == 0:
            raise ValueError("polish_blur_ksize must be a positive odd integer")
        if not 0.0 < self.min_iou <= 1.0:
            raise ValueError("min_iou must be in (0, 1]")
        if not 0.0 <= self.initial_ray_height_fraction <= 1.0 or self.initial_ray_offset_fraction < 0.0:
            raise ValueError("initial_ray_height_fraction in [0, 1] and initial_ray_offset_fraction >= 0 required")
        _validate_positive_floats(
            (
                self.coarse_xy_radius_m,
                self.coarse_xy_step_m,
                self.coarse_yaw_step_deg,
                self.fine_xy_radius_m,
                self.fine_xy_step_m,
                self.fine_yaw_radius_deg,
                self.fine_yaw_step_deg,
                self.polish_xy_radius_m,
                self.polish_xy_step_m,
                self.polish_yaw_radius_deg,
                self.polish_yaw_step_deg,
                self.polish_blur_sigma,
                self.polish_soft_band,
                self.polish_soft_temp,
            ),
            "Search radii, steps, and soft-polish parameters",
        )


@dataclass(frozen=True)
class PhysicalPickPlaceConfig:
    """Centralized settings for Step 4/5 physical vision-guided pick-and-place execution."""

    radial_min_m: float = 0.120
    radial_max_m: float = 0.300
    azimuth_max_deg: float = 60.0
    hover_height_m: float = 0.040
    lift_height_m: float = 0.040
    retreat_height_m: float = 0.040
    grasp_z_offset_m: float = 0.0
    cartesian_step_m: float = 0.004
    carry_arc_step_m: float = 0.005
    time_scaling: Literal["minimum_jerk", "trapezoidal", "linear"] = "minimum_jerk"
    arm_rate_rad: float = 0.020
    gripper_rate_rad: float = 0.030
    lag_gate_rad: float = radians(9.0)
    gravity_correction_limit_rad: float = radians(12.0)
    hold_duration_s: float = 2.0
    ramp_duration_s: float = 2.5
    grasp_settle_steps: int = 12
    grasp_confirm_steps: int = 4
    slip_confirm_steps: int = 3
    guard_window_m: float = 0.008
    lower_step_m: float = 0.0015
    lower_floor_margin_m: float = 0.002
    touchdown_stall_z_m: float = 0.0025
    touchdown_stall_steps: int = 4
    touchdown_speed_rad_s: float = 0.03
    relax_steps: int = 3
    lower_max_steps: int = 150
    release_settle_steps: int = 10
    stationary_frames: int = 5
    stationary_max_xy_spread_m: float = 0.0015
    stationary_max_yaw_spread_rad: float = radians(2.0)
    stationary_max_cv_yaw_spread_rad: float = radians(5.0)
    final_xy_tolerance_m: float = 0.010
    observation_deg: tuple[float, ...] = (-60.0, -45.0, 60.0, 20.0, 0.0, 45.0)
    trials_dir: Path = field(default_factory=lambda: DATA_DIR / "pick_place_trials")
    debug_capture_filename: str = "latest_park_photo.jpg"
    cube_detector_mode: CubeDetectorMode = CubeDetectorMode.HYBRID
    cube_cv: CubeCvConfig = field(default_factory=CubeCvConfig)
    anomalies: AnomalyThresholdsConfig = field(default_factory=AnomalyThresholdsConfig)

    def __post_init__(self) -> None:
        """Validate workspace bounds, positive heights/rates, and non-empty phase counts."""
        if not 0.0 < self.radial_min_m < self.radial_max_m:
            raise ValueError("Require 0 < radial_min_m < radial_max_m")
        if self.azimuth_max_deg <= 0.0 or self.azimuth_max_deg > 180.0:
            raise ValueError("azimuth_max_deg must be in (0, 180]")
        positives = (
            self.hover_height_m,
            self.lift_height_m,
            self.retreat_height_m,
            self.cartesian_step_m,
            self.carry_arc_step_m,
            self.arm_rate_rad,
            self.gripper_rate_rad,
            self.guard_window_m,
            self.lower_step_m,
            self.touchdown_stall_z_m,
            self.final_xy_tolerance_m,
        )
        if any(v <= 0.0 for v in positives):
            raise ValueError("All heights, step sizes, rates, and tolerances must be positive")
        if self.relax_steps < 1 or self.stationary_frames < 1 or self.grasp_confirm_steps < 1:
            raise ValueError("relax_steps, stationary_frames, and grasp_confirm_steps must be >= 1")


@dataclass(frozen=True)
class RealPickPlaceDynamicsConfig:
    """Hardware-identified dynamics and domain randomization for `SO101PickPlaceReal-v0`.

    Nominal defaults (`kp_scale=1.15`, `stiction_scale=1.15`, `delay=2`) were fit by replaying
    all 10 Phase 1 physical Rung C trials (`0.474 deg` RMSE vs. `1.85 deg` vanilla MuJoCo).
    """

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
        _validate_range("kp_scale_range", self.kp_scale_range, min_val=1e-3)
        _validate_range("stiction_scale_range", self.stiction_scale_range, min_val=0.0)
        _validate_range("cube_mass_range_kg", self.cube_mass_range_kg, min_val=1e-4)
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


def _validate_range(name: str, bounds: tuple[float, float], *, min_val: float) -> None:
    """Ensure a 2-tuple randomization range satisfies `min_val <= low <= high`."""
    low, high = bounds
    if low < min_val or low > high:
        raise ValueError(f"{name} must satisfy {min_val} <= low <= high, got {bounds}")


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
        _validate_range("pickup_radial_range_m", self.pickup_radial_range_m, min_val=0.05)
        _validate_range("dest_radial_range_m", self.dest_radial_range_m, min_val=0.05)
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
        if self.max_mean_xy_error_mm <= 0.0 or self.max_mean_action_delta_deg <= 0.0 or self.max_descend_z_err_mm <= 0.0:
            raise ValueError("Acceptance tolerances must be strictly positive")


@dataclass(frozen=True)
class PathCheckConfig:
    """Pre-flight table check of a joint-space path before torque is enabled.

    Points are checked every `step_deg`, both as commanded and with
    `sag_allowance_deg` added (positive sim lift/elbow/wrist move the arm down).
    """

    step_deg: float = 1.0
    sag_allowance_deg: tuple[float, ...] = (0.0, 6.0, 6.0, 6.0, 0.0)


@dataclass(frozen=True)
class SagCheckConfig:
    """Phase 0: how each recorded pose is approached and sampled.

    Ramps move every joint at most `ramp_speed_deg_s`, sending a goal every
    `ramp_period_s`. "From above" approaches each loaded joint from the side
    gravity pulls away from (lifting the links past it); joints holding less
    than `gravity_torque_floor_nm` use the positive LeRobot side. Every pose is
    entered from `waypoint_sim_deg` (sim degrees, arm joints), and the whole
    path is checked against the table before torque is enabled.
    `approach_offset_range_deg` bounds a command-line override of the offset
    (larger offsets sweep the whole friction band but move closer to limits).
    """

    poses_path: Path = DATA_DIR / "sag_check" / "poses" / "poses.json"
    sessions_dir: Path = DATA_DIR / "sag_check"
    session_filename: str = "session.json"
    approach_offset_deg: float = 3.0
    approach_offset_range_deg: tuple[float, float] = (0.5, 15.0)
    gravity_torque_floor_nm: float = 0.01
    waypoint_sim_deg: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    path_check: PathCheckConfig = PathCheckConfig()
    settle_s: float = 2.0
    n_reads: int = 20
    read_interval_s: float = 0.02
    ramp_speed_deg_s: float = 30.0
    ramp_period_s: float = 1.0 / 30.0
    clamp_tolerance_deg: float = 1e-6
    final_goal_timeout_s: float = 3.0


@dataclass(frozen=True)
class SagFitConfig:
    """Stiffness fit: confidence level and when a joint counts as identifiable.

    A joint is not identifiable when its gravity torque spans less than
    `min_torque_span_nm` across the poses.

    Stiction (the friction band) is only fitted from sessions whose approach
    offsets are all at least `min_friction_approach_deg`: smaller approaches
    land inside the band and under-measure it (3° gave a third of the 8°
    band on 2026-10-31). The band's load slope is fitted only when the
    joint's gravity torque spans `min_slope_torque_span_nm`; otherwise the
    band is the mean. With `assume_unidentified_kp`, joints without gravity
    load (pan, wrist roll) get the mean fitted stiffness, flagged as assumed:
    every arm joint is the same servo at the same gain.
    """

    confidence: float = 0.95
    min_torque_span_nm: float = 0.05
    min_samples: int = 3
    early_warning_fraction: float = 0.5
    min_hysteresis_deg: float = 360.0 / ENCODER_COUNTS_PER_REV
    min_friction_approach_deg: float = 6.0
    min_slope_torque_span_nm: float = 0.2
    assume_unidentified_kp: bool = True
    experiment_suffix: str = "sag_analysis"


@dataclass(frozen=True)
class CheckPose:
    """A pose in sim degrees (arm joints) and what the operator measures on the physical arm.

    At sim zero the upper-arm mesh is vertical and the forearm and gripper are
    level, so angles in `check` are measured on the links themselves.
    """

    name: str
    sim_deg: tuple[float, ...]
    check: str


DEFAULT_CHECK_POSES: tuple[CheckPose, ...] = (
    CheckPose("L_pose", (0.0, 0.0, 0.0, 0.0, 0.0), "upper arm vertical (90°), forearm level (0°), gripper level (0°)"),
    CheckPose("forearm_up_30", (0.0, 0.0, -30.0, 0.0, 0.0), "upper arm vertical, forearm and gripper 30° above level"),
    CheckPose("lean_forward_30", (0.0, 30.0, -30.0, 0.0, 0.0), "upper arm 30° forward of vertical, forearm and gripper level"),
    CheckPose("wrist_down_45", (0.0, 0.0, 0.0, 45.0, 0.0), "upper arm vertical, forearm level, gripper 45° below level"),
    CheckPose("pan_45", (45.0, 0.0, 0.0, 0.0, 0.0), "L pose with the base turned 45° from straight ahead"),
)


@dataclass(frozen=True)
class PoseCheckConfig:
    """Pose check: command known sim poses on the real arm and compare with level measurements.

    Before torque is enabled the whole path (start, every pose, back to start)
    is checked against the table (`path_check`) before torque is enabled.
    """

    poses: tuple[CheckPose, ...] = DEFAULT_CHECK_POSES
    results_dir: Path = DATA_DIR / "pose_check"
    results_filename: str = "results.json"
    ramp_speed_deg_s: float = 15.0
    ramp_period_s: float = 1.0 / 30.0
    settle_s: float = 2.0
    n_reads: int = 20
    read_interval_s: float = 0.02
    clamp_tolerance_deg: float = 1e-6
    final_goal_timeout_s: float = 3.0
    path_check: PathCheckConfig = PathCheckConfig()


@dataclass(frozen=True)
class CalibratedSimGateConfig:
    """Plan step 10: the calibrated sim must reproduce the real measurements before training.

    For every joint and arrival direction, the mean absolute difference
    between real and replayed error must stay within `tolerance_deg` (about
    2 mm at the gripper for the shoulder at reach distance).
    """

    tolerance_deg: float = 1.0
    experiment_suffix: str = "calibrated_sim_gate"


@dataclass(frozen=True)
class MirrorConfig:
    """Phase 1 mirror tool loop rate and where reference readings are saved."""

    loop_hz: float = 30.0
    references_dir: Path = DATA_DIR / "joint_mapping"
    references_filename: str = "references.json"


@dataclass(frozen=True)
class IntegralControlConfig:
    """Model-free baseline: fraction of the remaining joint error added to the command each step.

    Integration starts once the command is within `reached_tol_rad` of the IK pose.
    """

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
    """Plan step 15: what a retrained policy must do in the calibrated sim before it goes on the arm.

    Judged in the deployment condition (every random draw at the measured arm,
    the longest training delay, encoder rounding) and in stress conditions at
    the edges of the training randomization (each kp extreme, the largest
    stiction band). The policy must hold within `deployment_max_mean_mm`, beat
    IK hold by more than its seed spread, saturate on less than
    `max_saturation_fraction` of holding steps, stay within
    `worst_case_max_mean_mm` under stress, and be no worse than integral
    control (plus `integral_margin_mm`) in any condition. Settling time and the
    two-sided approach test are left to the hardware repeatability runs.

    `max_command_step_deg` (added 2026-11-01, before the second retrain) bounds
    the mean command change per holding step in the deployment condition. The
    first retrain dithered every command by the full 2° per step to break
    static friction: that wears the servos and relies on fast-reversal servo
    behaviour the gate never validated. 0.25° is about three encoder counts.
    """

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


MassMode = Literal["fixed", "random"]


@dataclass(frozen=True)
class ObjectConfig:
    """Cube geometry for the pick-and-lift task."""

    body: str = "cube"
    geom: str = "cube_geom"
    side_m: float = 0.025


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
class GripperConfig:
    """Finger contact geometry and gripper angles."""

    fixed_jaw_mesh: str = "wrist_roll_follower_so101_v1"
    moving_jaw_mesh: str = "moving_jaw_so101_v1"
    fixed_pad_cutoff_m: float = -0.058
    moving_pad_cutoff_m: float = -0.048
    pad_friction: tuple[float, float, float] = (1.5, 0.01, 0.001)
    pad_solref: tuple[float, float] = (0.005, 1.0)
    pad_solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    pinch_clearance_m: float = 0.004
    open_deg: float = 45.0
    close_deg: float = -10.0

    def pinch_point_b(self, side_m: float) -> tuple[float, float, float]:
        """Cube center offset in gripper coordinates."""
        return (-(side_m / 2 + self.pinch_clearance_m), 0.0, 0.0)


@dataclass(frozen=True)
class ContactSolverConfig:
    """Contact solver settings for the grasp model."""

    elliptic_cone: bool = True
    impratio: float = 10.0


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
class PinchIKConfig:
    """Pinch-point IK tolerances, step size, and restart posture."""

    tolerance_m: float = 0.001
    tilt_tolerance_rad: float = radians(3.0)
    max_iterations: int = 600
    damping: float = 0.03
    step_gain: float = 0.5
    max_step_rad: float = 0.08
    seed_posture_deg: tuple[float, float, float] = (0.0, 0.0, 90.0)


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
