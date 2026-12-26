"""Layer 0 shared paths, physical constants, and cross-domain pure-data configs (Python + NumPy only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import ceil, pi
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"
CALIBRATION_DIR = DATA_DIR / "calibration"

ENCODER_COUNTS_PER_REV = 4096
ENCODER_QUANTIZATION_RAD = 2.0 * pi / ENCODER_COUNTS_PER_REV
DEFAULT_DELTA_Q_MAX_RAD = 0.07
ARM_DOF: int = 5
TOTAL_DOF: int = 6

PICK_LIFT_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "pick-lift checkpoint"
DEFAULT_PHYSICAL_SETUP_FILE = "configs/vision/physical_setup.json"
DEFAULT_CALIBRATION_FILE = "data/calibration/actuator_calibration.json"
DEFAULT_JOINT_MAPPING_FILE = "data/calibration/joint_mapping.json"
DEFAULT_GRIPPER_CALIBRATION_FILE = "data/calibration/gripper_calibration.json"
DEFAULT_CAMERA_CALIBRATION_FILE = "data/calibration/camera_calibration.json"
MEASURED_SETUP_STATUS = "MEASURED_FOR_LOCALIZATION_VALIDATION"

# Nominal MuJoCo model geometry (models/so101/so101.xml) shared across sim configs.
SIM_ROBOT_MOUNT_POS_M: tuple[float, float, float] = (-0.20, 0.0, 0.4775)
SIM_TABLE_Z_WORLD_M: float = 0.475
SIM_TABLE_Z_BASE_M: float = SIM_TABLE_Z_WORLD_M - SIM_ROBOT_MOUNT_POS_M[2]
SIM_NOMINAL_CUBE_SIDE_M: float = 0.025
SIM_CUBE_SIDE_M: float = SIM_NOMINAL_CUBE_SIDE_M
PHYSICAL_CUBE_SIDE_M: float = 0.0254
NOMINAL_CUBE_MASS_KG: float = 0.015
DEFAULT_CAMERA_WARMUP_FRAMES: int = 15
SIM_PAN_AXIS_XY: tuple[float, float] = (-0.1611647, 0.0)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve `path` relative to `PROJECT_ROOT` unless it is already absolute."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def validate_range(name: str, bounds: tuple[float, float], *, min_val: float) -> None:
    """Ensure a 2-tuple range satisfies `min_val <= low <= high`."""
    low, high = bounds
    if low < min_val or low > high:
        raise ValueError(f"{name} must satisfy {min_val} <= low <= high, got {bounds}")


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


@dataclass(frozen=True)
class DynamicsRandomizationConfig:
    """Per-episode actuator gain, damping, and payload randomization ranges."""

    enabled: bool = False
    kp_scale_range: tuple[float, float] = (0.7, 1.3)
    damping_scale_range: tuple[float, float] = (0.7, 1.3)
    payload_mass_range_kg: tuple[float, float] = (0.0, 0.05)


@dataclass(frozen=True)
class PerturbationConfig:
    """Whole-step command delay and encoder quantization."""

    delay_steps: int = 0
    quantization_rad: float = 0.0
    randomize_delay: bool = False

    @property
    def active(self) -> bool:
        """True if any sensing or latency perturbation is enabled."""
        return self.delay_steps > 0 or self.quantization_rad > 0.0


@dataclass(frozen=True)
class ServoEffectsConfig:
    """Real-servo effects applied inside the simulation backend wrapper."""

    stiction: bool = False
    stiction_scale_range: tuple[float, float] = (1.0, 1.0)
    stiction_transition_ratio: float = 1.5
    relative_clip_rad: float | None = None

    @property
    def active(self) -> bool:
        """True if stiction or relative goal clipping is active."""
        return self.stiction or self.relative_clip_rad is not None


@dataclass(frozen=True)
class ObjectConfig:
    """Cube geometry for manipulation tasks."""

    body: str = "cube"
    geom: str = "cube_geom"
    side_m: float = 0.025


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
        return (-(side_m / 2.0 + self.pinch_clearance_m), 0.0, 0.0)


@dataclass(frozen=True)
class ContactSolverConfig:
    """Contact solver settings for the MuJoCo grasp model."""

    elliptic_cone: bool = True
    impratio: float = 10.0


@dataclass(frozen=True)
class PathCheckConfig:
    """Pre-flight table check of a joint-space path before torque is enabled."""

    step_deg: float = 1.0
    sag_allowance_deg: tuple[float, ...] = (0.0, 6.0, 6.0, 6.0, 0.0)


@dataclass(frozen=True)
class AnomalyThresholdsConfig:
    """Configurable hardware and control anomaly thresholds."""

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
class StationaryCaptureConfig:
    """Aggregation count and consistency thresholds for Photo 1 / Photo 2 captures."""

    num_frames: int = 5
    max_xy_spread_m: float = 0.0015
    max_yaw_spread_rad: float = pi * 2.0 / 180.0
    max_cv_yaw_spread_rad: float = pi * 5.0 / 180.0
    required_anchors: tuple[int, ...] = (0, 6)
    min_frame_quorum: int | None = None
    burst_match_max_dist_m: float = 0.020

    def __post_init__(self) -> None:
        """Reject non-positive frame counts, invalid quorum, or spread limits."""
        if self.num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        if self.max_xy_spread_m <= 0.0 or self.max_yaw_spread_rad <= 0.0 or self.max_cv_yaw_spread_rad <= 0.0:
            raise ValueError("spread thresholds must be positive")
        if self.burst_match_max_dist_m <= 0.0:
            raise ValueError("burst_match_max_dist_m must be positive")
        if self.min_frame_quorum is not None and not (1 <= self.min_frame_quorum <= self.num_frames):
            raise ValueError(f"min_frame_quorum must be in [1, {self.num_frames}], got {self.min_frame_quorum}")

    @property
    def resolved_quorum(self) -> int:
        """Minimum agreeing frames required inside one stationary burst."""
        return ceil(self.num_frames / 2) if self.min_frame_quorum is None else self.min_frame_quorum

    @classmethod
    def from_pick_place(cls, cfg: Any) -> StationaryCaptureConfig:
        """Build stationary capture thresholds from `PhysicalPickPlaceConfig`."""
        return cls(
            num_frames=cfg.stationary_frames,
            max_xy_spread_m=cfg.stationary_max_xy_spread_m,
            max_yaw_spread_rad=cfg.stationary_max_yaw_spread_rad,
            max_cv_yaw_spread_rad=cfg.stationary_max_cv_yaw_spread_rad,
        )


@dataclass(frozen=True)
class StackStabilityTolerances:
    """Shared tower stability tolerances across sim backends, stacking task, and RL env."""

    xy_tol_m: float = 0.006
    z_tol_m: float = 0.003
    speed_tol_m_s: float = 0.02
    tilt_tol_rad: float = 0.15
    angular_speed_multiplier: float = 10.0

    def __post_init__(self) -> None:
        """Require positive stability tolerances."""
        _validate_positive_floats(
            (self.xy_tol_m, self.z_tol_m, self.speed_tol_m_s, self.tilt_tol_rad, self.angular_speed_multiplier),
            "StackStabilityTolerances",
        )


@dataclass(frozen=True)
class FeedforwardAndGraspConfig:
    """Shared downward gravity-FF, held-jaw `X_site` offset, and safe-release tolerances."""

    downward_gravity_ff_scale: float = 1.0
    ff_blend_steps: int = 3
    held_jaw_offset_m: float = 0.0
    release_timeout_max_z_err_m: float = 0.006
    jaw_open_verify_tol_rad: float = 0.08

    def __post_init__(self) -> None:
        """Validate downward-FF scale, ramp length, jaw offset range, and release thresholds."""
        if not np.isfinite(self.downward_gravity_ff_scale) or not (0.0 <= self.downward_gravity_ff_scale <= 1.0):
            raise ValueError(f"downward_gravity_ff_scale must be in [0, 1], got {self.downward_gravity_ff_scale}")
        if self.ff_blend_steps < 1:
            raise ValueError(f"ff_blend_steps must be >= 1, got {self.ff_blend_steps}")
        if not np.isfinite(self.held_jaw_offset_m) or not (-0.006 <= self.held_jaw_offset_m <= 0.006):
            raise ValueError(f"held_jaw_offset_m must be in [-0.006, 0.006], got {self.held_jaw_offset_m}")
        if not np.isfinite(self.release_timeout_max_z_err_m) or self.release_timeout_max_z_err_m <= 0.0:
            raise ValueError(f"release_timeout_max_z_err_m must be > 0, got {self.release_timeout_max_z_err_m}")
        if not np.isfinite(self.jaw_open_verify_tol_rad) or self.jaw_open_verify_tol_rad <= 0.0:
            raise ValueError(f"jaw_open_verify_tol_rad must be > 0, got {self.jaw_open_verify_tol_rad}")


@dataclass(frozen=True)
class SkillConfig:
    """Pure Layer 0 parameter bundle shared by composable manipulation skills."""

    observation_deg: tuple[float, float, float, float, float, float] = (-60.0, -45.0, 60.0, 20.0, 0.0, 45.0)
    park_duration_s: float = 2.0
    table_z_world_m: float = 0.48241
    cube_side_m: float = PHYSICAL_CUBE_SIDE_M
    open_rad: float = 0.7853981633974483
    grasp_rad: float = -0.17453292519943295
    close_steps: int = 44
    open_steps: int = 42
    settle_steps: int = 12
    hold_steps: int = 30
    max_retries: int = 2
    xy_success_tol_m: float = 0.010
    lift_height_m: float = 0.050
    carry_clearance_m: float = 0.050
    retreat_clearance_m: float = 0.040
    hover_clearance_m: float = 0.040
    arm_step_rad: float = 0.025
    guard_window_m: float = 0.015
    lower_floor_margin_m: float = 0.002
    lower_step_m: float = 0.002
    lower_max_steps: int = 60
    relax_steps: int = 6
    touchdown_speed_rad_s: float = 0.08
    touchdown_stall_z_m: float = 0.003
    touchdown_stall_steps: int = 4
    grasp_confirm_steps: int = 4
    slip_confirm_steps: int = 5
    control_dt_s: float = 1.0 / 30.0
    feedforward_grasp: FeedforwardAndGraspConfig = field(default_factory=FeedforwardAndGraspConfig)
