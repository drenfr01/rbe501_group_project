"""Domain configuration for hardware calibration, joint mapping, sag fitting, and pose checks (Layer 2)."""

from __future__ import annotations

from dataclasses import dataclass
from math import radians
from pathlib import Path
from typing import Self

from rbe_501_so101.core.config import (
    DATA_DIR,
    DEFAULT_DELTA_Q_MAX_RAD,
    ENCODER_COUNTS_PER_REV,
    PathCheckConfig,
)


@dataclass(frozen=True)
class JointMappingEntry:
    """Linear conversion for one arm joint: ``sim_rad = sign * deg2rad(lerobot_deg) + offset_rad``."""

    sign: float = 1.0
    offset_rad: float = 0.0


@dataclass(frozen=True)
class HardwareConfig:
    """Physical SO-101 connection, unit mapping defaults, and motion limits."""

    port: str = "/dev/so101_follower"
    robot_id: str = "rbe501_follower"
    max_relative_target_deg: float = 10.0
    position_p_gain: int = 24
    position_p_gain_range: tuple[int, int] = (1, 254)
    expected_max_torque_limit: int = 1000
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
        """Largest per-step command change deployed on the arm: default sim rate times `speed_scale`."""
        return self.speed_scale * DEFAULT_DELTA_Q_MAX_RAD

    def sim_joint_window_rad(self) -> tuple[tuple[float, float], ...]:
        """Real calibrated arm range in sim radians, shrunk by `limit_margin_rad`."""
        window = []
        for half, entry in zip(self.real_half_range_deg, self.joint_map, strict=True):
            ends = sorted(entry.sign * radians(s * half) + entry.offset_rad for s in (-1.0, 1.0))
            window.append((ends[0] + self.limit_margin_rad, ends[1] - self.limit_margin_rad))
        return tuple(window)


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
class SagCheckConfig:
    """Phase 0: how each recorded pose is approached and sampled."""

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
    """Stiffness and stiction fit thresholds for Phase 0 sag analysis."""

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
    """A pose in sim degrees (arm joints) and the physical check description."""

    name: str
    sim_deg: tuple[float, ...]
    check: str


DEFAULT_CHECK_POSES: tuple[CheckPose, ...] = (
    CheckPose("L_pose", (0.0, 0.0, 0.0, 0.0, 0.0), "upper arm vertical (90°), forearm level (0°), gripper level (0°)"),
    CheckPose("forearm_up_30", (0.0, 0.0, -30.0, 0.0, 0.0), "upper arm vertical, forearm and gripper 30° above level"),
    CheckPose(
        "lean_forward_30",
        (0.0, 30.0, -30.0, 0.0, 0.0),
        "upper arm 30° forward of vertical, forearm and gripper level",
    ),
    CheckPose(
        "wrist_down_45",
        (0.0, 0.0, 0.0, 45.0, 0.0),
        "upper arm vertical, forearm level, gripper 45° below level",
    ),
    CheckPose("pan_45", (45.0, 0.0, 0.0, 0.0, 0.0), "L pose with the base turned 45° from straight ahead"),
)


@dataclass(frozen=True)
class PoseCheckConfig:
    """Pose check: command known sim poses on the real arm and compare with level measurements."""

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
    """Plan step 10: calibrated sim replay tolerance against real sag measurements."""

    tolerance_deg: float = 1.0
    experiment_suffix: str = "calibrated_sim_gate"


@dataclass(frozen=True)
class MirrorConfig:
    """Phase 1 mirror tool loop rate and where reference readings are saved."""

    loop_hz: float = 30.0
    references_dir: Path = DATA_DIR / "joint_mapping"
    references_filename: str = "references.json"
