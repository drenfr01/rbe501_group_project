"""Domain configuration for trajectory planning and physical pick-and-place execution (Layer 2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import radians
from pathlib import Path

from rbe_501_so101.core.config import (
    DATA_DIR,
    AnomalyThresholdsConfig,
    CubeCvConfig,
    CubeDetectorMode,
    FeedforwardAndGraspConfig,
)
from rbe_501_so101.core.enums import TimeScalingProfile


@dataclass(frozen=True)
class PhysicalPickPlaceConfig:
    """Centralized settings for trajectory planning and physical vision-guided pick-and-place."""

    radial_min_m: float = 0.120
    radial_max_m: float = 0.300
    azimuth_max_deg: float = 60.0
    hover_height_m: float = 0.040
    lift_height_m: float = 0.040
    retreat_height_m: float = 0.040
    grasp_z_offset_m: float = 0.0
    cartesian_step_m: float = 0.004
    carry_arc_step_m: float = 0.005
    time_scaling: TimeScalingProfile | str = TimeScalingProfile.MINIMUM_JERK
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
    feedforward_grasp: FeedforwardAndGraspConfig = field(default_factory=FeedforwardAndGraspConfig)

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


PlannerConfig = PhysicalPickPlaceConfig
