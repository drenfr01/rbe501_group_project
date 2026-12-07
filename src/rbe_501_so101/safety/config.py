"""Domain configuration for geometric, path, shield, and cross-config safety invariants (Layer 2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Self

from rbe_501_so101.core.config import AnomalyThresholdsConfig, PathCheckConfig

DEFAULT_SHIELD_ITERATIONS: int = 6

__all__ = [
    "DEFAULT_SHIELD_ITERATIONS",
    "AnomalyThresholdsConfig",
    "PathCheckConfig",
    "SafetyConfig",
    "ShieldConfig",
    "validate_safety_invariants",
]


@dataclass(frozen=True)
class ShieldConfig:
    """Configuration for the binary-search residual safety shield."""

    search_iterations: int = DEFAULT_SHIELD_ITERATIONS

    def __post_init__(self) -> None:
        """Require at least one bisection iteration."""
        if self.search_iterations < 1:
            raise ValueError(f"search_iterations must be >= 1, got {self.search_iterations}")


@dataclass(frozen=True)
class SafetyConfig:
    """Abort thresholds checked on every hardware control step."""

    max_temperature_c: float = 55.0
    max_load_fraction: float = 0.8
    max_consecutive_overruns: int = 3
    table_clearance_m: float = 0.02
    obstacle_clearance_m: float = 0.002
    pinch_clearance_m: float = 0.004
    status_check_every_steps: int = 10
    clearance_root_body: str = "upper_arm_link"
    use_geom_clearance: bool = False
    distance_search_m: float = 0.05

    @classmethod
    def for_manipulation(cls, table_clearance_m: float = 0.004) -> Self:
        """Safety thresholds for close-to-table grasping using collision-geom clearance."""
        return cls(table_clearance_m=table_clearance_m, use_geom_clearance=True)


def validate_safety_invariants(
    *,
    safety_cfg: SafetyConfig,
    anomaly_cfg: AnomalyThresholdsConfig,
    pp_cfg: Any,
    hw_cfg: Any,
    control_dt_s: float,
    cube_side_m: float,
    gripper_cal_max_load: float = 0.60,
    grasp_guard_max_load: float = 0.70,
    carry_clearance_m: float | None = None,
    hover_clearance_m: float | None = None,
) -> None:
    """Verify cross-config pre-torque safety invariants before motor torque is enabled."""
    _check_load_hierarchy(
        anomaly_cfg.warn_load_fraction,
        gripper_cal_max_load,
        grasp_guard_max_load,
        safety_cfg.max_load_fraction,
    )
    _check_thermal_and_timing(
        anomaly_cfg.warn_temperature_c,
        safety_cfg.max_temperature_c,
        anomaly_cfg.warn_loop_dt_ms,
        control_dt_s,
    )
    _check_step_rates(pp_cfg.arm_rate_rad, hw_cfg.max_command_step_rad, hw_cfg.max_relative_target_deg)
    _check_geometry_invariants(
        lower_step_m=pp_cfg.lower_step_m,
        guard_window_m=pp_cfg.guard_window_m,
        carry_clearance_m=pp_cfg.lift_height_m if carry_clearance_m is None else carry_clearance_m,
        hover_clearance_m=pp_cfg.hover_height_m if hover_clearance_m is None else hover_clearance_m,
        cube_side_m=cube_side_m,
    )


def _check_load_hierarchy(
    warn_load: float,
    cal_max_load: float,
    guard_max_load: float,
    safety_max_load: float,
) -> None:
    """Enforce strict 3-tier load escalation: warn < cal <= guard < hard safety abort."""
    if not (warn_load < cal_max_load <= guard_max_load < safety_max_load):
        raise ValueError(
            "Violated load safety hierarchy: require "
            f"warn_load_fraction ({warn_load}) < gripper_cal_max_load ({cal_max_load}) "
            f"<= grasp_guard_max_load ({guard_max_load}) < safety_max_load_fraction ({safety_max_load})"
        )


def _check_thermal_and_timing(
    warn_temp_c: float,
    max_temp_c: float,
    warn_loop_dt_ms: float,
    control_dt_s: float,
) -> None:
    """Enforce thermal warning below abort threshold and jitter budget above control period."""
    if warn_temp_c >= max_temp_c:
        raise ValueError(
            f"Violated thermal safety hierarchy: warn_temperature_c ({warn_temp_c}) >= "
            f"safety max_temperature_c ({max_temp_c})"
        )
    period_ms = control_dt_s * 1000.0
    if warn_loop_dt_ms <= period_ms:
        raise ValueError(
            f"Violated loop timing margin: warn_loop_dt_ms ({warn_loop_dt_ms:.1f} ms) "
            f"must exceed nominal control period ({period_ms:.1f} ms)"
        )


def _check_step_rates(
    arm_rate_rad: float,
    max_command_step_rad: float,
    max_relative_target_deg: float,
) -> None:
    """Ensure planner arm step cap never exceeds hardware command or relative-target caps."""
    if arm_rate_rad > max_command_step_rad:
        raise ValueError(
            f"Violated step-rate cap: arm_rate_rad ({arm_rate_rad:.4f}) > "
            f"max_command_step_rad ({max_command_step_rad:.4f})"
        )
    if math.degrees(arm_rate_rad) > max_relative_target_deg:
        raise ValueError(
            f"Violated relative-target cap: arm_rate_rad ({math.degrees(arm_rate_rad):.2f} deg) > "
            f"max_relative_target_deg ({max_relative_target_deg:.2f} deg)"
        )


def _check_geometry_invariants(
    *,
    lower_step_m: float,
    guard_window_m: float,
    carry_clearance_m: float,
    hover_clearance_m: float,
    cube_side_m: float,
) -> None:
    """Enforce guarded lowering step <= window, carry clearance >= cube side, and positive hover."""
    if lower_step_m > guard_window_m:
        raise ValueError(f"Violated guarded lowering invariant: lower_step_m ({lower_step_m}) > guard_window_m ({guard_window_m})")
    if carry_clearance_m < cube_side_m:
        raise ValueError(f"Violated carry clearance invariant: carry_clearance_m ({carry_clearance_m}) < cube_side_m ({cube_side_m})")
    if hover_clearance_m <= 0.0:
        raise ValueError(f"Violated hover clearance invariant: hover_clearance_m ({hover_clearance_m}) must be > 0")
