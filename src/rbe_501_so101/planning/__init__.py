"""Dedicated trajectory planning package: Cartesian/cylindrical paths, time-scaling, and guarded planning."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rbe_501_so101.planning.config import PhysicalPickPlaceConfig, PlannerConfig
    from rbe_501_so101.planning.paths import (
        base_to_world_rest,
        cylindrical_arc_points,
        linear_points,
        polar_around_pan,
        validate_workspace_point,
    )
    from rbe_501_so101.planning.planner import PhysicalTrajectoryPlanner
    from rbe_501_so101.planning.protocols import TimeScaler, TrajectoryPlanner
    from rbe_501_so101.planning.time_scaling import (
        LinearTimeScaler,
        MinimumJerkTimeScaler,
        TrapezoidalTimeScaler,
        make_time_scaler,
        resample_joint_trajectory,
    )
    from rbe_501_so101.planning.types import PlannedPickPlace, PlannedSegment, PlanningError

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PhysicalPickPlaceConfig": ("rbe_501_so101.planning.config", "PhysicalPickPlaceConfig"),
    "PlannerConfig": ("rbe_501_so101.planning.config", "PlannerConfig"),
    "base_to_world_rest": ("rbe_501_so101.planning.paths", "base_to_world_rest"),
    "cylindrical_arc_points": ("rbe_501_so101.planning.paths", "cylindrical_arc_points"),
    "linear_points": ("rbe_501_so101.planning.paths", "linear_points"),
    "polar_around_pan": ("rbe_501_so101.planning.paths", "polar_around_pan"),
    "validate_workspace_point": ("rbe_501_so101.planning.paths", "validate_workspace_point"),
    "PhysicalTrajectoryPlanner": ("rbe_501_so101.planning.planner", "PhysicalTrajectoryPlanner"),
    "TimeScaler": ("rbe_501_so101.planning.protocols", "TimeScaler"),
    "TrajectoryPlanner": ("rbe_501_so101.planning.protocols", "TrajectoryPlanner"),
    "LinearTimeScaler": ("rbe_501_so101.planning.time_scaling", "LinearTimeScaler"),
    "MinimumJerkTimeScaler": ("rbe_501_so101.planning.time_scaling", "MinimumJerkTimeScaler"),
    "TrapezoidalTimeScaler": ("rbe_501_so101.planning.time_scaling", "TrapezoidalTimeScaler"),
    "make_time_scaler": ("rbe_501_so101.planning.time_scaling", "make_time_scaler"),
    "resample_joint_trajectory": ("rbe_501_so101.planning.time_scaling", "resample_joint_trajectory"),
    "PlannedPickPlace": ("rbe_501_so101.planning.types", "PlannedPickPlace"),
    "PlannedSegment": ("rbe_501_so101.planning.types", "PlannedSegment"),
    "PlanningError": ("rbe_501_so101.planning.types", "PlanningError"),
}

__all__ = [
    "LinearTimeScaler",
    "MinimumJerkTimeScaler",
    "PhysicalPickPlaceConfig",
    "PhysicalTrajectoryPlanner",
    "PlannedPickPlace",
    "PlannedSegment",
    "PlannerConfig",
    "PlanningError",
    "TimeScaler",
    "TrajectoryPlanner",
    "TrapezoidalTimeScaler",
    "base_to_world_rest",
    "cylindrical_arc_points",
    "linear_points",
    "make_time_scaler",
    "polar_around_pan",
    "resample_joint_trajectory",
    "validate_workspace_point",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve planning exports to prevent eager cycles with domain configs."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    return getattr(import_module(module_name), attr_name)
