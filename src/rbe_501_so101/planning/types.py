"""Typed data structures and exceptions for trajectory planning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class PlanningError(RuntimeError):
    """Raised when workspace bounds, IK convergence, or up-front clearance validation fails."""


@dataclass(frozen=True)
class PlannedSegment:
    """Validated, time-scaled joint-space and Cartesian waypoint sequence for one phase."""

    phase: str
    waypoints_q: tuple[np.ndarray, ...]
    waypoints_xyz: tuple[np.ndarray, ...]
    min_clearance_m: float


@dataclass(frozen=True)
class PlannedPickPlace:
    """Full pre-validated trajectory from hover through retreat, solved before motor motion."""

    cube_world_m: np.ndarray
    dest_world_m: np.ndarray
    cube_yaw_rad: float
    wrist_roll_branch_offset_rad: float
    min_clearance_m: float
    hover_cube: PlannedSegment
    descend: PlannedSegment
    lift: PlannedSegment
    carry: PlannedSegment
    lower_approach: PlannedSegment
    retreat: PlannedSegment
