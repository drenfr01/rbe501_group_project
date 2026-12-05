"""Protocols for swappable time-scaling profiles and trajectory planners."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.planning.types import PlannedPickPlace, PlannedSegment


@runtime_checkable
class TimeScaler(Protocol):
    """Monotone normalized path schedule `s(tau) in [0, 1]` for `tau in [0, 1]`."""

    @property
    def peak_speed_factor(self) -> float:
        """Maximum derivative `max ds/dtau` over `[0, 1]` (used to size step count)."""
        ...

    def scale(self, tau: float) -> float:
        """Normalized path progress `s(tau)` in `[0, 1]`."""
        ...

    def speed_factor(self, tau: float) -> float:
        """Normalized path speed `ds/dtau >= 0` at `tau in [0, 1]`."""
        ...


@runtime_checkable
class TrajectoryPlanner(Protocol):
    """Pre-plans and safety-verifies robot manipulation trajectories before motion."""

    def pinch_forward(self, q: np.ndarray) -> np.ndarray:
        """World-frame pinch-point XYZ (m) for joint configuration `q`."""
        ...

    def apply_gravity_ff(self, q_ref: np.ndarray) -> np.ndarray:
        """Add bounded static gravity feedforward (`torque / kp`) to arm joints."""
        ...

    def plan_hover(self, cube_base: Pose, q_start: np.ndarray, open_rad: float) -> PlannedSegment:
        """Plan and verify a safe hover pose above the localized cube."""
        ...

    def plan_full(
        self,
        cube_base: Pose,
        dest_base: Pose,
        q_start: np.ndarray,
        *,
        open_rad: float,
        grasp_rad: float,
    ) -> PlannedPickPlace:
        """Plan and verify the complete pick-and-place trajectory."""
        ...
