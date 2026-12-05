"""Hardware-layer protocols for physical manipulation and sensing boundaries."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from rbe_501_so101.envs.protocols import RobotBackend
from rbe_501_so101.envs.types import RobotState
from rbe_501_so101.hardware.types import MotorStatus


@runtime_checkable
class GraspHardwareBackend(RobotBackend, Protocol):
    """Physical (or sim-bus) robot backend supporting bounded arm + gripper control."""

    @property
    def max_gripper_step_rad(self) -> float:
        """Maximum gripper command change allowed in a single control step (rad)."""
        ...

    @property
    def last_loop_dt_s(self) -> float:
        """Measured elapsed wall/clock duration of the previous control step (s)."""
        ...

    def apply_gripper_delta(self, delta_rad: float) -> None:
        """Integrate a rate-limited, range-clipped gripper delta (rad)."""
        ...

    def set_gripper_rad(self, target_rad: float) -> None:
        """Advance the gripper command toward `target_rad` within the per-step rate cap."""
        ...

    def gripper_limits_rad(self) -> tuple[float, float]:
        """Safe `(lower, upper)` gripper limits in sim radians."""
        ...

    def gripper_pct_from_rad(self, angle_rad: float) -> float:
        """Convert sim gripper radians to LeRobot gripper percentage (0-100)."""
        ...

    def gripper_rad_from_pct(self, percent: float) -> float:
        """Convert LeRobot gripper percentage (0-100) to sim gripper radians."""
        ...

    def latest_status(self) -> tuple[MotorStatus, ...]:
        """Most recently polled motor status snapshot (empty before first poll)."""
        ...

    def ramp_to(self, goal_q_rad: np.ndarray, duration_s: float) -> RobotState:
        """Smoothly ramp all joints to `goal_q_rad` under safety checks and return state."""
        ...
