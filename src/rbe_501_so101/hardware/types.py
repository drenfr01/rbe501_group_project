"""Typed motor readings and hardware calibration DTOs."""

from __future__ import annotations

from dataclasses import dataclass

from rbe_501_so101.core.types import MotorSettings, MotorStatus


@dataclass(frozen=True, slots=True)
class PassiveJawLandmarks:
    """Passive (torque-off) gripper jaw percentage landmarks."""

    empty_closed_pct: float
    cube_contact_pct: float
    full_open_pct: float


@dataclass(frozen=True, slots=True)
class GripperHoldSample:
    """Averaged jaw position and load telemetry during a powered gripper hold step."""

    measured_pct: float
    mean_load_fraction: float
    max_load_fraction: float


__all__ = [
    "GripperHoldSample",
    "MotorSettings",
    "MotorStatus",
    "PassiveJawLandmarks",
]
