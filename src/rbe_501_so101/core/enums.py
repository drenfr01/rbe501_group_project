"""Canonical Layer 0 `StrEnum` definitions shared across perception, control, planning, and tasks."""

from __future__ import annotations

from enum import StrEnum


class LoweringStatus(StrEnum):
    """State of the proprioceptive Guarded Move during `LOWER`."""

    DESCENDING = "descending"
    RELAXING = "relaxing"
    READY_TO_RELEASE = "ready_to_release"
    TIMEOUT = "timeout"


class TouchdownTrigger(StrEnum):
    """Reason a proprioceptive Guarded Move transitioned to relaxation or timeout."""

    NONE = ""
    LOWER_TIMEOUT = "lower_timeout"
    PROPRIOCEPTIVE_Z_STALL = "proprioceptive_z_stall"
    CALIBRATED_FLOOR = "calibrated_floor"
