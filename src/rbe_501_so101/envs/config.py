"""Domain configuration for Gymnasium manipulation environments and sim2real replay (Layer 3)."""

from __future__ import annotations

from dataclasses import dataclass

VIEWER_JOIN_TIMEOUT_S: float = 5.0
INITIAL_CLAMP_FILTER_DEG: float = 10.0
DEFAULT_MAX_GRIPPER_STEP_RAD: float = 0.030


@dataclass(frozen=True)
class EnvExecutionDefaults:
    """Shared execution timeouts and scripted tick budgets for simulation environments."""

    viewer_join_timeout_s: float = VIEWER_JOIN_TIMEOUT_S
    initial_clamp_filter_deg: float = INITIAL_CLAMP_FILTER_DEG
    max_gripper_step_rad: float = DEFAULT_MAX_GRIPPER_STEP_RAD
