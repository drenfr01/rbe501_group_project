"""Hardware-observable grasp confirmation and proprioceptive guarded lowering (Layer 2)."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from rbe_501_so101.control.config import DEFAULT_MAX_SAFE_LOAD_FRACTION
from rbe_501_so101.core.enums import LoweringStatus, TouchdownTrigger
from rbe_501_so101.core.types import LoweringDecision

__all__ = [
    "DEFAULT_MAX_SAFE_LOAD_FRACTION",
    "GuardedLoweringController",
    "LoweringDecision",
    "LoweringStatus",
    "PhysicalGraspGuard",
    "TouchdownTrigger",
]


class _GripperThresholds(Protocol):
    """Minimal gripper calibration interface required by `PhysicalGraspGuard`."""

    @property
    def jaw_cube_min_pct(self) -> float: ...

    def is_cube_grasped(self, measured_pct: float) -> bool: ...


class _GraspGuardParams(Protocol):
    """Minimal debounce step counts required by `PhysicalGraspGuard`."""

    @property
    def grasp_confirm_steps(self) -> int: ...

    @property
    def slip_confirm_steps(self) -> int: ...


class _LoweringParams(Protocol):
    """Minimal lowering thresholds required by `GuardedLoweringController`."""

    @property
    def guard_window_m(self) -> float: ...

    @property
    def lower_floor_margin_m(self) -> float: ...

    @property
    def lower_step_m(self) -> float: ...

    @property
    def lower_max_steps(self) -> int: ...

    @property
    def relax_steps(self) -> int: ...

    @property
    def touchdown_speed_rad_s(self) -> float: ...

    @property
    def touchdown_stall_z_m(self) -> float: ...

    @property
    def touchdown_stall_steps(self) -> int: ...


class PhysicalGraspGuard:
    """Replaces MuJoCo two-pad contact flags using calibrated gripper encoder feedback."""

    def __init__(
        self,
        calibration: _GripperThresholds,
        cfg: _GraspGuardParams,
        max_safe_load_fraction: float = DEFAULT_MAX_SAFE_LOAD_FRACTION,
    ) -> None:
        self._cal = calibration
        self._cfg = cfg
        self._max_load = float(max_safe_load_fraction)
        self._confirm_streak = 0
        self._miss_streak = 0

    def reset(self) -> None:
        """Clear grasp confirmation and slip debounce counters."""
        self._confirm_streak = 0
        self._miss_streak = 0

    def update_confirm(self, measured_pct: float, gripper_load: float) -> bool:
        """Return True once the jaw stays inside the held-cube window for `grasp_confirm_steps`."""
        load_ok = (not np.isfinite(gripper_load)) or (gripper_load <= self._max_load)
        held = self._cal.is_cube_grasped(measured_pct) and load_ok
        self._confirm_streak = self._confirm_streak + 1 if held else 0
        return self._confirm_streak >= self._cfg.grasp_confirm_steps

    def confirm_grasp(self, samples: tuple[tuple[float, float], ...]) -> bool:
        """Batch protocol helper returning True if `(measured_pct, load)` samples confirm grasp."""
        self.reset()
        return any(self.update_confirm(pct, load) for pct, load in samples)

    def check_retained(self, measured_pct: float) -> bool:
        """Return False once the jaw snaps below `jaw_cube_min_pct` for `slip_confirm_steps`."""
        if measured_pct < self._cal.jaw_cube_min_pct:
            self._miss_streak += 1
        else:
            self._miss_streak = 0
        return self._miss_streak < self._cfg.slip_confirm_steps


class GuardedLoweringController:
    """Guarded Move lowering: no Z integral windup, guard-window stall detection, zero-stress relax."""

    def __init__(self, target_rest_z_m: float, cfg: _LoweringParams) -> None:
        self._rest_z = float(target_rest_z_m)
        self._cfg = cfg
        self._guard_top_z = self._rest_z + cfg.guard_window_m
        self._floor_z = self._rest_z + cfg.lower_floor_margin_m
        self._steps = 0
        self._stall_streak = 0
        self._relax_ticks = 0
        self._relaxing = False
        self._trigger_reason: TouchdownTrigger = TouchdownTrigger.NONE

    def step(
        self,
        z_cmd_m: float,
        z_actual_m: float,
        max_arm_speed_rad_s: float,
        *,
        z_eff_cmd_m: float | None = None,
    ) -> LoweringDecision:
        """Advance one guarded-lowering tick and report whether to descend, relax, or release."""
        self._steps += 1
        if self._steps > self._cfg.lower_max_steps:
            return LoweringDecision(LoweringStatus.TIMEOUT, z_cmd_m, TouchdownTrigger.LOWER_TIMEOUT)
        if self._relaxing:
            return self._step_relax(z_actual_m)
        eff_cmd = float(z_cmd_m if z_eff_cmd_m is None else z_eff_cmd_m)
        ff_offset = max(0.0, eff_cmd - float(z_cmd_m))
        if z_actual_m <= self._guard_top_z + ff_offset:
            return self._step_in_guard_window(z_cmd_m, eff_cmd, z_actual_m, max_arm_speed_rad_s)
        self._stall_streak = 0
        next_z = max(self._floor_z, float(z_cmd_m) - self._cfg.lower_step_m)
        return LoweringDecision(LoweringStatus.DESCENDING, next_z)

    def _step_in_guard_window(
        self, z_cmd_m: float, z_eff_cmd_m: float, z_actual_m: float, max_arm_speed_rad_s: float
    ) -> LoweringDecision:
        """Handle guarded-window touchdown detection, stall hold, or incremental descent."""
        trigger = self._check_touchdown(z_cmd_m, z_eff_cmd_m, z_actual_m, max_arm_speed_rad_s)
        if trigger is not TouchdownTrigger.NONE:
            return self._enter_relax(z_actual_m, trigger)
        if self._stall_streak > 0:
            return LoweringDecision(LoweringStatus.DESCENDING, float(z_cmd_m))
        next_z = max(self._floor_z, float(z_cmd_m) - self._cfg.lower_step_m)
        return LoweringDecision(LoweringStatus.DESCENDING, next_z)

    def _enter_relax(self, z_actual_m: float, trigger: TouchdownTrigger) -> LoweringDecision:
        """Transition into zero-stress relax phase on the first detected touchdown tick."""
        self._relaxing = True
        self._relax_ticks = 1
        self._trigger_reason = trigger
        status = LoweringStatus.READY_TO_RELEASE if self._relax_ticks >= self._cfg.relax_steps else LoweringStatus.RELAXING
        return LoweringDecision(status, z_actual_m, trigger)

    def _step_relax(self, z_actual_m: float) -> LoweringDecision:
        """Hold zero-stress pose (`q_cmd <- q_actual`) for `relax_steps` ticks before release."""
        self._relax_ticks += 1
        status = (
            LoweringStatus.READY_TO_RELEASE
            if self._relax_ticks >= self._cfg.relax_steps
            else LoweringStatus.RELAXING
        )
        return LoweringDecision(status, z_actual_m, self._trigger_reason)

    def _check_touchdown(
        self, z_cmd_m: float, z_eff_cmd_m: float, z_actual_m: float, max_arm_speed_rad_s: float
    ) -> TouchdownTrigger:
        """Detect proprioceptive Z-stall or hard calibrated floor arrival inside the guard window."""
        slow = max_arm_speed_rad_s <= self._cfg.touchdown_speed_rad_s
        if (z_actual_m - z_eff_cmd_m) > self._cfg.touchdown_stall_z_m and slow:
            self._stall_streak += 1
        else:
            self._stall_streak = 0
        if self._stall_streak >= self._cfg.touchdown_stall_steps:
            return TouchdownTrigger.PROPRIOCEPTIVE_Z_STALL
        if z_cmd_m <= self._floor_z + 1e-6 and slow:
            return TouchdownTrigger.CALIBRATED_FLOOR
        return TouchdownTrigger.NONE
