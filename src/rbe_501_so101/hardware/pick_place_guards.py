"""Hardware-observable grasp guard, guarded lowering controller, and runtime anomaly detector."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from enum import StrEnum
import math

import numpy as np

from rbe_501_so101.config import (
    AnomalyThresholdsConfig,
    GripperCalibrationConfig,
    PhysicalPickPlaceConfig,
)
from rbe_501_so101.hardware.gripper_calibration import GripperCalibration
from rbe_501_so101.hardware.types import MotorStatus


class LoweringStatus(StrEnum):
    """State of the proprioceptive Guarded Move during `LOWER`."""

    DESCENDING = "descending"
    RELAXING = "relaxing"
    READY_TO_RELEASE = "ready_to_release"
    TIMEOUT = "timeout"


class AnomalySeverity(StrEnum):
    """Escalation tier for detected hardware or control anomalies."""

    WARN = "warn"
    HALT_RECOVER = "halt_recover"
    SOFT_ABORT = "soft_abort"


@dataclass(frozen=True)
class LoweringDecision:
    """Output of one `GuardedLoweringController.step()` tick."""

    status: LoweringStatus
    next_z_cmd_m: float
    trigger_reason: str = ""


@dataclass(frozen=True)
class AnomalyRecord:
    """Structured runtime anomaly entry persisted in per-trial JSON artifacts."""

    step: int
    t_s: float
    phase: str
    kind: str
    severity: AnomalySeverity
    value: float
    threshold: float
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Serialize anomaly entry for JSON logging."""
        data = asdict(self)
        data["severity"] = str(self.severity)
        return data


class PhysicalGraspGuard:
    """Replaces MuJoCo two-pad contact flags using calibrated gripper encoder feedback."""

    def __init__(
        self,
        calibration: GripperCalibration,
        cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
        max_safe_load_fraction: float = GripperCalibrationConfig().max_safe_load_fraction,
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

    def check_retained(self, measured_pct: float) -> bool:
        """Return False once the jaw snaps below `jaw_cube_min_pct` for `slip_confirm_steps`."""
        if measured_pct < self._cal.jaw_cube_min_pct:
            self._miss_streak += 1
        else:
            self._miss_streak = 0
        return self._miss_streak < self._cfg.slip_confirm_steps


class GuardedLoweringController:
    """Guarded Move lowering: no Z integral windup, guard-window stall detection, zero-stress relax."""

    def __init__(self, target_rest_z_m: float, cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig()) -> None:
        self._rest_z = float(target_rest_z_m)
        self._cfg = cfg
        self._guard_top_z = self._rest_z + cfg.guard_window_m
        self._floor_z = self._rest_z + cfg.lower_floor_margin_m
        self._steps = 0
        self._stall_streak = 0
        self._relax_ticks = 0
        self._relaxing = False
        self._trigger_reason = ""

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
            return LoweringDecision(LoweringStatus.TIMEOUT, z_cmd_m, "lower_timeout")
        if self._relaxing:
            return self._step_relax(z_actual_m)
        eff_cmd = float(z_cmd_m if z_eff_cmd_m is None else z_eff_cmd_m)
        ff_offset = max(0.0, eff_cmd - float(z_cmd_m))
        if z_actual_m <= self._guard_top_z + ff_offset:
            trigger = self._check_touchdown(z_cmd_m, eff_cmd, z_actual_m, max_arm_speed_rad_s)
            if trigger:
                self._relaxing = True
                self._relax_ticks = 1
                self._trigger_reason = trigger
                status = (
                    LoweringStatus.READY_TO_RELEASE
                    if self._relax_ticks >= self._cfg.relax_steps
                    else LoweringStatus.RELAXING
                )
                return LoweringDecision(status, z_actual_m, trigger)
            if self._stall_streak > 0:
                return LoweringDecision(LoweringStatus.DESCENDING, float(z_cmd_m))
        else:
            self._stall_streak = 0
        next_z = max(self._floor_z, float(z_cmd_m) - self._cfg.lower_step_m)
        return LoweringDecision(LoweringStatus.DESCENDING, next_z)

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
    ) -> str:
        """Detect proprioceptive Z-stall or hard calibrated floor arrival inside the guard window."""
        slow = max_arm_speed_rad_s <= self._cfg.touchdown_speed_rad_s
        if (z_actual_m - z_eff_cmd_m) > self._cfg.touchdown_stall_z_m and slow:
            self._stall_streak += 1
        else:
            self._stall_streak = 0
        if self._stall_streak >= self._cfg.touchdown_stall_steps:
            return "proprioceptive_z_stall"
        if z_cmd_m <= self._floor_z + 1e-6 and slow:
            return "calibrated_floor"
        return ""


class RuntimeAnomalyDetector:
    """Stateful per-tick detector for encoder jumps, command spikes, stiction stalls, dither, and brownouts."""

    def __init__(self, cfg: AnomalyThresholdsConfig, control_dt_s: float) -> None:
        self._cfg = cfg
        self._dt = float(control_dt_s)
        self._prev_q: np.ndarray | None = None
        self._prev_cmd: np.ndarray | None = None
        self._prev_min_v: float | None = None
        self._stall_ticks = 0
        self._warned_timeout_phase: str | None = None
        self._cmd_deltas: deque[np.ndarray] = deque(maxlen=cfg.dither_window_steps)
        self._stall_threshold_ticks = max(1, math.ceil(cfg.stall_duration_s / max(self._dt, 1e-6)))

    def reset(self) -> None:
        """Clear previous-tick history when starting a new episode or retry."""
        self._prev_q = None
        self._prev_cmd = None
        self._prev_min_v = None
        self._stall_ticks = 0
        self._warned_timeout_phase = None
        self._cmd_deltas.clear()

    def observe(
        self,
        step: int,
        t_s: float,
        phase: str,
        phase_step: int,
        phase_budget: int,
        qpos: np.ndarray,
        q_cmd: np.ndarray,
        qvel: np.ndarray,
        jaw_pct: float,
        jaw_cmd_pct: float,
        loop_dt_s: float,
        status: tuple[MotorStatus, ...],
        *,
        expect_empty_jaw: bool = False,
    ) -> tuple[AnomalyRecord, ...]:
        """Inspect one control tick and return every triggered `AnomalyRecord`."""
        events: list[AnomalyRecord] = []
        self._check_continuity(events, step, t_s, phase, qpos, q_cmd)
        self._check_tracking_and_stall(events, step, t_s, phase, qpos, q_cmd, qvel, jaw_pct, jaw_cmd_pct)
        self._check_dither(events, step, t_s, phase)
        self._check_status(events, step, t_s, phase, status, expect_empty_jaw)
        self._check_timing(events, step, t_s, phase, phase_step, phase_budget, loop_dt_s)
        self._prev_q = np.asarray(qpos, dtype=float).copy()
        self._prev_cmd = np.asarray(q_cmd, dtype=float).copy()
        return tuple(events)

    def _check_continuity(
        self,
        events: list[AnomalyRecord],
        step: int,
        t_s: float,
        phase: str,
        qpos: np.ndarray,
        q_cmd: np.ndarray,
    ) -> None:
        """Flag corrupt encoder jumps or sudden command discontinuities."""
        if self._prev_q is not None:
            jump_deg = float(np.max(np.abs(np.rad2deg(qpos[:5] - self._prev_q[:5]))))
            if jump_deg > self._cfg.encoder_jump_deg:
                events.append(
                    AnomalyRecord(
                        step, t_s, phase, "encoder_jump", AnomalySeverity.SOFT_ABORT,
                        jump_deg, self._cfg.encoder_jump_deg,
                        f"Arm encoder jumped {jump_deg:.2f} deg in one step",
                    )
                )
        if self._prev_cmd is not None:
            delta_arm = np.rad2deg(q_cmd[:5] - self._prev_cmd[:5])
            self._cmd_deltas.append(delta_arm)
            max_step = float(np.max(np.abs(delta_arm)))
            if max_step > self._cfg.max_cmd_step_deg:
                events.append(
                    AnomalyRecord(
                        step, t_s, phase, "command_discontinuity", AnomalySeverity.SOFT_ABORT,
                        max_step, self._cfg.max_cmd_step_deg,
                        f"Arm command stepped {max_step:.2f} deg in one tick",
                    )
                )

    def _check_tracking_and_stall(
        self,
        events: list[AnomalyRecord],
        step: int,
        t_s: float,
        phase: str,
        qpos: np.ndarray,
        q_cmd: np.ndarray,
        qvel: np.ndarray,
        jaw_pct: float,
        jaw_cmd_pct: float,
    ) -> None:
        """Flag large arm/jaw tracking lag and sustained stiction stalls."""
        arm_err_deg = float(np.max(np.abs(np.rad2deg(q_cmd[:5] - qpos[:5]))))
        if arm_err_deg > self._cfg.arm_tracking_error_deg:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, "arm_tracking_error", AnomalySeverity.WARN,
                    arm_err_deg, self._cfg.arm_tracking_error_deg,
                    f"Arm tracking error {arm_err_deg:.2f} deg",
                )
            )
        jaw_err = abs(jaw_cmd_pct - jaw_pct)
        if jaw_err > self._cfg.jaw_tracking_error_pct:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, "jaw_tracking_error", AnomalySeverity.WARN,
                    jaw_err, self._cfg.jaw_tracking_error_pct,
                    f"Gripper tracking lag {jaw_err:.1f}%",
                )
            )
        max_speed = float(np.max(np.abs(qvel[:5])))
        stalled = arm_err_deg > self._cfg.stall_error_deg and max_speed < self._cfg.stall_speed_rad_s
        self._stall_ticks = self._stall_ticks + 1 if stalled else 0
        if self._stall_ticks == self._stall_threshold_ticks:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, "sustained_stall", AnomalySeverity.WARN,
                    arm_err_deg, self._cfg.stall_error_deg,
                    f"Stalled at {arm_err_deg:.2f} deg for {self._cfg.stall_duration_s:.2f} s",
                )
            )

    def _check_dither(self, events: list[AnomalyRecord], step: int, t_s: float, phase: str) -> None:
        """Flag high-rate alternating command sign reversals above `dither_step_deg`."""
        if len(self._cmd_deltas) < self._cfg.dither_window_steps:
            return
        arr = np.stack(self._cmd_deltas, axis=0)
        for j in range(arr.shape[1]):
            col = arr[:, j]
            mean_step = float(np.mean(np.abs(col)))
            flips = int(np.sum((col[:-1] * col[1:]) < 0.0))
            if flips >= self._cfg.dither_min_sign_flips and mean_step > self._cfg.dither_step_deg:
                events.append(
                    AnomalyRecord(
                        step, t_s, phase, "command_dither", AnomalySeverity.WARN,
                        mean_step, self._cfg.dither_step_deg,
                        f"Joint {j} dithered ({flips} sign flips, mean {mean_step:.2f} deg/step)",
                    )
                )
                return

    def _check_status(
        self,
        events: list[AnomalyRecord],
        step: int,
        t_s: float,
        phase: str,
        status: tuple[MotorStatus, ...],
        expect_empty_jaw: bool,
    ) -> None:
        """Flag pre-abort thermal, load, voltage brownout, or empty-jaw jam conditions."""
        if not status:
            return
        loads = [m.load_fraction for m in status if np.isfinite(m.load_fraction)]
        temps = [m.temperature_c for m in status if np.isfinite(m.temperature_c)]
        volts = [m.voltage_v for m in status if np.isfinite(m.voltage_v)]
        if loads and max(loads) > self._cfg.warn_load_fraction:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, "pre_abort_load", AnomalySeverity.WARN,
                    max(loads), self._cfg.warn_load_fraction, f"Motor load {max(loads):.0%}",
                )
            )
        if temps and max(temps) > self._cfg.warn_temperature_c:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, "pre_abort_temperature", AnomalySeverity.WARN,
                    max(temps), self._cfg.warn_temperature_c, f"Motor temp {max(temps):.1f} C",
                )
            )
        self._check_voltage(events, step, t_s, phase, volts)
        if expect_empty_jaw:
            self._check_empty_jaw_jam(events, step, t_s, phase, status)

    def _check_voltage(
        self,
        events: list[AnomalyRecord],
        step: int,
        t_s: float,
        phase: str,
        volts: list[float],
    ) -> None:
        """Detect low bus voltage or sudden voltage sag (> `warn_voltage_drop_v`)."""
        if not volts:
            return
        min_v = min(volts)
        dropped = self._prev_min_v is not None and (self._prev_min_v - min_v) > self._cfg.warn_voltage_drop_v
        if min_v < self._cfg.warn_voltage_min_v or dropped:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, "pre_abort_voltage", AnomalySeverity.WARN,
                    min_v, self._cfg.warn_voltage_min_v, f"Bus voltage {min_v:.2f} V",
                )
            )
        self._prev_min_v = min_v

    def _check_empty_jaw_jam(
        self,
        events: list[AnomalyRecord],
        step: int,
        t_s: float,
        phase: str,
        status: tuple[MotorStatus, ...],
    ) -> None:
        """Flag unexpectedly high gripper load while moving with an open/empty jaw."""
        for motor in status:
            if motor.name == "gripper" and np.isfinite(motor.load_fraction):
                if motor.load_fraction > self._cfg.empty_jaw_jam_load_fraction:
                    events.append(
                        AnomalyRecord(
                            step, t_s, phase, "empty_jaw_jam", AnomalySeverity.HALT_RECOVER,
                            motor.load_fraction, self._cfg.empty_jaw_jam_load_fraction,
                            f"Gripper load {motor.load_fraction:.0%} while jaw expected empty",
                        )
                    )

    def _check_timing(
        self,
        events: list[AnomalyRecord],
        step: int,
        t_s: float,
        phase: str,
        phase_step: int,
        phase_budget: int,
        loop_dt_s: float,
    ) -> None:
        """Flag single-tick loop jitter and phases nearing step budget exhaustion."""
        dt_ms = loop_dt_s * 1000.0
        if dt_ms > self._cfg.warn_loop_dt_ms:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, "loop_jitter", AnomalySeverity.WARN,
                    dt_ms, self._cfg.warn_loop_dt_ms, f"Control tick took {dt_ms:.1f} ms",
                )
            )
        if phase_budget > 0 and phase_step >= math.ceil(phase_budget * self._cfg.phase_timeout_warn_fraction):
            if self._warned_timeout_phase != phase:
                self._warned_timeout_phase = phase
                events.append(
                    AnomalyRecord(
                        step, t_s, phase, "phase_near_timeout", AnomalySeverity.WARN,
                        float(phase_step), float(phase_budget),
                        f"Phase {phase} reached {phase_step}/{phase_budget} steps",
                    )
                )
