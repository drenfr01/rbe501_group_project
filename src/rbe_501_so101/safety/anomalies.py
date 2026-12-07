"""Runtime anomaly detector for encoder jumps, command spikes, stalls, dither, and brownouts (Layer 2)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass
from enum import StrEnum

import numpy as np

from rbe_501_so101.core.config import ARM_DOF, AnomalyThresholdsConfig
from rbe_501_so101.core.types import AnomalyStepInput, MotorStatus


class AnomalyKind(StrEnum):
    """Canonical runtime anomaly event categories."""

    ENCODER_JUMP = "encoder_jump"
    COMMAND_DISCONTINUITY = "command_discontinuity"
    ARM_TRACKING_ERROR = "arm_tracking_error"
    JAW_TRACKING_ERROR = "jaw_tracking_error"
    SUSTAINED_STALL = "sustained_stall"
    COMMAND_DITHER = "command_dither"
    PRE_ABORT_LOAD = "pre_abort_load"
    PRE_ABORT_TEMPERATURE = "pre_abort_temperature"
    PRE_ABORT_VOLTAGE = "pre_abort_voltage"
    EMPTY_JAW_JAM = "empty_jaw_jam"
    LOOP_JITTER = "loop_jitter"
    PHASE_NEAR_TIMEOUT = "phase_near_timeout"


class AnomalySeverity(StrEnum):
    """Escalation tier for detected hardware or control anomalies."""

    WARN = "warn"
    HALT_RECOVER = "halt_recover"
    SOFT_ABORT = "soft_abort"


@dataclass(frozen=True)
class AnomalyRecord:
    """Structured runtime anomaly entry persisted in per-trial JSON artifacts."""

    step: int
    t_s: float
    phase: str
    kind: AnomalyKind
    severity: AnomalySeverity
    value: float
    threshold: float
    detail: str

    def to_dict(self) -> dict[str, object]:
        """Serialize anomaly entry for JSON logging."""
        data = asdict(self)
        data["kind"] = str(self.kind)
        data["severity"] = str(self.severity)
        return data


class RuntimeAnomalyDetector:
    """Stateful per-tick detector implementing `core.protocols.AnomalyDetector`."""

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
        self._records: list[AnomalyRecord] = []
        self._tick = 0

    @property
    def records(self) -> tuple[AnomalyRecord, ...]:
        """All anomalies accumulated via `record_step()`."""
        return tuple(self._records)

    def record_step(self, step_input: AnomalyStepInput) -> tuple[AnomalyRecord, ...]:
        """Protocol hook forwarding real per-tick telemetry into `observe()` and recording events."""
        self._tick += 1
        phase_step = step_input.phase_step if step_input.phase_step > 0 else self._tick
        events = self.observe(
            step=self._tick,
            t_s=self._tick * self._dt,
            phase=step_input.phase,
            phase_step=phase_step,
            phase_budget=step_input.phase_budget,
            qpos=step_input.q_pos,
            q_cmd=step_input.q_cmd,
            qvel=step_input.q_vel,
            jaw_pct=step_input.jaw_pct,
            jaw_cmd_pct=step_input.jaw_cmd_pct,
            loop_dt_s=step_input.loop_dt_s,
            status=step_input.status,
            expect_empty_jaw=step_input.expect_empty_jaw,
        )
        self._records.extend(events)
        return events

    def reset(self) -> None:
        """Clear previous-tick history when starting a new episode, park, or retry."""
        self._prev_q = None
        self._prev_cmd = None
        self._prev_min_v = None
        self._stall_ticks = 0
        self._warned_timeout_phase = None
        self._cmd_deltas.clear()

    def reset_continuity(self) -> None:
        """Protocol method resetting step-to-step jump baseline after a park or ramp."""
        self.reset()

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
            jump_deg = float(np.max(np.abs(np.rad2deg(qpos[:ARM_DOF] - self._prev_q[:ARM_DOF]))))
            if jump_deg > self._cfg.encoder_jump_deg:
                events.append(
                    AnomalyRecord(
                        step, t_s, phase, AnomalyKind.ENCODER_JUMP, AnomalySeverity.SOFT_ABORT,
                        jump_deg, self._cfg.encoder_jump_deg,
                        f"Arm encoder jumped {jump_deg:.2f} deg in one step",
                    )
                )
        if self._prev_cmd is not None:
            delta_arm = np.rad2deg(q_cmd[:ARM_DOF] - self._prev_cmd[:ARM_DOF])
            self._cmd_deltas.append(delta_arm)
            max_step = float(np.max(np.abs(delta_arm)))
            if max_step > self._cfg.max_cmd_step_deg:
                events.append(
                    AnomalyRecord(
                        step, t_s, phase, AnomalyKind.COMMAND_DISCONTINUITY, AnomalySeverity.SOFT_ABORT,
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
        arm_err_deg = float(np.max(np.abs(np.rad2deg(q_cmd[:ARM_DOF] - qpos[:ARM_DOF]))))
        if arm_err_deg > self._cfg.arm_tracking_error_deg:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, AnomalyKind.ARM_TRACKING_ERROR, AnomalySeverity.WARN,
                    arm_err_deg, self._cfg.arm_tracking_error_deg,
                    f"Arm tracking error {arm_err_deg:.2f} deg",
                )
            )
        jaw_err = abs(jaw_cmd_pct - jaw_pct)
        if jaw_err > self._cfg.jaw_tracking_error_pct:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, AnomalyKind.JAW_TRACKING_ERROR, AnomalySeverity.WARN,
                    jaw_err, self._cfg.jaw_tracking_error_pct,
                    f"Gripper tracking lag {jaw_err:.1f}%",
                )
            )
        max_speed = float(np.max(np.abs(qvel[:ARM_DOF])))
        stalled = arm_err_deg > self._cfg.stall_error_deg and max_speed < self._cfg.stall_speed_rad_s
        self._stall_ticks = self._stall_ticks + 1 if stalled else 0
        if self._stall_ticks == self._stall_threshold_ticks:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, AnomalyKind.SUSTAINED_STALL, AnomalySeverity.WARN,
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
                        step, t_s, phase, AnomalyKind.COMMAND_DITHER, AnomalySeverity.WARN,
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
                    step, t_s, phase, AnomalyKind.PRE_ABORT_LOAD, AnomalySeverity.WARN,
                    max(loads), self._cfg.warn_load_fraction, f"Motor load {max(loads):.0%}",
                )
            )
        if temps and max(temps) > self._cfg.warn_temperature_c:
            events.append(
                AnomalyRecord(
                    step, t_s, phase, AnomalyKind.PRE_ABORT_TEMPERATURE, AnomalySeverity.WARN,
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
                    step, t_s, phase, AnomalyKind.PRE_ABORT_VOLTAGE, AnomalySeverity.WARN,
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
                            step, t_s, phase, AnomalyKind.EMPTY_JAW_JAM, AnomalySeverity.HALT_RECOVER,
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
                    step, t_s, phase, AnomalyKind.LOOP_JITTER, AnomalySeverity.WARN,
                    dt_ms, self._cfg.warn_loop_dt_ms, f"Control tick took {dt_ms:.1f} ms",
                )
            )
        if phase_budget > 0 and phase_step >= math.ceil(phase_budget * self._cfg.phase_timeout_warn_fraction):
            if self._warned_timeout_phase != phase:
                self._warned_timeout_phase = phase
                events.append(
                    AnomalyRecord(
                        step, t_s, phase, AnomalyKind.PHASE_NEAR_TIMEOUT, AnomalySeverity.WARN,
                        float(phase_step), float(phase_budget),
                        f"Phase {phase} reached {phase_step}/{phase_budget} steps",
                    )
                )
