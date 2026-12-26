"""Automated live hardware and camera pre-flight health gate (Layer 2)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from rbe_501_so101.core.enums import FailureCategory
from rbe_501_so101.core.protocols import JointBus
from rbe_501_so101.core.types import MotorSettings, MotorStatus

_V4L2_MANUAL_EXPOSURE = 1


class PreflightError(RuntimeError):
    """Raised when live hardware or V4L2 camera settings fail pre-flight readiness."""

    def __init__(self, message: str, *, category: FailureCategory = FailureCategory.HARDWARE_PREFLIGHT) -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class PreflightConfig:
    """Expected servo and V4L2 lock thresholds verified before energizing live motion."""

    expected_joints: tuple[str, ...]
    min_voltage_v: float = 4.8
    expected_p_gain: int | None = None
    expected_max_torque_limit: int | None = None
    expected_focus: int | None = None
    focus_tol: int = 2
    expected_exposure: float | None = None
    exposure_tol: float = 2.0


@dataclass(frozen=True)
class PreflightReport:
    """Recorded hardware and camera readback returned by `run_preflight_check()`."""

    ok: bool
    motor_status: tuple[MotorStatus, ...] = ()
    motor_settings: tuple[MotorSettings, ...] = ()
    camera_settings: Mapping[str, Any] = field(default_factory=dict)


def _check_focus_lock(camera_settings: Mapping[str, Any], cfg: PreflightConfig) -> None:
    """Verify autofocus is disabled and manual focus matches `cfg.expected_focus` (fail-closed)."""
    if cfg.expected_focus is None:
        return
    auto_focus = camera_settings.get("auto_focus")
    if auto_focus is None:
        raise PreflightError("Camera readback missing required 'auto_focus' field")
    if int(auto_focus) != 0:
        raise PreflightError(f"Camera autofocus is still enabled (auto_focus={auto_focus})")
    focus = camera_settings.get("focus")
    if focus is None:
        raise PreflightError("Camera readback missing required 'focus' field")
    if abs(int(focus) - cfg.expected_focus) > cfg.focus_tol:
        raise PreflightError(f"Camera focus mismatch: got {focus}, expected {cfg.expected_focus}")


def _check_exposure_lock(camera_settings: Mapping[str, Any], cfg: PreflightConfig) -> None:
    """Verify manual exposure mode and value match `cfg.expected_exposure` (fail-closed)."""
    if cfg.expected_exposure is None:
        return
    auto_exp = camera_settings.get("auto_exposure")
    if auto_exp is None:
        raise PreflightError("Camera readback missing required 'auto_exposure' field")
    if int(auto_exp) != _V4L2_MANUAL_EXPOSURE:
        raise PreflightError(f"Camera auto_exposure is not manual (auto_exposure={auto_exp})")
    exposure = camera_settings.get("exposure")
    if exposure is None:
        raise PreflightError("Camera readback missing required 'exposure' field")
    if abs(float(exposure) - cfg.expected_exposure) > cfg.exposure_tol:
        raise PreflightError(f"Camera exposure mismatch: got {exposure}, expected {cfg.expected_exposure}")


def _check_camera_locks(camera_settings: Mapping[str, Any], cfg: PreflightConfig) -> None:
    """Verify manual focus and exposure locks actually stuck on the V4L2 device."""
    needs_cam = cfg.expected_focus is not None or cfg.expected_exposure is not None
    if needs_cam and not camera_settings:
        raise PreflightError("Camera readback is empty while focus/exposure locks are required")
    _check_focus_lock(camera_settings, cfg)
    _check_exposure_lock(camera_settings, cfg)


def _check_servo_status(status: tuple[MotorStatus, ...], cfg: PreflightConfig) -> None:
    """Verify every expected joint responded with a finite bus voltage above minimum."""
    present = {m.name for m in status}
    missing = [j for j in cfg.expected_joints if j not in present]
    if missing:
        raise PreflightError(f"Missing servo status for joint(s): {missing}")
    for m in status:
        if not math.isfinite(m.voltage_v):
            raise PreflightError(f"{m.name} voltage reading is non-finite ({m.voltage_v})")
        if m.voltage_v < cfg.min_voltage_v:
            raise PreflightError(f"{m.name} voltage {m.voltage_v:.2f} V below minimum {cfg.min_voltage_v:.2f} V")


def _check_servo_settings(settings: tuple[MotorSettings, ...], cfg: PreflightConfig) -> None:
    """Verify every expected joint's PID and torque-limit registers match calibration expectations."""
    if cfg.expected_p_gain is None and cfg.expected_max_torque_limit is None:
        return
    present = {s.name for s in settings}
    missing = [j for j in cfg.expected_joints if j not in present]
    if missing:
        raise PreflightError(f"Missing servo settings for joint(s): {missing}")
    for s in settings:
        if cfg.expected_p_gain is not None and s.p != cfg.expected_p_gain:
            raise PreflightError(f"{s.name} P_Coefficient mismatch: got {s.p}, expected {cfg.expected_p_gain}")
        if cfg.expected_max_torque_limit is not None and s.max_torque_limit != cfg.expected_max_torque_limit:
            raise PreflightError(
                f"{s.name} Max_Torque_Limit mismatch: got {s.max_torque_limit}, expected {cfg.expected_max_torque_limit}"
            )


def _check_servos(
    status: tuple[MotorStatus, ...],
    settings: tuple[MotorSettings, ...],
    cfg: PreflightConfig,
) -> None:
    """Verify all expected servos respond, bus voltage is in band, and registers match."""
    _check_servo_status(status, cfg)
    _check_servo_settings(settings, cfg)


def run_preflight_check(
    bus: JointBus | None,
    cfg: PreflightConfig,
    *,
    camera_settings: Mapping[str, Any] | None = None,
) -> PreflightReport:
    """Run fail-closed servo and V4L2 camera pre-flight health checks."""
    status: tuple[MotorStatus, ...] = ()
    settings: tuple[MotorSettings, ...] = ()
    if bus is not None:
        status = bus.read_status()
        settings = bus.read_settings()
        _check_servos(status, settings, cfg)
    cam_readback = dict(camera_settings or {})
    if camera_settings is not None:
        _check_camera_locks(cam_readback, cfg)
    return PreflightReport(
        ok=True,
        motor_status=status,
        motor_settings=settings,
        camera_settings=cam_readback,
    )
