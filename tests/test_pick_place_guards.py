"""TDD tests for physical grasp guard, guarded lowering with zero-stress relax, and anomaly detector."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rbe_501_so101.config import PhysicalPickPlaceConfig
from rbe_501_so101.hardware.gripper_calibration import (
    GripperCalibration,
    PassiveJawSample,
    PoweredGraspStep,
    derive_gripper_calibration,
)
from rbe_501_so101.hardware.pick_place_guards import (
    AnomalySeverity,
    GuardedLoweringController,
    LoweringStatus,
    PhysicalGraspGuard,
    RuntimeAnomalyDetector,
)
from rbe_501_so101.hardware.types import MotorStatus


def _sample_gripper_cal() -> GripperCalibration:
    """Create a realistic calibrated gripper with clean empty-vs-cube separation."""
    passive = (
        PassiveJawSample("empty_closed", 0.0, 4.0),
        PassiveJawSample("cube_touch", 25.4, 38.0),
        PassiveJawSample("open_mid", 40.0, 62.0),
        PassiveJawSample("full_open", 55.0, 95.0),
    )
    powered = (
        PoweredGraspStep(34.0, 36.5, 0.20, 0.25, held_firmly=False),
        PoweredGraspStep(30.0, 35.0, 0.30, 0.38, held_firmly=True),
    )
    return derive_gripper_calibration("test_arm", 25.4, passive, powered, empty_at_grasp_cmd_pct=27.0)


def test_physical_grasp_guard_confirms_cube_and_rejects_empty_air() -> None:
    """Grasp guard requires `grasp_confirm_steps` inside held-cube window and flags empty air."""
    cal = _sample_gripper_cal()
    cfg = PhysicalPickPlaceConfig(grasp_confirm_steps=3, slip_confirm_steps=2)
    guard = PhysicalGraspGuard(cal, cfg, max_safe_load_fraction=0.60)

    # Empty air (27.0%) never confirms.
    for _ in range(5):
        assert not guard.update_confirm(measured_pct=27.0, gripper_load=0.10)

    # Held cube (35.0%) confirms on tick 3.
    assert not guard.update_confirm(35.0, 0.35)
    assert not guard.update_confirm(35.0, 0.35)
    assert guard.update_confirm(35.0, 0.35)

    # Mid-carry slip below jaw_cube_min_pct triggers loss after `slip_confirm_steps`.
    assert guard.check_retained(35.0)
    assert guard.check_retained(27.0)  # 1st miss: debounce
    assert not guard.check_retained(27.0)  # 2nd miss: slip confirmed


def test_guarded_lowering_ignores_midair_stall_and_relaxes_on_early_touchdown() -> None:
    """Mid-air stiction above the 8 mm guard window never triggers touchdown; inside window it relaxes."""
    cfg = PhysicalPickPlaceConfig(
        guard_window_m=0.008,
        lower_step_m=0.002,
        lower_floor_margin_m=0.002,
        touchdown_stall_z_m=0.0025,
        touchdown_stall_steps=3,
        touchdown_speed_rad_s=0.03,
        relax_steps=2,
    )
    z_rest = 0.49511
    ctrl = GuardedLoweringController(target_rest_z_m=z_rest, cfg=cfg)

    # 1) Above guard window (+15 mm): even with 5 mm Z stall and zero speed, keep descending!
    z_cmd = z_rest + 0.015
    for _ in range(4):
        dec = ctrl.step(z_cmd_m=z_cmd, z_actual_m=z_cmd + 0.005, max_arm_speed_rad_s=0.0)
        assert dec.status is LoweringStatus.DESCENDING
        z_cmd = dec.next_z_cmd_m

    # 2) Inside guard window (+4 mm cmd vs +7 mm high spot): sustained 3 mm Z stall triggers RELAXING.
    z_cmd = z_rest + 0.004
    z_surface = z_rest + 0.007  # high spot on desk holds actual Z 3 mm above z_cmd
    for _ in range(2):
        dec = ctrl.step(z_cmd_m=z_cmd, z_actual_m=z_surface, max_arm_speed_rad_s=0.01)
        assert dec.status is LoweringStatus.DESCENDING
        z_cmd = dec.next_z_cmd_m

    dec = ctrl.step(z_cmd_m=z_cmd, z_actual_m=z_surface, max_arm_speed_rad_s=0.01)
    assert dec.status is LoweringStatus.RELAXING
    assert dec.trigger_reason == "proprioceptive_z_stall"

    # Zero-stress relax runs for `relax_steps` ticks before authorizing RELEASE.
    dec2 = ctrl.step(z_cmd_m=z_surface, z_actual_m=z_surface, max_arm_speed_rad_s=0.0)
    assert dec2.status is LoweringStatus.READY_TO_RELEASE


def test_guarded_lowering_stops_at_calibrated_floor_and_relaxes() -> None:
    """When desk is flat/slightly low, lowering stops at `z_rest + floor_margin` without windup."""
    cfg = PhysicalPickPlaceConfig(
        guard_window_m=0.008,
        lower_step_m=0.002,
        lower_floor_margin_m=0.002,
        relax_steps=2,
    )
    z_rest = 0.49511
    floor_z = z_rest + cfg.lower_floor_margin_m
    ctrl = GuardedLoweringController(target_rest_z_m=z_rest, cfg=cfg)

    z_cmd = z_rest + 0.006
    statuses: list[LoweringStatus] = []
    for _ in range(10):
        dec = ctrl.step(z_cmd_m=z_cmd, z_actual_m=z_cmd, max_arm_speed_rad_s=0.0)
        statuses.append(dec.status)
        z_cmd = dec.next_z_cmd_m
        assert z_cmd >= floor_z - 1e-9
        if dec.status is LoweringStatus.READY_TO_RELEASE:
            break
    assert LoweringStatus.RELAXING in statuses
    assert statuses[-1] is LoweringStatus.READY_TO_RELEASE


def test_guarded_lowering_accounts_for_gravity_feedforward_z_offset() -> None:
    """Upward gravity feedforward (+10 mm) must not block guard window or floor touchdown."""
    cfg = PhysicalPickPlaceConfig(
        guard_window_m=0.008,
        lower_step_m=0.002,
        lower_floor_margin_m=0.002,
        relax_steps=2,
    )
    z_rest = 0.49511
    ff_shift = 0.010  # matches observed +10 mm gravity FF during downward motion with zero sag
    ctrl = GuardedLoweringController(target_rest_z_m=z_rest, cfg=cfg)

    z_cmd = z_rest + 0.006
    last = None
    for _ in range(15):
        z_eff = z_cmd + ff_shift
        last = ctrl.step(z_cmd_m=z_cmd, z_actual_m=z_eff, max_arm_speed_rad_s=0.0, z_eff_cmd_m=z_eff)
        z_cmd = last.next_z_cmd_m
        if last.status is LoweringStatus.READY_TO_RELEASE:
            break
    assert last is not None
    assert last.status is LoweringStatus.READY_TO_RELEASE
    assert last.trigger_reason == "calibrated_floor"


def test_anomaly_detector_flags_encoder_jump_cmd_spike_brownout_and_jitter() -> None:
    """Detector catches corrupt encoder jumps (SOFT_ABORT), command spikes, voltage drop, and loop jitter."""
    cfg = PhysicalPickPlaceConfig()
    det = RuntimeAnomalyDetector(cfg.anomalies, control_dt_s=0.033)
    q0 = np.zeros(6)
    nominal_status = tuple(MotorStatus(f"m{i}", 35.0, 5.4, 0.2) for i in range(6))

    # Baseline tick: clean on the SO-101's 5.4 V kit supply.
    events0 = det.observe(0, 0.0, "carry", 0, 100, q0, q0, np.zeros(6), 40.0, 40.0, 0.033, nominal_status)
    assert events0 == ()

    # Tick 1: sudden 15-deg encoder jump, 12-deg command jump, voltage drop to 4.6 V, 45 ms loop dt.
    q_jump = q0.copy()
    q_jump[0] = math.radians(15.0)
    cmd_jump = q0.copy()
    cmd_jump[1] = math.radians(12.0)
    brownout = tuple(MotorStatus(f"m{i}", 52.0, 4.6, 0.60) for i in range(6))
    events1 = det.observe(1, 0.033, "carry", 85, 100, q_jump, cmd_jump, np.zeros(6), 40.0, 40.0, 0.045, brownout)

    kinds = {e.kind for e in events1}
    assert "encoder_jump" in kinds
    assert "command_discontinuity" in kinds
    assert "pre_abort_voltage" in kinds
    assert "pre_abort_temperature" in kinds
    assert "pre_abort_load" in kinds
    assert "loop_jitter" in kinds
    assert "phase_near_timeout" in kinds
    assert any(e.severity is AnomalySeverity.SOFT_ABORT for e in events1)


def test_anomaly_detector_flags_sustained_stiction_stall_and_dither() -> None:
    """Detector catches prolonged stiction stall (> 0.5 s) and high-rate command dithering."""
    cfg = PhysicalPickPlaceConfig()
    det = RuntimeAnomalyDetector(cfg.anomalies, control_dt_s=0.033)
    q_actual = np.zeros(6)
    q_cmd = np.zeros(6)
    q_cmd[0] = math.radians(4.5)  # > 3 deg stall error

    found_stall = False
    for step in range(20):
        # Alternate tiny +-0.5 deg dither on joint 1 while joint 0 sits stalled.
        q_cmd_step = q_cmd.copy()
        q_cmd_step[1] = math.radians(0.5 if step % 2 == 0 else -0.5)
        events = det.observe(step, step * 0.033, "carry", step, 100, q_actual, q_cmd_step, np.zeros(6), 35.0, 35.0, 0.033, ())
        if any(e.kind == "sustained_stall" for e in events):
            found_stall = True
    assert found_stall

    # Check dither was also detected across the alternating steps.
    events_dither = det.observe(21, 21 * 0.033, "carry", 21, 100, q_actual, q_cmd, np.zeros(6), 35.0, 35.0, 0.033, ())
    assert any(e.kind == "command_dither" for e in events_dither)
