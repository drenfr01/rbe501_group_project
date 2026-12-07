"""TDD tests for two-tier safe abort and physical gripper calibration."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rbe_501_so101.config import (
    GripperCalibrationConfig,
    GripperConfig,
    HardwareConfig,
    IKConfig,
    JointMappingEntry,
    PhysicalEnvironmentConfig,
    PinchIKConfig,
    SafetyConfig,
    SimConfig,
)
from rbe_501_so101.envs.grasp_model import build_grasp_model
from rbe_501_so101.kinematics.model_indices import ModelIndices
from rbe_501_so101.hardware.bus import FakeJointBus
from rbe_501_so101.hardware.clock import FakeClock
from rbe_501_so101.hardware.gripper_calibration import (
    GripperCalibration,
    GripperCalibrationRepository,
    GripperCalibrationSource,
    PassiveJawSample,
    PoweredGraspStep,
    PoweredSweepRunner,
    derive_gripper_calibration,
)
from rbe_501_so101.hardware.joint_mapping import JointMap
from rbe_501_so101.hardware.real_backend import LeRobotSo101Backend
from rbe_501_so101.safety.monitor import SafetyAbort, SafetyAbortSeverity, SafetyMonitor
from rbe_501_so101.hardware.types import MotorStatus
from rbe_501_so101.kinematics import PositionIKSolver
from rbe_501_so101.kinematics.pinch_ik import PinchIKSolver


def _phys_grasp_setup():
    """Build shifted physical grasp model, IK solver, and low grasp joint pose."""
    phys = PhysicalEnvironmentConfig()
    sim_cfg = phys.sim_config(parked_bodies=())
    grip_cfg = GripperConfig()
    obj_cfg = phys.object_config()
    model = build_grasp_model(sim_cfg, grip_cfg, obj_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    pinch_ik = PinchIKSolver(model, ids, PinchIKConfig(), np.asarray(grip_cfg.pinch_point_b(obj_cfg.side_m)))
    q_init = np.deg2rad((*sim_cfg.initial_deg[:-1], grip_cfg.open_deg))
    res = pinch_ik.solve(np.array([0.02, 0.0, phys.cube_rest_z_world_m]), q_init, top_down=True)
    assert res.converged()
    hw = HardwareConfig(
        joint_map=tuple(JointMappingEntry() for _ in range(5)),
        home_ramp_s=sim_cfg.control_dt,
        rest_ramp_s=sim_cfg.control_dt * 3,
        abort_retreat_ramp_s=sim_cfg.control_dt * 3,
    )
    return phys, sim_cfg, model, ids, hw, res.q


def test_safety_monitor_assigns_hard_and_soft_severities(raw_model) -> None:
    """Thermal/load faults are HARD; clearance and timing violations are SOFT."""
    sim_cfg = SimConfig()
    safety = SafetyMonitor.from_model(raw_model, sim_cfg, SafetyConfig())

    with pytest.raises(SafetyAbort) as temp_exc:
        safety.check_status((MotorStatus("elbow_flex", 70.0, 12.0, 0.2),))
    assert temp_exc.value.severity is SafetyAbortSeverity.HARD

    with pytest.raises(SafetyAbort) as load_exc:
        safety.check_status((MotorStatus("gripper", 35.0, 12.0, 0.92),))
    assert load_exc.value.severity is SafetyAbortSeverity.HARD

    with pytest.raises(SafetyAbort) as table_exc:
        safety.check_command(np.deg2rad((0.0, 90.0, 0.0, 0.0, 0.0, 40.0)))
    assert table_exc.value.severity is SafetyAbortSeverity.SOFT


def test_hard_abort_holds_position_with_torque_on_without_folding_to_rest() -> None:
    """Overload fault during step holds position instead of dragging arm across desk."""
    phys, sim_cfg, model, ids, hw, q_low = _phys_grasp_setup()
    safety_cfg = replace(phys.safety_config(manipulation=True), status_check_every_steps=1)
    safety = SafetyMonitor(model, ids, sim_cfg, safety_cfg)
    kin = PositionIKSolver(model, ids, sim_cfg, IKConfig())
    jmap = JointMap.from_model(model, sim_cfg, hw)
    start_lr = jmap.to_lerobot(q_low)
    start_deg = {k.removesuffix(".pos"): v for k, v in start_lr.items()}
    overloaded = tuple(
        MotorStatus(j, 35.0, 12.0, 0.95 if j == "gripper" else 0.1) for j in sim_cfg.joints
    )
    bus = FakeJointBus(sim_cfg.joints, start_deg=start_deg, status=overloaded)
    backend = LeRobotSo101Backend(
        bus, jmap, safety, kin, model, sim_cfg, hw, FakeClock(), home_deg=tuple(np.rad2deg(q_low))
    )
    backend.reset(np.random.default_rng(0))
    sent_before = len(bus.sent)

    with pytest.raises(SafetyAbort) as exc:
        backend.step()

    assert exc.value.severity is SafetyAbortSeverity.HARD
    assert bus.torque_log == [True]
    assert len(bus.sent) == sent_before + 1
    assert bus.sent[-1] == pytest.approx(start_lr)


def test_soft_abort_from_low_grasp_pose_lifts_vertically_before_folding_to_rest() -> None:
    """Soft abort near table raises TCP vertically before ramping to rest_deg."""
    phys, sim_cfg, model, ids, hw, q_low = _phys_grasp_setup()
    safety = SafetyMonitor(model, ids, sim_cfg, phys.safety_config(manipulation=True))
    kin = PositionIKSolver(model, ids, sim_cfg, IKConfig())
    jmap = JointMap.from_model(model, sim_cfg, hw)
    start_lr = jmap.to_lerobot(q_low)
    start_deg = {k.removesuffix(".pos"): v for k, v in start_lr.items()}
    bus = FakeJointBus(sim_cfg.joints, start_deg=start_deg)
    backend = LeRobotSo101Backend(
        bus, jmap, safety, kin, model, sim_cfg, hw, FakeClock(), home_deg=tuple(np.rad2deg(q_low))
    )
    backend.reset(np.random.default_rng(0))
    start_z = float(kin.forward(q_low)[2])
    sent_before = len(bus.sent)

    backend.close()

    shutdown_sent = bus.sent[sent_before:]
    assert len(shutdown_sent) == 6
    retreat_end_tcp = kin.forward(jmap.to_sim(shutdown_sent[2]))
    start_tcp = kin.forward(q_low)
    assert retreat_end_tcp[2] >= start_tcp[2] + 0.045
    assert np.linalg.norm(retreat_end_tcp[:2] - start_tcp[:2]) < 0.005
    assert shutdown_sent[-1] == pytest.approx(jmap.to_lerobot(np.deg2rad(hw.rest_deg)))
    assert bus.torque_log[-1] is False


def test_derive_gripper_calibration_picks_gentlest_firm_step_and_valid_window() -> None:
    """Derivation chooses lowest-load firm command and non-overlapping grasp window."""
    passive = (
        PassiveJawSample("empty_closed", 0.0, 2.0),
        PassiveJawSample("cube_touch", 25.4, 34.0),
        PassiveJawSample("open_40mm", 40.0, 56.0),
        PassiveJawSample("full_open", 65.0, 96.0),
    )
    powered = (
        PoweredGraspStep(34.0, 34.2, 0.08, 0.10, held_firmly=False),
        PoweredGraspStep(30.0, 33.4, 0.28, 0.34, held_firmly=True),
        PoweredGraspStep(26.0, 32.8, 0.45, 0.52, held_firmly=True),
    )
    cal = derive_gripper_calibration(
        robot_id="rbe501_follower",
        cube_width_mm=25.4,
        passive_samples=passive,
        powered_steps=powered,
        empty_at_grasp_cmd_pct=21.5,
        cfg=GripperCalibrationConfig(min_squeeze_pct=3.0),
    )

    assert cal.grasp_cmd_pct == pytest.approx(30.0)
    assert cal.held_cube_measured_pct == pytest.approx(33.4)
    assert cal.empty_at_grasp_cmd_pct == pytest.approx(21.5)
    assert cal.is_cube_grasped(33.4) is True
    assert cal.is_cube_grasped(21.5) is False
    assert cal.is_cube_grasped(cal.open_cmd_pct) is False
    assert cal.gap_mm_from_pct(34.0) == pytest.approx(25.4)
    assert cal.pct_from_gap_mm(25.4) == pytest.approx(34.0)


def test_derive_gripper_calibration_rejects_unsafe_or_overlapping_data() -> None:
    """Refuse calibration when no safe firm grasp exists or empty/cube windows overlap."""
    passive = (
        PassiveJawSample("empty_closed", 0.0, 2.0),
        PassiveJawSample("cube_touch", 25.4, 34.0),
        PassiveJawSample("full_open", 65.0, 96.0),
    )
    overloaded_only = (PoweredGraspStep(20.0, 32.0, 0.65, 0.72, held_firmly=True),)
    with pytest.raises(ValueError, match="firm"):
        derive_gripper_calibration("rbe501_follower", 25.4, passive, overloaded_only, 18.0)

    firm = (PoweredGraspStep(30.0, 33.4, 0.25, 0.30, held_firmly=True),)
    with pytest.raises(ValueError, match="separation"):
        derive_gripper_calibration("rbe501_follower", 25.4, passive, firm, 33.0)


def test_gripper_calibration_repository_round_trips(tmp_path: Path) -> None:
    """Repository conforms to protocol and round-trips GripperCalibration JSON."""
    passive = (
        PassiveJawSample("empty_closed", 0.0, 2.0),
        PassiveJawSample("cube_touch", 25.4, 34.0),
        PassiveJawSample("full_open", 65.0, 96.0),
    )
    powered = (PoweredGraspStep(30.0, 33.5, 0.25, 0.30, held_firmly=True),)
    cal = derive_gripper_calibration("rbe501_follower", 25.4, passive, powered, 20.0)

    repo = GripperCalibrationRepository(tmp_path / "gripper_calibration.json")
    assert isinstance(repo, GripperCalibrationSource)
    saved_path = repo.save(cal)
    assert saved_path.exists()
    reloaded = repo.load()
    assert isinstance(reloaded, GripperCalibration)
    assert reloaded == cal


def test_powered_sweep_runner_holds_arm_fixed_and_stops_on_high_load() -> None:
    """Powered sweep only moves gripper.pos and halts before exceeding safe load."""
    sim_cfg = SimConfig()
    start_deg = {
        "shoulder_pan": 5.0,
        "shoulder_lift": -30.0,
        "elbow_flex": 45.0,
        "wrist_flex": 10.0,
        "wrist_roll": 0.0,
        "gripper": 50.0,
    }
    high_load = tuple(
        MotorStatus(j, 32.0, 12.0, 0.65 if j == "gripper" else 0.05) for j in sim_cfg.joints
    )
    bus = FakeJointBus(sim_cfg.joints, start_deg=start_deg, status=high_load)
    runner = PoweredSweepRunner(bus, FakeClock(), GripperCalibrationConfig(hold_duration_s=0.2, hold_poll_s=0.1))

    steps = runner.sweep_inward(start_pct=34.0, floor_pct=20.0, confirm_firm=lambda step: False)

    assert len(steps) == 1
    assert steps[0].max_load_fraction == pytest.approx(0.65)
    for sent in bus.sent:
        for arm_joint in sim_cfg.arm_joints:
            assert sent[f"{arm_joint}.pos"] == pytest.approx(start_deg[arm_joint])


def test_powered_sweep_runner_ramps_gripper_under_max_relative_target() -> None:
    """Large gripper moves ramp incrementally so LeRobot max_relative_target never clips."""
    sim_cfg = SimConfig()
    start_deg = {
        "shoulder_pan": 5.0,
        "shoulder_lift": -30.0,
        "elbow_flex": 45.0,
        "wrist_flex": 10.0,
        "wrist_roll": 0.0,
        "gripper": 96.86,
    }
    bus = FakeJointBus(sim_cfg.joints, start_deg=start_deg, max_relative_deg=10.0)
    runner = PoweredSweepRunner(bus, FakeClock(), GripperCalibrationConfig(hold_duration_s=0.2, hold_poll_s=0.1))

    measured = runner.command_gripper(29.34)

    assert measured == pytest.approx(29.34)
    assert len(bus.sent) > 1
    prev = start_deg["gripper"]
    for sent in bus.sent:
        assert abs(sent["gripper.pos"] - prev) <= 10.0 + 1e-9
        prev = sent["gripper.pos"]
        for arm_joint in sim_cfg.arm_joints:
            assert sent[f"{arm_joint}.pos"] == pytest.approx(start_deg[arm_joint])


def test_powered_sweep_runner_completes_ramp_even_with_slow_servo() -> None:
    """Slow physical gripper (~2.3%/tick) still reaches target without stalling on clamp."""
    sim_cfg = SimConfig()
    start_deg = {
        "shoulder_pan": 5.0,
        "shoulder_lift": -30.0,
        "elbow_flex": 45.0,
        "wrist_flex": 10.0,
        "wrist_roll": 0.0,
        "gripper": 81.85,
    }
    bus = FakeJointBus(sim_cfg.joints, start_deg=start_deg, max_relative_deg=10.0, max_step_deg=2.3)
    runner = PoweredSweepRunner(bus, FakeClock(), GripperCalibrationConfig(hold_duration_s=0.2, hold_poll_s=0.1))

    measured = runner.command_gripper(29.68)

    assert bus.sent[-1]["gripper.pos"] == pytest.approx(29.68)
    assert measured == pytest.approx(29.68, abs=0.5)


def test_sweep_inward_continues_past_first_firm_step_until_min_squeeze() -> None:
    """After firm tug at low squeeze, sweep steps deeper so empty-vs-cube separation is clean."""
    sim_cfg = SimConfig()
    start_deg = {j: 0.0 for j in sim_cfg.arm_joints} | {"gripper": 29.7}
    bus = FakeJointBus(sim_cfg.joints, start_deg=start_deg, max_relative_deg=10.0)
    cfg = GripperCalibrationConfig(hold_duration_s=0.1, hold_poll_s=0.1, min_squeeze_pct=4.0)
    runner = PoweredSweepRunner(bus, FakeClock(), cfg)

    # Simulate a rigid cube blocking the jaw near ~14% as command steps inward.
    def cube_blocked_send(goal: dict[str, float]) -> dict[str, float]:
        sent = FakeJointBus.send_positions(bus, goal)
        blocked = max(bus.positions["gripper.pos"], 13.5 + 0.12 * (sent["gripper.pos"] - 8.7))
        bus.positions["gripper.pos"] = blocked
        bus._target["gripper.pos"] = blocked
        return sent

    bus.send_positions = cube_blocked_send  # type: ignore[method-assign]
    tug_calls: list[float] = []

    def confirm(step: PoweredGraspStep) -> bool:
        tug_calls.append(step.cmd_pct)
        return step.cmd_pct <= 12.8

    steps = runner.sweep_inward(start_pct=14.7, floor_pct=0.0, confirm_firm=confirm)

    assert len(tug_calls) == 2  # only prompted at 14.7 (n) and 12.7 (y)
    assert steps[-1].cmd_pct == pytest.approx(8.7)
    assert steps[-1].measured_pct - steps[-1].cmd_pct >= 4.0
    cal = derive_gripper_calibration(
        robot_id="rbe501_follower",
        cube_width_mm=25.4,
        passive_samples=(
            PassiveJawSample("empty_closed", 0.0, 0.0),
            PassiveJawSample("cube_touch", 25.4, 14.7),
            PassiveJawSample("full_open", 100.0, 81.9),
        ),
        powered_steps=steps,
        empty_at_grasp_cmd_pct=9.3,
        cfg=cfg,
    )
    assert cal.grasp_cmd_pct == pytest.approx(8.7)
    assert cal.is_cube_grasped(cal.held_cube_measured_pct) is True
    assert cal.is_cube_grasped(9.3) is False


def test_prompt_passive_samples_reprompts_when_gap_is_not_increasing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage 1 rejects a full_open gap <= previous gap and re-prompts before continuing."""
    from scripts.sim2real.collect.calibrate_gripper import _prompt_passive_samples

    answers = iter(["", "", "66", "65", "110"])
    readings = iter([0.0, 14.34, 33.56, 96.86])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    samples = _prompt_passive_samples(
        read_fn=lambda: next(readings),
        cube_mm=25.4,
        cfg=GripperCalibrationConfig(passive_samples=1, passive_read_interval_s=0.0),
    )

    assert [s.gap_mm for s in samples] == [0.0, 25.4, 66.0, 110.0]
    assert [s.position_pct for s in samples] == pytest.approx([0.0, 14.34, 33.56, 96.86])


def test_calibrate_gripper_cli_sim_dry_run_writes_valid_json(tmp_path: Path) -> None:
    """CLI `--sim` dry run completes Stage 1 + Stage 2 and writes loadable JSON."""
    from scripts.sim2real.collect.calibrate_gripper import main as cal_main

    out = tmp_path / "gripper_calibration.json"
    cal_main(["--sim", "--out", str(out)])
    loaded = GripperCalibrationRepository(out).load()
    assert loaded.robot_id == "sim"
    assert loaded.is_cube_grasped(loaded.held_cube_measured_pct) is True
    assert loaded.is_cube_grasped(loaded.empty_at_grasp_cmd_pct) is False
