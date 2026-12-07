"""TDD tests for Step 4 hardware config, GraspHardwareBackend gripper control, and staggered status."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from rbe_501_so101.config import (
    AnomalyThresholdsConfig,
    HardwareConfig,
    IKConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    SafetyConfig,
    SimConfig,
)
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.hardware.bus import FakeJointBus, LeRobotJointBus
from rbe_501_so101.hardware.clock import FakeClock
from rbe_501_so101.hardware.joint_mapping import JointMap, pos_key
from rbe_501_so101.hardware.protocols import GraspHardwareBackend
from rbe_501_so101.hardware.real_backend import LeRobotSo101Backend
from rbe_501_so101.safety.monitor import SafetyMonitor
from rbe_501_so101.kinematics import PositionIKSolver


def _make_backend(
    bus: FakeJointBus | None = None,
    clock: FakeClock | None = None,
    hw: HardwareConfig = HardwareConfig(),
) -> tuple[LeRobotSo101Backend, FakeJointBus, FakeClock, JointMap]:
    """Build a `LeRobotSo101Backend` over a `FakeJointBus` at the shifted physical desk height."""
    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    jmap = JointMap.from_model(model, sim_cfg, hw)
    safety = SafetyMonitor(model, ids, sim_cfg, env_cfg.safety_config(manipulation=True))
    fk = PositionIKSolver(model, ids, sim_cfg, IKConfig())
    bus_inst = bus or FakeJointBus(
        sim_cfg.joints,
        start_deg={k.removesuffix(".pos"): v for k, v in jmap.to_lerobot(np.deg2rad(sim_cfg.initial_deg)).items()},
        limits={**{j: (-120.0, 120.0) for j in sim_cfg.arm_joints}, sim_cfg.gripper_joint: (0.0, 100.0)},
    )
    clk = clock or FakeClock()
    backend = LeRobotSo101Backend(bus_inst, jmap, safety, fk, model, sim_cfg, hw, clk)
    return backend, bus_inst, clk, jmap


def test_physical_pick_place_config_validation() -> None:
    """Reject non-positive heights, rates, or invalid workspace radial bounds."""
    cfg = PhysicalPickPlaceConfig()
    assert cfg.radial_min_m < cfg.radial_max_m
    assert cfg.guard_window_m > 0.0
    assert cfg.relax_steps >= 1
    with pytest.raises(ValueError):
        PhysicalPickPlaceConfig(radial_min_m=0.25, radial_max_m=0.20)
    with pytest.raises(ValueError):
        PhysicalPickPlaceConfig(hover_height_m=-0.01)
    with pytest.raises(ValueError):
        AnomalyThresholdsConfig(encoder_jump_deg=0.0)


def test_real_backend_satisfies_grasp_hardware_protocol_and_clips_gripper() -> None:
    """`LeRobotSo101Backend` implements `GraspHardwareBackend` and bounds gripper deltas safely."""
    backend, bus, _, jmap = _make_backend()
    assert isinstance(backend, GraspHardwareBackend)

    state = backend.reset(np.random.default_rng(0))
    low_rad, high_rad = backend.gripper_limits_rad()
    assert low_rad < high_rad

    # Apply a huge closing delta; command must clip to lower gripper limit and respect rate cap.
    backend.apply_gripper_delta(-10.0)
    stepped = backend.step()
    assert stepped.q_cmd[-1] >= low_rad - 1e-9
    assert abs(stepped.q_cmd[-1] - state.q_cmd[-1]) <= backend.max_gripper_step_rad + 1e-9

    # Percent <-> rad conversion round-trips cleanly.
    pct = 42.5
    rad = backend.gripper_rad_from_pct(pct)
    assert math.isclose(backend.gripper_pct_from_rad(rad), pct, abs_tol=1e-6)
    assert math.isclose(rad, jmap.to_sim({**jmap.to_lerobot(stepped.qpos), pos_key("gripper"): pct})[-1], abs_tol=1e-6)


def test_set_gripper_rad_respects_per_step_rate_limit() -> None:
    """`set_gripper_rad` advances smoothly toward the target without jumping past `max_gripper_step_rad`."""
    backend, _, _, _ = _make_backend()
    state = backend.reset(np.random.default_rng(0))
    target = backend.gripper_rad_from_pct(5.0)
    backend.set_gripper_rad(target)
    next_state = backend.step()
    step_taken = abs(next_state.q_cmd[-1] - state.q_cmd[-1])
    assert step_taken <= backend.max_gripper_step_rad + 1e-9
    assert next_state.q_cmd[-1] < state.q_cmd[-1]


def test_real_backend_records_loop_dt_and_latest_status() -> None:
    """Each control step records loop duration and caches the latest polled motor status."""
    backend, _, _, _ = _make_backend()
    backend.reset(np.random.default_rng(0))
    assert backend.latest_status() == ()
    for _ in range(SafetyConfig().status_check_every_steps):
        backend.step()
    assert backend.last_loop_dt_s >= 0.0
    assert len(backend.latest_status()) == 6


def test_real_backend_ramp_to_moves_smoothly_and_returns_state() -> None:
    """`ramp_to` smoothly transitions to a safe posture (e.g. observation pose) and returns `RobotState`."""
    backend, _, _, _ = _make_backend()
    backend.reset(np.random.default_rng(0))
    goal = np.deg2rad((-30.0, -30.0, 50.0, 15.0, 0.0, 45.0))
    state = backend.ramp_to(goal, duration_s=0.33)
    assert np.allclose(state.q_cmd, goal, atol=1e-4)
    assert np.allclose(state.qpos, goal, atol=1e-3)


def test_lerobot_joint_bus_staggered_status_reads_one_register_per_tick() -> None:
    """With `stagger_status_reads=True`, after initial snapshot each `read_status` issues 1 register read."""

    class _StubBus:
        motors = ["shoulder_pan", "gripper"]

        def __init__(self) -> None:
            self.calls: list[str] = []
            self.values = {
                "Present_Temperature": {"shoulder_pan": 32.0, "gripper": 34.0},
                "Present_Voltage": {"shoulder_pan": 120.0, "gripper": 119.0},
                "Present_Load": {"shoulder_pan": 150.0, "gripper": -250.0},
            }

        def sync_read(self, register: str, normalize: bool = True) -> dict[str, float]:
            self.calls.append(register)
            return dict(self.values[register])

    class _StubFollower:
        def __init__(self) -> None:
            self.bus = _StubBus()

    follower = _StubFollower()
    bus = LeRobotJointBus(follower, degrees_per_count=360.0 / 4095, stagger_status_reads=True)  # type: ignore[arg-type]

    # First read initializes all 3 registers.
    s0 = bus.read_status()
    assert len(follower.bus.calls) == 3
    assert math.isclose(s0[1].load_fraction, 0.25, abs_tol=1e-6)
    assert math.isclose(s0[0].voltage_v, 12.0, abs_tol=1e-6)

    # Subsequent reads issue only 1 register per call in round-robin order (Load -> Voltage -> Temp).
    follower.bus.calls.clear()
    follower.bus.values["Present_Load"]["gripper"] = -400.0
    s1 = bus.read_status()
    assert follower.bus.calls == ["Present_Load"]
    assert math.isclose(s1[1].load_fraction, 0.40, abs_tol=1e-6)
    assert math.isclose(s1[0].temperature_c, 32.0, abs_tol=1e-6)

    follower.bus.calls.clear()
    follower.bus.values["Present_Voltage"]["shoulder_pan"] = 115.0
    s2 = bus.read_status()
    assert follower.bus.calls == ["Present_Voltage"]
    assert math.isclose(s2[0].voltage_v, 11.5, abs_tol=1e-6)

    follower.bus.calls.clear()
    follower.bus.values["Present_Temperature"]["gripper"] = 41.0
    s3 = bus.read_status()
    assert follower.bus.calls == ["Present_Temperature"]
    assert math.isclose(s3[1].temperature_c, 41.0, abs_tol=1e-6)
