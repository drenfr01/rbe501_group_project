"""TDD tests for PR 4: unified control loop, safety shield, nominal isolation, and backend parity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rbe_501_so101.app.wiring import build_physical_planner
from rbe_501_so101.config import (
    HardwareConfig,
    IKConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceDynamicsConfig,
    RealPickPlaceRLConfig,
)
from rbe_501_so101.control.guards import GuardedLoweringController, LoweringStatus, PhysicalGraspGuard
from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder
from rbe_501_so101.control.residual_tracker import (
    ARM_DOF,
    ResidualSegmentTracker,
)
from rbe_501_so101.core.protocols import ResidualShield, SegmentTracker
from rbe_501_so101.core.types import JointLimits, RobotState, SafetyAbort, SafetyAbortSeverity
from rbe_501_so101.envs.pick_place_real_env import SO101PickPlaceRealEnv
from rbe_501_so101.envs.real_pick_place_backend import RealisticPickPlaceBackend
from rbe_501_so101.hardware.bus import FakeJointBus
from rbe_501_so101.hardware.clock import FakeClock
from rbe_501_so101.hardware.gripper_calibration import (
    PassiveJawSample,
    PoweredGraspStep,
    derive_gripper_calibration,
)
from rbe_501_so101.hardware.joint_mapping import JointMap
from rbe_501_so101.hardware.pick_place_runner import PhysicalPickPlaceRunner
from rbe_501_so101.hardware.real_backend import LeRobotSo101Backend
from rbe_501_so101.kinematics import PositionIKSolver
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import SceneEstimate
from rbe_501_so101.perception.stationary_capture import StationaryCaptureConfig, StationarySceneCapturer
from rbe_501_so101.safety.anomalies import AnomalySeverity, RuntimeAnomalyDetector
from rbe_501_so101.safety.monitor import SafetyMonitor
from rbe_501_so101.safety.shield import ResidualSafetyShield


class _ThresholdSafety:
    """Stub `SafetyChecker` rejecting any pose where `q[1] > max_q1`."""

    def __init__(self, max_q1: float) -> None:
        self._max_q1 = max_q1

    def lowest_point_z(self, q: np.ndarray) -> float:
        return 0.5

    def geom_clearance_m(self, q: np.ndarray) -> float:
        return self._max_q1 - float(q[1])

    def clearance_margin(self, q: np.ndarray) -> float:
        return self._max_q1 - float(q[1])

    def check_command(self, q: np.ndarray) -> None:
        if float(q[1]) > self._max_q1:
            raise SafetyAbort("stub clearance violation")

    def check_status(self, status) -> None:
        pass

    def record_timing(self, overran: bool) -> None:
        pass


class _FixedActionPolicy:
    """Deterministic `ResidualPolicy` returning a fixed normalized 5D action."""

    def __init__(self, action: np.ndarray) -> None:
        self._action = np.asarray(action, dtype=np.float32)

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray) -> np.ndarray:
        return self._action.copy()


class _TriggerableAbortToken:
    """Cooperative abort token that trips after `trip_after` checks."""

    def __init__(self, trip_after: int = 1) -> None:
        self.trip_after = trip_after
        self.checks = 0

    def check(self) -> None:
        self.checks += 1
        if self.checks >= self.trip_after:
            raise SafetyAbort("cooperative test abort", severity=SafetyAbortSeverity.SOFT)


def _sample_gripper_cal():
    passive = (
        PassiveJawSample("empty_closed", 0.0, 4.0),
        PassiveJawSample("cube_touch", 25.4, 38.0),
        PassiveJawSample("open_mid", 40.0, 62.0),
        PassiveJawSample("full_open", 55.0, 95.0),
    )
    powered = (PoweredGraspStep(30.0, 35.0, 0.30, 0.38, held_firmly=True),)
    return derive_gripper_calibration("test_arm", 25.4, passive, powered, empty_at_grasp_cmd_pct=27.0)


def test_residual_safety_shield_protocol_and_binary_search() -> None:
    """`ResidualSafetyShield` passes safe residuals unchanged and binary-searches unsafe ones."""
    safety = _ThresholdSafety(max_q1=0.01)
    limits = JointLimits(lower=np.full(ARM_DOF, -1.0), upper=np.full(ARM_DOF, 1.0))
    shield = ResidualSafetyShield(safety, joint_limits=limits)
    assert isinstance(shield, ResidualShield)

    q_ff = np.zeros(6, dtype=float)
    q_cmd = np.zeros(6, dtype=float)
    safe_res, alpha_safe = shield.project(q_ff, q_cmd, np.array([0.0, 0.005, 0.0, 0.0, 0.0]), arm_rate_rad=0.05)
    assert alpha_safe == 1.0
    np.testing.assert_allclose(safe_res, [0.0, 0.005, 0.0, 0.0, 0.0])

    # Unsafe residual pushes q[1] to 0.04 > 0.01 -> projected alpha must be in (0, 0.5] and safe.
    proj_res, alpha_proj = shield.project(q_ff, q_cmd, np.array([0.0, 0.04, 0.0, 0.0, 0.0]), arm_rate_rad=0.05)
    assert 0.0 < alpha_proj < 0.5
    cand = q_cmd.copy()
    cand[:ARM_DOF] += np.clip(q_ff[:ARM_DOF] + proj_res - q_cmd[:ARM_DOF], -0.05, 0.05)
    safety.check_command(cand)

    # Residual violating joint limits is also projected back inside limits.
    near_lim_ff = np.array([0.995, 0.0, 0.0, 0.0, 0.0, 0.0])
    near_lim_cmd = near_lim_ff.copy()
    lim_res, lim_alpha = shield.project(near_lim_ff, near_lim_cmd, np.array([0.05, 0.0, 0.0, 0.0, 0.0]), arm_rate_rad=0.05)
    assert lim_alpha < 1.0
    assert near_lim_cmd[0] + lim_res[0] <= limits.upper[0] + 1e-12


def test_residual_segment_tracker_protocol_and_step_equivalence() -> None:
    """`ResidualSegmentTracker` satisfies `SegmentTracker` and matches direct-action vs policy calls."""
    env_cfg = PhysicalEnvironmentConfig()
    pp_cfg = PhysicalPickPlaceConfig()
    planner = build_physical_planner(env_cfg, pp_cfg, calibration_path=None)
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    safety = SafetyMonitor(model, ids, sim_cfg, env_cfg.safety_config(manipulation=True))
    shield = ResidualSafetyShield(safety)

    t1 = ResidualSegmentTracker(
        pinch_fk=planner.pinch_forward,
        gravity_ff=planner.apply_gravity_ff,
        shield=shield,
        obs_builder=PickPlaceObsBuilder(history_len=6),
        arm_rate_rad=pp_cfg.arm_rate_rad,
        max_residual_rad=math.radians(8.0),
    )
    t2 = ResidualSegmentTracker(
        pinch_fk=planner.pinch_forward,
        gravity_ff=planner.apply_gravity_ff,
        shield=shield,
        obs_builder=PickPlaceObsBuilder(history_len=6),
        arm_rate_rad=pp_cfg.arm_rate_rad,
        max_residual_rad=math.radians(8.0),
    )
    assert isinstance(t1, SegmentTracker)

    q_obs = np.deg2rad(pp_cfg.observation_deg)
    state = RobotState(qpos=q_obs.copy(), qvel=np.zeros(6), q_cmd=q_obs.copy(), tcp_pos=planner.pinch_forward(q_obs))
    q_ref = q_obs.copy()
    q_ref[0] += 0.015
    policy = _FixedActionPolicy(np.array([0.4, -0.3, 0.2, -0.1, 0.05]))

    t1.reset(state.qpos, state.q_cmd, policy=policy)
    t2.reset(state.qpos, state.q_cmd)

    cmd_policy = t1.compute_step(
        state=state, q_ref=q_ref, phase="descend", phase_progress=0.2, is_grasped=False, policy=policy
    )
    obs = t2.build_observation(state=state, q_ref=q_ref, phase="descend", phase_progress=0.2, is_grasped=False)
    cmd_action = t2.compute_step_from_action(state=state, q_ref=q_ref, action=policy.predict(obs))

    np.testing.assert_array_equal(cmd_policy.delta_arm_rad, cmd_action.delta_arm_rad)
    np.testing.assert_array_equal(cmd_policy.applied_residual_rad, cmd_action.applied_residual_rad)
    assert cmd_policy.shield_alpha == cmd_action.shield_alpha


def test_bit_for_bit_action_equivalence_between_env_and_runner() -> None:
    """`SO101PickPlaceRealEnv` and `PhysicalPickPlaceRunner` produce bit-for-bit identical `delta_arm_rad`."""
    env_cfg = PhysicalEnvironmentConfig()
    pp_cfg = PhysicalPickPlaceConfig()
    rl_cfg = RealPickPlaceRLConfig(
        dynamics=RealPickPlaceDynamicsConfig(use_actuator_calibration=False).for_nominal()
    )
    env = SO101PickPlaceRealEnv(env_cfg=env_cfg, rl_cfg=rl_cfg, pp_cfg=pp_cfg)
    try:
        # Build runner sharing identical nominal planner/model/config (no actuator calibration file).
        sim_cfg = env_cfg.sim_config()
        model = load_sim_model(sim_cfg)
        ids = ModelIndices.from_model(model, sim_cfg)
        hw = HardwareConfig(home_ramp_s=0.1, settle_s=0.05, rest_ramp_s=0.1, limit_margin_rad=0.0)
        jmap = JointMap.from_model(model, sim_cfg, hw)
        safety = SafetyMonitor(model, ids, sim_cfg, env_cfg.safety_config(manipulation=True))
        fk = PositionIKSolver(model, ids, sim_cfg, IKConfig())
        bus = FakeJointBus(sim_cfg.joints)
        backend = LeRobotSo101Backend(bus, jmap, safety, fk, model, sim_cfg, hw, FakeClock(), home_deg=pp_cfg.observation_deg)
        planner = build_physical_planner(env_cfg, pp_cfg, calibration_path=None, joint_limits=env._backend.joint_limits())
        est = SceneEstimate(
            base_from_cube=Pose.euler_z(0.0, [0.20, -0.05, env_cfg.cube_rest_z_base_m]),
            base_from_destination=Pose.euler_z(0.0, [0.20, 0.05, env_cfg.cube_rest_z_base_m]),
            base_from_camera=Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
            cube_tag_ids=(1,),
            anchor_ids=(0, 6),
            timestamp_s=0.0,
        )

        class _StaticSource:
            def capture_estimate(self) -> SceneEstimate:
                return est

        capturer = StationarySceneCapturer(_StaticSource(), StationaryCaptureConfig(num_frames=1))
        policy = _FixedActionPolicy(np.array([0.35, -0.8, 0.5, -0.25, 0.15]))
        runner = PhysicalPickPlaceRunner(
            backend, capturer, planner, _sample_gripper_cal(), env_cfg, pp_cfg,
            residual_policy=policy, residual_rl_cfg=rl_cfg,
        )

        # Feed identical state, waypoint, and policy into both env._tracker and runner._tracker.
        env.reset(seed=11)
        assert env._state is not None
        q_ref = env._current_waypoint()
        state = RobotState(
            qpos=env._state.qpos.copy(),
            qvel=env._state.qvel.copy(),
            q_cmd=env._state.q_cmd.copy(),
            tcp_pos=env._state.tcp_pos.copy(),
        )
        env._tracker.reset(state.qpos, state.q_cmd)
        runner._tracker.reset(state.qpos, state.q_cmd, policy=policy)

        # Step through both normal and extreme (table-approaching) waypoints.
        for wp in (q_ref, np.array([0.0, 1.3, 0.0, 0.0, 0.0, env._open_rad])):
            obs_env = env._tracker.build_observation(
                state=state, q_ref=wp, phase="descend", phase_progress=0.3, is_grasped=False
            )
            cmd_env = env._tracker.compute_step_from_action(state=state, q_ref=wp, action=policy.predict(obs_env))
            cmd_run = runner._tracker.compute_step(
                state=state, q_ref=wp, phase="descend", phase_progress=0.3, is_grasped=False, policy=policy
            )
            np.testing.assert_array_equal(cmd_env.delta_arm_rad, cmd_run.delta_arm_rad)
            np.testing.assert_array_equal(cmd_env.applied_residual_rad, cmd_run.applied_residual_rad)
            assert cmd_env.shield_alpha == cmd_run.shield_alpha
    finally:
        env.close()


def test_env_safety_shield_uses_separate_nominal_model_not_jittered_backend() -> None:
    """`SO101PickPlaceRealEnv` shield must use an unjittered nominal `MjModel` (no table-jitter leak)."""
    rl_cfg = RealPickPlaceRLConfig(
        dynamics=RealPickPlaceDynamicsConfig(table_z_jitter_m=0.005, use_actuator_calibration=False)
    )
    env = SO101PickPlaceRealEnv(PhysicalEnvironmentConfig(), rl_cfg)
    try:
        obs, info = env.reset(seed=42)
        assert env._safety._model is not env._backend.model
        assert "mean_shield_alpha" in info

        q_test = env._state.qpos.copy()
        clr_before = env._safety.geom_clearance_m(q_test)
        # Mutate backend table height dramatically; nominal safety monitor clearance must not change!
        table_id = env._backend.model.geom(env._env_cfg.sim_config().table_top_geom).id
        env._backend.model.geom_pos[table_id, 2] += 0.05
        clr_after = env._safety.geom_clearance_m(q_test)
        assert clr_after == pytest.approx(clr_before, abs=1e-12)
    finally:
        env.close()


def test_realistic_backend_unified_set_gripper_rad_and_limits() -> None:
    """`RealisticPickPlaceBackend` supports 1-arg `set_gripper_rad(target_rad)` and `gripper_limits_rad()`."""
    backend = RealisticPickPlaceBackend(
        PhysicalEnvironmentConfig(),
        RealPickPlaceDynamicsConfig(use_actuator_calibration=False).for_nominal(),
    )
    try:
        state = backend.reset(np.random.default_rng(0))
        low, high = backend.gripper_limits_rad()
        assert low < high
        assert backend.max_gripper_step_rad > 0.0

        start_grip = float(state.q_cmd[-1])
        target = low
        backend.set_gripper_rad(target)
        after = backend.step()
        step_taken = abs(float(after.q_cmd[-1]) - start_grip)
        assert step_taken <= backend.max_gripper_step_rad + 1e-9
        assert step_taken > 0.0
    finally:
        backend.close()


def test_lerobot_backend_cooperative_abort_triggers_clean_shutdown() -> None:
    """`LeRobotSo101Backend` polls `AbortToken` in `step()`/`ramp_to()` and still completes rest ramp."""
    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    hw = HardwareConfig(home_ramp_s=0.05, settle_s=0.0, rest_ramp_s=0.05)
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    jmap = JointMap.from_model(model, sim_cfg, hw)
    safety = SafetyMonitor(model, ids, sim_cfg, env_cfg.safety_config(manipulation=True))
    fk = PositionIKSolver(model, ids, sim_cfg, IKConfig())
    bus = FakeJointBus(sim_cfg.joints)
    token = _TriggerableAbortToken(trip_after=100)  # allow reset ramp to finish
    backend = LeRobotSo101Backend(
        bus, jmap, safety, fk, model, sim_cfg, hw, FakeClock(), abort=token
    )
    backend.reset(np.random.default_rng(0))
    # Now trip immediately on next step()
    token.trip_after = token.checks + 1
    with pytest.raises(SafetyAbort, match="cooperative test abort"):
        backend.step()
    # Crucially, shutdown ramp to rest must finish and cut torque even though token is tripped!
    assert bus.torque_log[-1] is False


def test_guards_and_anomalies_in_layer2_packages() -> None:
    """`control/guards.py` and `safety/anomalies.py` expose canonical guards and anomaly detector."""
    cal = _sample_gripper_cal()
    guard = PhysicalGraspGuard(cal, PhysicalPickPlaceConfig(grasp_confirm_steps=2, slip_confirm_steps=2))
    assert not guard.update_confirm(cal.held_cube_measured_pct, 0.2)
    assert guard.update_confirm(cal.held_cube_measured_pct, 0.2)
    assert guard.check_retained(cal.held_cube_measured_pct)

    ctrl = GuardedLoweringController(target_rest_z_m=0.49, cfg=PhysicalPickPlaceConfig())
    dec = ctrl.step(0.51, 0.51, 0.01)
    assert dec.status is LoweringStatus.DESCENDING

    det = RuntimeAnomalyDetector(PhysicalPickPlaceConfig().anomalies, control_dt_s=0.033)
    events = det.observe(0, 0.0, "descend", 0, 10, np.zeros(6), np.zeros(6), np.zeros(6), 40.0, 40.0, 0.033, ())
    assert events == ()
    assert AnomalySeverity.SOFT_ABORT == "soft_abort"
