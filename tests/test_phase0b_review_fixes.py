"""TDD regression tests for Phase 0B PR review fixes (bugs, safety, parity, and simplifications)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from rbe_501_so101.app.wiring import _default_sim_scene_layout, _skill_config_from_pp, build_task_runner
from rbe_501_so101.config import PhysicalEnvironmentConfig, PhysicalPickPlaceConfig, RealPickPlaceDynamicsConfig
from rbe_501_so101.control.guards import GuardedLoweringController, PhysicalGraspGuard
from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder
from rbe_501_so101.control.residual_tracker import ResidualSegmentTracker
from rbe_501_so101.core.calibration_models import GripperCalibrationModel
from rbe_501_so101.core.config import (
    FeedforwardAndGraspConfig,
    SkillConfig,
    StationaryCaptureConfig,
)
from rbe_501_so101.core.enums import FailureCategory, LocalizationSource, LoweringStatus, ObsSchema
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.types import (
    CollisionScene,
    DetectedObject,
    JointLimits,
    LoweringDecision,
    MotorSettings,
    MotorStatus,
    ObjectSpec,
    PlacePlan,
    PlannedSegment,
    RecoverableSkillFailure,
    RobotState,
    RungMode,
    SceneObservation,
    TrackedObject,
    TrackingContext,
    WorldModel,
)
from rbe_501_so101.hardware.preflight import PreflightConfig, PreflightError, run_preflight_check
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.object_localizer import MultiColorCubeLocalizer, MultiObjectLocalizationContext
from rbe_501_so101.perception.stationary_capture import StationaryObservationCapturer
from rbe_501_so101.rl.policy_repo import TaskPolicyRepository
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.skills.recovery import RecoveryManager
from rbe_501_so101.tasks.stacking.config import StackingConfig, StackingRLConfig
from rbe_501_so101.tasks.stacking.env import SO101StackRealEnv
from rbe_501_so101.tasks.stacking.task import StackingTask


def _sample_cal() -> GripperCalibrationModel:
    return GripperCalibrationModel(
        robot_id="test",
        cube_width_mm=25.4,
        empty_closed_pct=0.2,
        cube_contact_pct=35.0,
        full_open_pct=90.0,
        open_cmd_pct=70.0,
        grasp_cmd_pct=20.0,
        held_cube_measured_pct=35.0,
        empty_at_grasp_cmd_pct=18.0,
        jaw_cube_min_pct=30.0,
        jaw_cube_max_pct=42.0,
        max_hold_load_fraction=0.5,
        passive_samples=(),
        powered_steps=(),
    )


class _TinyEnv(gym.Env[np.ndarray, np.ndarray]):
    def __init__(self, obs_dim: int = 139) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        return np.zeros((139,), dtype=np.float32), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        del action
        return np.zeros((139,), dtype=np.float32), 0.0, True, False, {}


def test_wiring_forwards_feedforward_grasp_and_policy_metadata(tmp_path: Path) -> None:
    """`_skill_config_from_pp` must forward `feedforward_grasp`; policy metadata sets planner jaw offset & FF scale."""
    env_cfg = PhysicalEnvironmentConfig()
    ff_cfg = FeedforwardAndGraspConfig(
        downward_gravity_ff_scale=0.35,
        ff_blend_steps=4,
        held_jaw_offset_m=0.003,
        release_timeout_max_z_err_m=0.004,
        jaw_open_verify_tol_rad=0.06,
    )
    pp_cfg = PhysicalPickPlaceConfig(feedforward_grasp=ff_cfg)
    skill_cfg = _skill_config_from_pp(env_cfg, pp_cfg, open_rad=0.785, grasp_rad=-0.175)
    assert skill_cfg.feedforward_grasp == ff_cfg

    # Save a checkpoint with nonzero held_jaw_offset_m and downward_ff_scale.
    run_dir = tmp_path / "policy_run"
    repo = TaskPolicyRepository(run_dir)
    vec_env = DummyVecEnv([lambda: _TinyEnv(139)])
    model = SAC("MlpPolicy", vec_env, learning_starts=1, buffer_size=32, batch_size=8, device="cpu")
    model.learn(total_timesteps=2)
    repo.save_checkpoint(model, None, tag="best")
    repo.save_metadata(
        task="stacking",
        obs_schema=ObsSchema.REAL_PICK_PLACE_V1,
        obs_dim=139,
        history_len=6,
        max_residual_rad=0.08,
        downward_ff_scale=0.4,
        held_jaw_offset_m=0.0035,
    )
    runner = build_task_runner("stacking", mode="sim", policy_dir=run_dir)
    try:
        assert runner.ctx.config.feedforward_grasp.downward_gravity_ff_scale == pytest.approx(0.4)
        assert runner.ctx.config.feedforward_grasp.held_jaw_offset_m == pytest.approx(0.0035)
        assert runner.ctx.planner.geometry.gripper.held_jaw_offset_m == pytest.approx(0.0035)  # type: ignore[attr-defined]
        assert runner.ctx.planner.safety.geometry.gripper.held_jaw_offset_m == pytest.approx(0.0035)  # type: ignore[attr-defined]
    finally:
        runner.close()


def test_stacking_env_jaw_budgets_and_blended_obs_parity() -> None:
    """`SO101StackRealEnv` derives open/close budgets from jaw travel and uses blended FF scale in `_current_obs`."""
    ff_cfg = FeedforwardAndGraspConfig(downward_gravity_ff_scale=0.25, ff_blend_steps=4, held_jaw_offset_m=0.003)
    pp_cfg = PhysicalPickPlaceConfig(feedforward_grasp=ff_cfg)
    env = SO101StackRealEnv(
        pp_cfg=pp_cfg,
        rl_cfg=StackingRLConfig(dynamics=RealPickPlaceDynamicsConfig(use_actuator_calibration=False).for_nominal()),
    )
    try:
        expected_travel = math.ceil(abs(env._open_rad - env._grasp_rad) / pp_cfg.gripper_rate_rad)
        assert env._open_steps >= expected_travel + pp_cfg.release_settle_steps
        assert env._close_steps >= expected_travel + pp_cfg.grasp_settle_steps
        env.reset(seed=0)
        # First step of descend blends FF from 1.0 -> 0.25 over 4 steps (tick 0 -> alpha=0.25 -> scale=0.8125).
        assert env._tracker.current_ff_scale == pytest.approx(1.0)
        env.step(np.zeros(5, dtype=np.float32))
        assert env._tracker.current_ff_scale == pytest.approx(0.8125)
    finally:
        env.close()


def test_residual_tracker_skips_policy_outside_active_phases() -> None:
    """Injected policy must NOT be queried during non-RL phases like `retreat` or `lower_approach`."""
    calls: list[str] = []

    class _CountingPolicy:
        def reset(self) -> None:
            return None

        def predict(self, obs: np.ndarray) -> np.ndarray:
            del obs
            calls.append("predict")
            return np.full(5, 0.5, dtype=np.float32)

    class _PassShield:
        def project(self, q_ff: np.ndarray, q_cmd: np.ndarray, res: np.ndarray, rate: float) -> tuple[np.ndarray, float]:
            del q_ff, q_cmd, rate
            return res, 1.0

    tracker = ResidualSegmentTracker(
        pinch_fk=lambda q, *, held=False: np.zeros(3, dtype=float),
        gravity_ff=lambda q, *, scale=1.0: np.asarray(q, dtype=float).copy(),
        shield=_PassShield(),
        obs_builder=PickPlaceObsBuilder(history_len=4),
        arm_rate_rad=0.05,
        max_residual_rad=0.1,
        policy=_CountingPolicy(),
    )
    state = RobotState(np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(3))
    cmd_retreat = tracker.compute_step(
        state=state, q_ref=np.zeros(6), phase="retreat", phase_progress=0.5, is_grasped=False
    )
    assert calls == []
    np.testing.assert_allclose(cmd_retreat.applied_residual_rad, 0.0)

    cmd_descend = tracker.compute_step(
        state=state, q_ref=np.zeros(6), phase="descend", phase_progress=0.5, is_grasped=False
    )
    assert len(calls) == 1
    assert np.all(cmd_descend.applied_residual_rad > 0.0)


def test_preflight_fails_closed_on_nan_voltage_missing_settings_and_camera_keys() -> None:
    """Pre-flight must reject NaN voltage, missing settings, missing camera readback, and auto exposure."""
    joints = ("shoulder_pan", "gripper")
    cfg = PreflightConfig(
        expected_joints=joints,
        min_voltage_v=4.8,
        expected_p_gain=24,
        expected_focus=50,
        expected_exposure=120.0,
    )

    class _Bus:
        def __init__(self, status: tuple[MotorStatus, ...], settings: tuple[MotorSettings, ...]) -> None:
            self._status = status
            self._settings = settings

        def read_positions(self) -> dict[str, float]:
            return {}

        def read_status(self) -> tuple[MotorStatus, ...]:
            return self._status

        def read_settings(self) -> tuple[MotorSettings, ...]:
            return self._settings

        def send_positions(self, goal: dict[str, float]) -> dict[str, float]:
            return goal

        def set_torque(self, enabled: bool) -> None:
            del enabled

        def limits_deg(self) -> dict[str, tuple[float, float]]:
            return {}

        def close(self) -> None:
            return None

    good_status = tuple(MotorStatus(j, 30.0, 12.0, 0.1) for j in joints)
    good_settings = tuple(MotorSettings(j, 24, 0, 32, 254, 254, 1000, 500, 80) for j in joints)
    good_cam = {"auto_focus": 0, "focus": 50, "auto_exposure": 1, "exposure": 120.0}

    # NaN voltage fails closed.
    nan_status = (MotorStatus("shoulder_pan", 30.0, float("nan"), 0.1), MotorStatus("gripper", 30.0, 12.0, 0.1))
    with pytest.raises(PreflightError, match="voltage|finite|NaN"):
        run_preflight_check(_Bus(nan_status, good_settings), cfg, camera_settings=good_cam)

    # Missing joint in settings fails closed.
    with pytest.raises(PreflightError, match="settings"):
        run_preflight_check(_Bus(good_status, (good_settings[0],)), cfg, camera_settings=good_cam)

    # Empty camera readback when focus/exposure expected fails closed.
    with pytest.raises(PreflightError, match="camera|focus|exposure"):
        run_preflight_check(_Bus(good_status, good_settings), cfg, camera_settings={})

    # Missing focus key fails closed.
    with pytest.raises(PreflightError, match="focus"):
        run_preflight_check(_Bus(good_status, good_settings), cfg, camera_settings={"auto_focus": 0, "auto_exposure": 1, "exposure": 120.0})

    # Auto exposure still enabled (V4L2 3 = aperture priority) fails closed.
    with pytest.raises(PreflightError, match="auto_exposure"):
        run_preflight_check(_Bus(good_status, good_settings), cfg, camera_settings={"auto_focus": 0, "focus": 50, "auto_exposure": 3, "exposure": 120.0})

    # Valid readback succeeds.
    assert run_preflight_check(_Bus(good_status, good_settings), cfg, camera_settings=good_cam).ok is True


def test_world_model_anonymous_held_id_and_bounded_nudge_fallback() -> None:
    """Anonymous detections sharing `held_object_id` must not be dropped; far unmatched detections must not teleport."""
    w0 = WorldModel(
        objects={
            "cube_0": TrackedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, -0.06, 0.495])), 0.0254),
            "cube_1": TrackedObject("cube_1", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.06, 0.495])), 0.0254),
        }
    ).mark_picked("cube_0")

    # Anonymous CV detector labels the remaining tabletop cube as "cube_0" (at cube_1's position!).
    anon_det = DetectedObject(
        "cube_0",
        FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.021, 0.061, 0.495])),
        0.0254,
        str(LocalizationSource.YOLO_SEG),
        0.95,
    )
    obs = SceneObservation((anon_det,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 2.0)
    w1 = w0.with_observation(obs)
    assert w1.get("cube_1").is_visible is True
    np.testing.assert_allclose(w1.get("cube_1").pose.position[:2], [0.021, 0.061], atol=1e-6)

    # Spurious detection 25 cm away while cube_1 is occluded must NOT teleport cube_1.
    far_ghost = DetectedObject(
        "spurious_9",
        FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.27, 0.06, 0.495])),
        0.0254,
        str(LocalizationSource.YOLO_SEG),
        0.7,
    )
    obs_far = SceneObservation((far_ghost,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 3.0)
    w2 = w1.with_observation(obs_far)
    assert w2.get("cube_1").is_visible is False
    np.testing.assert_allclose(w2.get("cube_1").pose.position[:2], [0.021, 0.061], atol=1e-6)


def test_stacking_task_preserves_failure_category_and_live_specs_have_hsv() -> None:
    """`StackingTask` must preserve `LOWER_TIMEOUT_HIGH` instead of overwriting with `TOWER_TOPPLE`; stacking specs have HSV."""
    from rbe_501_so101.tasks.skills.lowering import GuardedLoweringStrategy

    layout = _default_sim_scene_layout("stacking", PhysicalEnvironmentConfig())
    assert all(s.color_hsv is not None for s in layout.specs)

    # Inject a high lowering timeout into StackingTask and confirm failure_category is LOWER_TIMEOUT_HIGH.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_pr6_skills_sil_and_registry import (
        _FakeAbortToken,
        _FakeAnomaly,
        _FakeBackend,
        _FakeCollisionPort,
        _FakeGraspGuard,
        _FakePlanner,
        _FakeTracker,
        _SequenceObserver,
    )

    obs1 = SceneObservation(
        objects=(
            DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.495])), 0.0254, "sim", 1.0),
            DetectedObject("cube_1", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, -0.09, 0.495])), 0.0254, "sim", 1.0),
        ),
        zones={},
        base_from_camera=FramePose(FrameId.WORLD, Pose.identity()),
        anchor_ids=(0, 6),
        timestamp_s=1.0,
    )

    class _TimeoutHigh:
        def step(self, z_cmd_m: float, z_actual_m: float, max_arm_speed_rad_s: float, *, z_eff_cmd_m: float | None = None) -> LoweringDecision:
            del z_actual_m, max_arm_speed_rad_s, z_eff_cmd_m
            return LoweringDecision(LoweringStatus.TIMEOUT, z_cmd_m, "lower_timeout")

    class _HighPlanner(_FakePlanner):
        def pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray:
            del q, held
            return np.array([0.02, 0.0, 0.60], dtype=float)

    class _HoldGuard(_FakeGraspGuard):
        def is_holding(self, measured_pct: float) -> bool:
            del measured_pct
            return True

    ctx = SkillContext(
        backend=_FakeBackend(),
        planner=_HighPlanner(np.array([0.02, -0.09, 0.495]), np.array([0.02, 0.0, 0.52])),
        tracker=_FakeTracker(),
        grasp_guard=_HoldGuard(confirm=True),
        lowering_factory=lambda _z: _TimeoutHigh(),
        anomaly=_FakeAnomaly(),
        observer=_SequenceObserver([obs1]),
        collision_scene=_FakeCollisionPort(),
        abort=_FakeAbortToken(),
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=SkillConfig(close_steps=12, open_steps=12, settle_steps=1, hold_steps=1),
        lowering_strategy=GuardedLoweringStrategy(),
    )
    res = StackingTask(skills=SkillKit.default(), cfg=StackingConfig(cube_ids=("cube_0", "cube_1"), max_stack_height=2)).run(ctx)
    assert res.success is False
    assert res.failure_category is FailureCategory.LOWER_TIMEOUT_HIGH


def test_lowering_strategies_live_in_skills_and_detect_carry_slip() -> None:
    """`GuardedLoweringStrategy` and `TrajectoryLoweringStrategy` in `tasks.skills.lowering` abort with `CARRY_SLIP` on slip."""
    from rbe_501_so101.tasks.skills.lowering import GuardedLoweringStrategy, TrajectoryLoweringStrategy

    seg = PlannedSegment(
        "lower",
        tuple(np.zeros(6) for _ in range(3)),
        tuple(np.array([0.02, 0.0, 0.52 - 0.005 * i]) for i in range(3)),
        0.02,
    )
    plan = PlacePlan(
        target_world_m=np.array([0.02, 0.0, 0.50]),
        target_yaw_rad=0.0,
        carry_z_world_m=0.55,
        min_clearance_m=0.02,
        carry=seg,
        lower_approach=seg,
        lower_full=seg,
        retreat=seg,
        jaw_axis_dest=np.array([1.0, 0.0, 0.0]),
    )

    class _SlipGuard:
        def reset(self) -> None:
            return None

        def update_confirm(self, measured_pct: float, gripper_load: float) -> bool:
            del measured_pct, gripper_load
            return True

        def confirm_grasp(self, samples: Any) -> bool:
            del samples
            return True

        def check_retained(self, measured_pct: float) -> bool:
            del measured_pct
            return False

        def is_holding(self, measured_pct: float) -> bool:
            del measured_pct
            return False

    class _DescendOnly:
        def step(self, z_cmd_m: float, z_actual_m: float, max_arm_speed_rad_s: float, *, z_eff_cmd_m: float | None = None) -> LoweringDecision:
            del z_actual_m, max_arm_speed_rad_s, z_eff_cmd_m
            return LoweringDecision(LoweringStatus.DESCENDING, z_cmd_m - 0.002)

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_pr6_skills_sil_and_registry import (
        _FakeAbortToken,
        _FakeAnomaly,
        _FakeBackend,
        _FakeCollisionPort,
        _FakePlanner,
        _FakeTracker,
        _SequenceObserver,
    )

    for strat in (GuardedLoweringStrategy(), TrajectoryLoweringStrategy()):
        ctx = SkillContext(
            backend=_FakeBackend(),
            planner=_FakePlanner(np.array([0.02, 0.0, 0.495]), np.array([0.02, 0.0, 0.50])),
            tracker=_FakeTracker(),
            grasp_guard=_SlipGuard(),
            lowering_factory=lambda _z: _DescendOnly(),
            anomaly=_FakeAnomaly(),
            observer=_SequenceObserver([]),
            collision_scene=_FakeCollisionPort(),
            abort=_FakeAbortToken(),
            converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
            config=SkillConfig(lower_max_steps=5),
            lowering_strategy=strat,
        )
        with pytest.raises(RecoverableSkillFailure) as exc_info:
            strat.lower(
                ctx,
                plan,
                target_pose_world=Pose.euler_z(0.0, [0.02, 0.0, 0.50]),
                support_z_world_m=0.4873,
                context=TrackingContext(support_top_z_m=0.4873, target_level=1),
            )
        assert exc_info.value.category is FailureCategory.CARRY_SLIP


class _LowRecoveryBackend:
    """Minimal backend starting low with jaws closed to test vertical escape before park."""

    def __init__(self, grasp_rad: float) -> None:
        self._q = np.array([0.0, 0.2, 0.3, 0.1, 0.0, grasp_rad], dtype=float)
        self.ramp_goals: list[np.ndarray] = []

    @property
    def max_gripper_step_rad(self) -> float:
        return 0.5

    @property
    def last_loop_dt_s(self) -> float:
        return 1.0 / 30.0

    def reset(self, rng: np.random.Generator) -> RobotState:
        del rng
        return self._state()

    def apply_delta(self, d: np.ndarray) -> None:
        self._q[:5] += d

    def apply_gripper_delta(self, d: float) -> None:
        self._q[5] += d

    def set_gripper_rad(self, target_rad: float) -> None:
        self._q[5] = target_rad

    def step(self) -> RobotState:
        return self._state()

    def ramp_to(self, goal: np.ndarray, duration_s: float) -> RobotState:
        del duration_s
        self.ramp_goals.append(goal.copy())
        self._q = goal.copy()
        return self._state()

    def reset_control_clock(self) -> None:
        return None

    def joint_limits(self) -> JointLimits:
        return JointLimits(np.full(5, -3.0), np.full(5, 3.0))

    def gripper_limits_rad(self) -> tuple[float, float]:
        return (-0.5, 1.5)

    def gripper_pct_from_rad(self, angle_rad: float) -> float:
        del angle_rad
        return 35.0

    def gripper_rad_from_pct(self, percent: float) -> float:
        return percent / 100.0

    def latest_status(self) -> tuple[Any, ...]:
        return ()

    def close(self) -> None:
        return None

    def _state(self) -> RobotState:
        return RobotState(self._q.copy(), np.zeros(6), self._q.copy(), np.array([0.02, 0.0, 0.50]))


class _LiftRecordingPlanner:
    """Minimal planner recording Cartesian vertical escape Z targets."""

    def __init__(self) -> None:
        self.solve_z_targets: list[float] = []

    def pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray:
        del q, held
        return np.array([0.02, 0.0, 0.50], dtype=float)

    def tcp_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        del q
        return np.array([0.02, 0.0, 0.50], dtype=float), np.eye(3)

    def apply_gravity_ff(self, q: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
        del scale
        return q.copy()

    def solve_cartesian_q(
        self, xyz: np.ndarray, axis: np.ndarray, q_seed: np.ndarray, gripper_rad: float, *, held: bool = False
    ) -> np.ndarray:
        del axis, held
        self.solve_z_targets.append(float(xyz[2]))
        q = q_seed.copy()
        q[1] -= 0.15
        q[5] = gripper_rad
        return q


class _NoOpSafetyStub:
    """Minimal stub satisfying abort, anomaly, and collision port protocols for unit tests."""

    def __init__(self) -> None:
        self.records: list[Any] = []
        self.collision_scene = CollisionScene()

    def check(self) -> None:
        return None

    def reset_continuity(self) -> None:
        return None

    def record_step(self, step_input: Any) -> None:
        del step_input

    def set_collision_scene(self, scene: CollisionScene) -> None:
        self.collision_scene = scene


def test_recovery_manager_lifts_vertically_before_closed_park() -> None:
    """When holding low over the workspace, `RecoveryManager` performs a vertical escape lift before joint-space park."""
    cal = _sample_cal()
    cfg = SkillConfig(grasp_rad=-0.17, open_rad=0.78, table_z_world_m=0.48241, lift_height_m=0.05)
    backend = _LowRecoveryBackend(cfg.grasp_rad)
    planner = _LiftRecordingPlanner()
    noop = _NoOpSafetyStub()
    ctx = SkillContext(
        backend=backend,  # type: ignore[arg-type]
        planner=planner,  # type: ignore[arg-type]
        tracker=None,  # type: ignore[arg-type]
        grasp_guard=PhysicalGraspGuard(cal, cfg),
        lowering_factory=lambda z: GuardedLoweringController(z, cfg),
        anomaly=noop,  # type: ignore[arg-type]
        observer=None,  # type: ignore[arg-type]
        collision_scene=noop,  # type: ignore[arg-type]
        abort=noop,  # type: ignore[arg-type]
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=cfg,
        world=WorldModel(),
    )
    out = RecoveryManager().recover(ctx)
    assert out.parked_closed is True
    assert planner.solve_z_targets and planner.solve_z_targets[0] > 0.50
    assert len(backend.ramp_goals) >= 2
    assert backend.ramp_goals[0][5] == pytest.approx(cfg.grasp_rad)
    assert backend.ramp_goals[-1][5] == pytest.approx(cfg.grasp_rad)


def test_multi_color_localizer_uses_table_z_for_workspace_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """`MultiColorCubeLocalizer` must pass `ctx.table_z_world_m` (not elevated `base_z`) to `project_workspace_mask`."""
    seen_z: list[float] = []

    def _spy_mask(frame: Any, cam: Any, table_z: float, *args: Any, **kwargs: Any) -> np.ndarray:
        del cam, args, kwargs
        seen_z.append(float(table_z))
        return np.zeros(frame.image.shape[:2], dtype=np.uint8)

    import rbe_501_so101.perception.cube_cv as cube_cv

    monkeypatch.setattr(cube_cv, "project_workspace_mask", _spy_mask)
    frame = CameraFrame(np.zeros((100, 100, 3), dtype=np.uint8), 0.0, np.eye(3), np.zeros(5))
    spec = ObjectSpec("cube_2", side_m=0.0254, color_hsv=((90, 55, 45), (135, 255, 255)))
    ctx = MultiObjectLocalizationContext(
        frame=frame,
        world_from_camera=Pose.identity(),
        detections={},
        table_z_world_m=0.48241,
        object_specs=(spec,),
        max_stack_height=3,
    )
    MultiColorCubeLocalizer(pan_world_xy=np.array([-0.16, 0.0])).localize_all(ctx, frozenset({"cube_2"}))
    assert seen_z and all(z == pytest.approx(0.48241) for z in seen_z)


def test_zone_quorum_rejects_single_frame_ghost_and_real_latencies_recorded() -> None:
    """Sub-quorum 1-frame zone ghost is dropped; SIL trial records nonzero `capture_ms` and `plan_ms`."""
    z_pose = FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.08, 0.482]))
    cube = DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.495])), 0.0254, "sim", 1.0)
    frames = [
        SceneObservation((cube,), {"ghost_zone": z_pose}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 1.0),
        SceneObservation((cube,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 2.0),
        SceneObservation((cube,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 3.0),
    ]

    class _Src:
        i = 0

        def capture_observation(self, prior: WorldModel | None = None) -> SceneObservation:
            del prior
            f = frames[self.i]
            self.i += 1
            return f

    merged = StationaryObservationCapturer(_Src(), StationaryCaptureConfig(num_frames=3)).capture()
    assert "ghost_zone" not in merged.zones

    runner = build_task_runner("stacking", mode="sim", controller="classical")
    try:
        res = runner.run(rung=RungMode.HOVER)
    finally:
        runner.close()
    assert res.success is True
    lat = res.metrics["stage_latencies_ms"]
    assert lat["capture_ms"] > 0.0
    assert lat["plan_ms"] > 0.0
