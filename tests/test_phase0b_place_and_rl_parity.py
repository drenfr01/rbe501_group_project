"""TDD tests for Phase 0B Slice 0B-2: PlaceSkill/PickSkill parity, pure-detector lowering, RecoveryManager, X_site & ObsBuilders."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from rbe_501_so101.app.wiring import build_physical_planner
from rbe_501_so101.config import PhysicalEnvironmentConfig, PhysicalPickPlaceConfig
from rbe_501_so101.control.guards import GuardedLoweringController, LoweringStatus, PhysicalGraspGuard
from rbe_501_so101.core.calibration_models import GripperCalibrationModel
from rbe_501_so101.core.config import FeedforwardAndGraspConfig, SkillConfig
from rbe_501_so101.core.enums import FailureCategory, ObsSchema, SkillPhase
from rbe_501_so101.core.enums import LoweringStatus as CoreLoweringStatus
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.types import (
    CollisionScene,
    DetectedObject,
    JointLimits,
    LoweringDecision,
    ObjectStatus,
    ObsBuildInput,
    PickPlan,
    PlacePlan,
    PlannedSegment,
    PolicyMetadata,
    RecoverableSkillFailure,
    RobotState,
    TrackedObject,
    TrackingCommand,
    TrackingContext,
    WorldModel,
)
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.pick import PickSkill
from rbe_501_so101.tasks.skills.place import PlaceSkill


def _sample_gripper_cal() -> GripperCalibrationModel:
    return GripperCalibrationModel(
        robot_id="test_arm",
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


class _MiniAbort:
    def check(self) -> None:
        return None


class _MiniCollision:
    def __init__(self) -> None:
        self._scene = CollisionScene()

    @property
    def collision_scene(self) -> CollisionScene:
        return self._scene

    def set_collision_scene(self, scene: CollisionScene) -> None:
        self._scene = scene


class _MiniAnomaly:
    def __init__(self) -> None:
        self.records: list[Any] = []
        self.resets = 0

    def reset_continuity(self) -> None:
        self.resets += 1

    def record_step(self, step_input: Any) -> None:
        return None


class _MiniBackend:
    def __init__(self, *, stuck_jaw_rad: float | None = None, jaw_pct: float = 35.0) -> None:
        self._q = np.zeros(6, dtype=float)
        self._cmd = np.zeros(6, dtype=float)
        self._stuck_jaw_rad = stuck_jaw_rad
        self._jaw_pct = jaw_pct
        self.ramp_goals: list[np.ndarray] = []
        self.clock_resets = 0

    @property
    def max_gripper_step_rad(self) -> float:
        return 0.5

    @property
    def last_loop_dt_s(self) -> float:
        return 1.0 / 30.0

    def reset(self, rng: np.random.Generator) -> RobotState:
        return self._state()

    def apply_delta(self, delta_arm_rad: np.ndarray) -> None:
        self._cmd[:5] += np.asarray(delta_arm_rad, dtype=float)

    def apply_gripper_delta(self, delta_rad: float) -> None:
        self._cmd[5] += float(delta_rad)

    def set_gripper_rad(self, target_rad: float) -> None:
        self._cmd[5] = float(target_rad)

    def step(self) -> RobotState:
        self._q[:5] = self._cmd[:5].copy()
        self._q[5] = self._stuck_jaw_rad if self._stuck_jaw_rad is not None else self._cmd[5]
        return self._state()

    def ramp_to(self, goal_q_rad: np.ndarray, duration_s: float) -> RobotState:
        self.ramp_goals.append(np.asarray(goal_q_rad, dtype=float).copy())
        self._cmd = np.asarray(goal_q_rad, dtype=float).copy()
        self._q[:5] = self._cmd[:5].copy()
        self._q[5] = self._stuck_jaw_rad if self._stuck_jaw_rad is not None else self._cmd[5]
        return self._state()

    def reset_control_clock(self) -> None:
        self.clock_resets += 1

    def joint_limits(self) -> JointLimits:
        return JointLimits(np.full(5, -3.0), np.full(5, 3.0))

    def gripper_limits_rad(self) -> tuple[float, float]:
        return (-0.5, 1.5)

    def gripper_pct_from_rad(self, angle_rad: float) -> float:
        return self._jaw_pct

    def gripper_rad_from_pct(self, percent: float) -> float:
        return float(percent) / 100.0

    def latest_status(self) -> tuple[Any, ...]:
        return ()

    def close(self) -> None:
        return None

    def _state(self) -> RobotState:
        return RobotState(self._q.copy(), np.zeros(6), self._cmd.copy(), np.array([0.02, 0.0, 0.52]))


class _MiniTracker:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.contexts: list[TrackingContext | None] = []

    def reset(self, qpos: np.ndarray | None = None, q_cmd: np.ndarray | None = None) -> None:
        self.events.append("reset")

    def compute_step(
        self,
        *,
        state: RobotState,
        q_ref: np.ndarray,
        phase: str,
        phase_progress: float,
        is_grasped: bool,
        context: TrackingContext | None = None,
        policy: Any = None,
    ) -> TrackingCommand:
        self.events.append(phase)
        self.contexts.append(context)
        z = np.zeros(5, dtype=float)
        return TrackingCommand(delta_arm_rad=np.clip(q_ref[:5] - state.q_cmd[:5], -0.1, 0.1), raw_residual_rad=z, applied_residual_rad=z, shield_alpha=1.0)


class _MiniPlanner:
    def __init__(self, z_actual: float = 0.50, z_eff_offset: float = 0.01) -> None:
        self.z_actual = z_actual
        self.z_eff_offset = z_eff_offset
        self.ff_scales: list[float] = []
        self.held_calls: list[bool] = []

    def pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray:
        self.held_calls.append(held)
        base_z = self.z_actual + (self.z_eff_offset if q[0] > 0.5 else 0.0)
        return np.array([0.02, 0.0, base_z], dtype=float)

    def tcp_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([0.02, 0.0, self.z_actual]), np.eye(3)

    def apply_gravity_ff(self, q_ref: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
        self.ff_scales.append(scale)
        out = np.asarray(q_ref, dtype=float).copy()
        out[0] = 1.0 if scale > 0.0 else 0.0
        return out

    def solve_cartesian_q(
        self,
        xyz_world: np.ndarray,
        jaw_axis_world: np.ndarray,
        q_seed: np.ndarray,
        gripper_rad: float,
        *,
        held: bool = False,
    ) -> np.ndarray:
        self.held_calls.append(held)
        q = q_seed.copy()
        q[5] = gripper_rad
        return q

    def plan_hover_world(self, *args: Any, **kwargs: Any) -> PlannedSegment:
        raise NotImplementedError

    def plan_pick(self, *args: Any, **kwargs: Any) -> PickPlan:
        raise NotImplementedError

    def plan_place(self, *args: Any, **kwargs: Any) -> PlacePlan:
        raise NotImplementedError

    def plan_transfer(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def _dummy_place_plan(target_z: float = 0.495) -> PlacePlan:
    seg = PlannedSegment(
        phase="seg",
        waypoints_q=tuple(np.zeros(6) for _ in range(2)),
        waypoints_xyz=(np.array([0.02, 0.0, target_z + 0.02]), np.array([0.02, 0.0, target_z + 0.01])),
        min_clearance_m=0.02,
    )
    return PlacePlan(
        target_world_m=np.array([0.02, 0.0, target_z]),
        target_yaw_rad=0.0,
        carry_z_world_m=target_z + 0.05,
        min_clearance_m=0.02,
        carry=seg,
        lower_approach=seg,
        lower_full=seg,
        retreat=seg,
        jaw_axis_dest=np.array([1.0, 0.0, 0.0]),
    )


def _dummy_pick_plan() -> PickPlan:
    seg = PlannedSegment(
        phase="seg",
        waypoints_q=tuple(np.zeros(6) for _ in range(2)),
        waypoints_xyz=(np.array([0.02, 0.0, 0.54]), np.array([0.02, 0.0, 0.50])),
        min_clearance_m=0.02,
    )
    return PickPlan(
        object_id="cube_0",
        cube_world_m=np.array([0.02, 0.0, 0.50]),
        cube_yaw_rad=0.0,
        wrist_roll_branch_offset_rad=0.0,
        min_clearance_m=0.02,
        hover=seg,
        descend=seg,
        lift=seg,
        jaw_axis_world=np.array([1.0, 0.0, 0.0]),
    )


def test_guarded_lowering_controller_is_pure_touchdown_detector() -> None:
    """GuardedLoweringController emits READY_TO_RELEASE immediately on touchdown without internal RELAXING state."""
    cfg = SkillConfig(
        guard_window_m=0.008,
        lower_floor_margin_m=0.002,
        lower_step_m=0.002,
        touchdown_stall_z_m=0.0025,
        touchdown_stall_steps=2,
        touchdown_speed_rad_s=0.03,
        relax_steps=5,
        lower_max_steps=10,
    )
    ctrl = GuardedLoweringController(target_rest_z_m=0.50, cfg=cfg)
    d1 = ctrl.step(0.504, 0.507, 0.0)
    assert d1.status is LoweringStatus.DESCENDING
    d2 = ctrl.step(0.504, 0.507, 0.0)
    assert d2.status is LoweringStatus.READY_TO_RELEASE
    assert d2.trigger_reason == "proprioceptive_z_stall"


def test_guarded_lowering_strategy_passes_tick0_z_eff_and_enforces_timeout_band() -> None:
    """GuardedLoweringStrategy computes tick-0 z_eff_cmd_m with held=True and rejects high TIMEOUT without opening."""
    from rbe_501_so101.control.lowering_strategies import GuardedLoweringStrategy

    captured_z_eff: list[float | None] = []

    class _RecordingDetector:
        def step(
            self,
            z_cmd_m: float,
            z_actual_m: float,
            max_arm_speed_rad_s: float,
            *,
            z_eff_cmd_m: float | None = None,
        ) -> LoweringDecision:
            captured_z_eff.append(z_eff_cmd_m)
            return LoweringDecision(CoreLoweringStatus.READY_TO_RELEASE, z_actual_m, "calibrated_floor")

    planner = _MiniPlanner(z_actual=0.50, z_eff_offset=0.011)
    ctx = SkillContext(
        backend=_MiniBackend(),  # type: ignore[arg-type]
        planner=planner,  # type: ignore[arg-type]
        tracker=_MiniTracker(),  # type: ignore[arg-type]
        grasp_guard=PhysicalGraspGuard(_sample_gripper_cal(), SkillConfig()),
        lowering_factory=lambda _z: _RecordingDetector(),
        anomaly=_MiniAnomaly(),  # type: ignore[arg-type]
        observer=None,  # type: ignore[arg-type]
        collision_scene=_MiniCollision(),  # type: ignore[arg-type]
        abort=_MiniAbort(),  # type: ignore[arg-type]
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=SkillConfig(feedforward_grasp=FeedforwardAndGraspConfig(downward_gravity_ff_scale=0.35)),
    )
    reason = GuardedLoweringStrategy().lower(
        ctx,
        _dummy_place_plan(0.50),
        target_pose_world=Pose.euler_z(0.0, [0.02, 0.0, 0.50]),
        support_z_world_m=0.50 - 0.0127,
        context=TrackingContext(support_top_z_m=0.50 - 0.0127, target_level=0),
    )
    assert reason == "calibrated_floor"
    assert captured_z_eff[0] == pytest.approx(0.511)
    assert 0.35 in planner.ff_scales
    assert True in planner.held_calls

    # Now test high TIMEOUT -> raises LOWER_TIMEOUT_HIGH without opening jaw or marking placed.
    class _TimeoutDetector:
        def step(self, z_cmd_m: float, z_actual_m: float, max_arm_speed_rad_s: float, *, z_eff_cmd_m: float | None = None) -> LoweringDecision:
            return LoweringDecision(CoreLoweringStatus.TIMEOUT, z_cmd_m, "lower_timeout")

    backend = _MiniBackend(jaw_pct=35.0)
    world = WorldModel(
        objects={
            "cube_0": TrackedObject(
                "cube_0",
                FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.50])),
                0.0254,
                status=ObjectStatus.IN_HAND,
            )
        },
        held_object_id="cube_0",
    )
    ctx_to = SkillContext(
        backend=backend,  # type: ignore[arg-type]
        planner=_MiniPlanner(z_actual=0.52),  # type: ignore[arg-type]  # 20 mm above rest_z=0.50!
        tracker=_MiniTracker(),  # type: ignore[arg-type]
        grasp_guard=PhysicalGraspGuard(_sample_gripper_cal(), SkillConfig()),
        lowering_factory=lambda _z: _TimeoutDetector(),
        anomaly=_MiniAnomaly(),  # type: ignore[arg-type]
        observer=None,  # type: ignore[arg-type]
        collision_scene=_MiniCollision(),  # type: ignore[arg-type]
        abort=_MiniAbort(),  # type: ignore[arg-type]
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=SkillConfig(relax_steps=3, feedforward_grasp=FeedforwardAndGraspConfig(release_timeout_max_z_err_m=0.006)),
        world=world,
        lowering_strategy=GuardedLoweringStrategy(),
    )
    with pytest.raises(RecoverableSkillFailure) as exc_info:
        PlaceSkill().run(
            ctx_to,
            object_id="cube_0",
            target_pose_world=Pose.euler_z(0.0, [0.02, 0.0, 0.50]),
            support_z_world_m=0.50 - 0.0127,
            plan=_dummy_place_plan(0.50),
        )
    assert exc_info.value.category is FailureCategory.LOWER_TIMEOUT_HIGH
    assert ctx_to.world.held_object_id == "cube_0"
    assert ctx_to.world.objects["cube_0"].status is ObjectStatus.IN_HAND
    # Jaw must NOT have been commanded to open_rad!
    assert backend._cmd[5] != pytest.approx(ctx_to.config.open_rad)


def test_place_skill_runs_single_relax_for_all_strategies_and_verifies_jaw_open() -> None:
    """PlaceSkill runs zero-stress relax for TrajectoryLoweringStrategy and aborts if jaw fails to open."""
    from rbe_501_so101.control.lowering_strategies import TrajectoryLoweringStrategy

    backend = _MiniBackend()
    world = WorldModel(
        objects={
            "cube_0": TrackedObject(
                "cube_0",
                FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.50])),
                0.0254,
                status=ObjectStatus.IN_HAND,
            )
        },
        held_object_id="cube_0",
    )
    tracker = _MiniTracker()
    ctx = SkillContext(
        backend=backend,  # type: ignore[arg-type]
        planner=_MiniPlanner(z_actual=0.50),  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        grasp_guard=PhysicalGraspGuard(_sample_gripper_cal(), SkillConfig()),
        lowering_factory=lambda z: GuardedLoweringController(z, SkillConfig()),
        anomaly=_MiniAnomaly(),  # type: ignore[arg-type]
        observer=None,  # type: ignore[arg-type]
        collision_scene=_MiniCollision(),  # type: ignore[arg-type]
        abort=_MiniAbort(),  # type: ignore[arg-type]
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=SkillConfig(relax_steps=4, open_steps=2),
        world=world,
        lowering_strategy=TrajectoryLoweringStrategy(),
    )
    out = PlaceSkill().run(
        ctx,
        object_id="cube_0",
        target_pose_world=Pose.euler_z(0.0, [0.02, 0.0, 0.50]),
        support_z_world_m=0.50 - 0.0127,
        plan=_dummy_place_plan(0.50),
        target_level=1,
    )
    assert out.released is True
    assert ctx.world.held_object_id is None
    assert any(t.to_phase == SkillPhase.LOWER_RELAXED for t in ctx.transitions)
    assert any(c is not None and c.target_level == 1 for c in tracker.contexts)

    # Stuck jaw fails closed with JAW_OPEN_FAILED before retreat & before mark_placed().
    stuck_backend = _MiniBackend(stuck_jaw_rad=-0.10)
    ctx_stuck = SkillContext(
        backend=stuck_backend,  # type: ignore[arg-type]
        planner=_MiniPlanner(z_actual=0.50),  # type: ignore[arg-type]
        tracker=_MiniTracker(),  # type: ignore[arg-type]
        grasp_guard=PhysicalGraspGuard(_sample_gripper_cal(), SkillConfig()),
        lowering_factory=lambda z: GuardedLoweringController(z, SkillConfig()),
        anomaly=_MiniAnomaly(),  # type: ignore[arg-type]
        observer=None,  # type: ignore[arg-type]
        collision_scene=_MiniCollision(),  # type: ignore[arg-type]
        abort=_MiniAbort(),  # type: ignore[arg-type]
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=SkillConfig(relax_steps=2, open_steps=2),
        world=world,
        lowering_strategy=TrajectoryLoweringStrategy(),
    )
    with pytest.raises(RecoverableSkillFailure) as exc_info:
        PlaceSkill().run(
            ctx_stuck,
            object_id="cube_0",
            target_pose_world=Pose.euler_z(0.0, [0.02, 0.0, 0.50]),
            support_z_world_m=0.50 - 0.0127,
            plan=_dummy_place_plan(0.50),
        )
    assert exc_info.value.category is FailureCategory.JAW_OPEN_FAILED
    assert ctx_stuck.world.held_object_id == "cube_0"
    assert not any(t.to_phase == SkillPhase.RETREAT for t in ctx_stuck.transitions)


def test_recovery_manager_parks_closed_when_holding_and_open_when_empty() -> None:
    """RecoveryManager checks encoder truth + world.held_object_id and never opens jaws mid-air when holding."""
    from rbe_501_so101.tasks.skills.recovery import RecoveryManager

    cal = _sample_gripper_cal()
    cfg = SkillConfig(grasp_rad=-0.17, open_rad=0.78)
    mgr = RecoveryManager()

    # Physically holding cube (encoder inside [30, 42]%) even if world is empty.
    b_held = _MiniBackend(jaw_pct=35.0)
    ctx_held = SkillContext(
        backend=b_held,  # type: ignore[arg-type]
        planner=_MiniPlanner(),  # type: ignore[arg-type]
        tracker=_MiniTracker(),  # type: ignore[arg-type]
        grasp_guard=PhysicalGraspGuard(cal, cfg),
        lowering_factory=lambda z: GuardedLoweringController(z, cfg),
        anomaly=_MiniAnomaly(),  # type: ignore[arg-type]
        observer=None,  # type: ignore[arg-type]
        collision_scene=_MiniCollision(),  # type: ignore[arg-type]
        abort=_MiniAbort(),  # type: ignore[arg-type]
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=cfg,
        world=WorldModel(),
    )
    out_held = mgr.recover(ctx_held)
    assert out_held.parked_closed is True
    assert b_held.ramp_goals[-1][5] == pytest.approx(cfg.grasp_rad)

    # Empty-handed -> opens jaw cleanly to park.
    b_empty = _MiniBackend(jaw_pct=10.0)
    ctx_empty = SkillContext(
        backend=b_empty,  # type: ignore[arg-type]
        planner=_MiniPlanner(),  # type: ignore[arg-type]
        tracker=_MiniTracker(),  # type: ignore[arg-type]
        grasp_guard=PhysicalGraspGuard(cal, cfg),
        lowering_factory=lambda z: GuardedLoweringController(z, cfg),
        anomaly=_MiniAnomaly(),  # type: ignore[arg-type]
        observer=None,  # type: ignore[arg-type]
        collision_scene=_MiniCollision(),  # type: ignore[arg-type]
        abort=_MiniAbort(),  # type: ignore[arg-type]
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=cfg,
        world=WorldModel(),
    )
    out_empty = mgr.recover(ctx_empty)
    assert out_empty.parked_closed is False
    assert b_empty.ramp_goals[-1][5] == pytest.approx(cfg.open_rad)


def test_x_site_held_offset_continuity_and_gravity_ff_scale() -> None:
    """With nonzero held_jaw_offset_m along +X_site, lift starts continuously from descend[-1] and FF scales cleanly."""
    env_cfg = PhysicalEnvironmentConfig()
    ff_cfg = FeedforwardAndGraspConfig(held_jaw_offset_m=0.004, downward_gravity_ff_scale=0.25)
    pp_cfg = PhysicalPickPlaceConfig(feedforward_grasp=ff_cfg)
    planner = build_physical_planner(env_cfg, pp_cfg, calibration_path=None)
    q_obs = np.deg2rad(pp_cfg.observation_deg)
    pos_open = planner.pinch_forward(q_obs, held=False)
    pos_held = planner.pinch_forward(q_obs, held=True)
    _, rot = planner.tcp_pose(q_obs)
    np.testing.assert_allclose(pos_held - pos_open, rot[:, 0] * 0.004, atol=1e-6)

    # Gravity-FF scaling.
    np.testing.assert_allclose(planner.apply_gravity_ff(q_obs, scale=0.0), q_obs, atol=1e-12)
    q_half = planner.apply_gravity_ff(q_obs, scale=0.5)
    q_full = planner.apply_gravity_ff(q_obs, scale=1.0)
    assert not np.allclose(q_full[:5], q_obs[:5])
    np.testing.assert_allclose(q_half[:5] - q_obs[:5], 0.5 * (q_full[:5] - q_obs[:5]), atol=1e-3)

    # Continuous descend -> lift transition with held_jaw_offset_m != 0.
    side = env_cfg.cube_side_m
    z0 = env_cfg.table_z_world_m + side / 2.0
    transfer = planner.plan_transfer(
        Pose.euler_z(0.0, [0.02, -0.06, z0]),
        Pose.euler_z(0.0, [0.02, 0.06, z0]),
        q_obs,
        object_id="cube_0",
        open_rad=math.radians(45.0),
        grasp_rad=math.radians(-10.0),
    )
    assert transfer.pick is not None
    np.testing.assert_allclose(
        transfer.pick.lift.waypoints_q[0][:5],
        transfer.pick.descend.waypoints_q[-1][:5],
        atol=1e-4,
    )


def test_obs_builders_and_pick_skill_post_settle_reset() -> None:
    """Shared PickPlaceObsBuilder/StackingObsBuilder match contract and PickSkill resets tracker after settle."""
    from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder, StackingObsBuilder, build_obs_builder

    meta_139 = PolicyMetadata("pick_place", ObsSchema.REAL_PICK_PLACE_V1, 139, 2, 6, 0.1)
    meta_141 = PolicyMetadata("stacking", ObsSchema.STACK_V1, 141, 2, 6, 0.1, max_stack_level=2)
    b139 = build_obs_builder(meta_139)
    b141 = build_obs_builder(meta_141)
    assert isinstance(b139, PickPlaceObsBuilder) and b139.obs_dim == 139
    assert isinstance(b141, StackingObsBuilder) and b141.obs_dim == 141

    with pytest.raises(ValueError, match="obs_dim"):
        build_obs_builder(PolicyMetadata("stacking", ObsSchema.STACK_V1, 139, 2, 6, 0.1))

    state = RobotState(np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(3))
    step_in = ObsBuildInput(
        state=state,
        q_ref=np.zeros(6),
        g_ff=np.zeros(5),
        cart_err_m=np.zeros(3),
        last_residual_rad=np.zeros(5),
        phase="lower",
        phase_progress=0.5,
        is_grasped=True,
        pinch_z_actual_m=0.55,
        context=TrackingContext(support_top_z_m=0.50, target_level=1),
    )
    o139 = b139.build(step_in)
    o141 = b141.build(step_in)
    assert o139.shape == (139,)
    assert o141.shape == (141,)
    np.testing.assert_allclose(o141[:139], o139, atol=1e-6)
    np.testing.assert_allclose(o141[139:], [1.0 / 2.0, 0.05 / 0.10], atol=1e-6)

    # PickSkill calls tracker.reset() AFTER settle, right before descend.
    tracker = _MiniTracker()
    planner = _MiniPlanner()
    world = WorldModel(
        objects={
            "cube_0": TrackedObject(
                "cube_0",
                FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.50])),
                0.0254,
            )
        }
    )
    ctx = SkillContext(
        backend=_MiniBackend(jaw_pct=35.0),  # type: ignore[arg-type]
        planner=planner,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        grasp_guard=PhysicalGraspGuard(_sample_gripper_cal(), SkillConfig(grasp_confirm_steps=1)),
        lowering_factory=lambda z: GuardedLoweringController(z, SkillConfig()),
        anomaly=_MiniAnomaly(),  # type: ignore[arg-type]
        observer=None,  # type: ignore[arg-type]
        collision_scene=_MiniCollision(),  # type: ignore[arg-type]
        abort=_MiniAbort(),  # type: ignore[arg-type]
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=SkillConfig(
            settle_steps=1,
            close_steps=2,
            grasp_confirm_steps=1,
            feedforward_grasp=FeedforwardAndGraspConfig(downward_gravity_ff_scale=0.4),
        ),
        world=world,
    )
    target = DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.50])), 0.0254, "test", 1.0)
    PickSkill().run(ctx, target=target, plan=_dummy_pick_plan())
    assert tracker.events.index("reset") < tracker.events.index(SkillPhase.DESCEND)
    assert 0.4 in planner.ff_scales
    assert ctx.world.held_object_id == "cube_0"
