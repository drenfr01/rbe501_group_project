"""Phase 0B fault-injection SIL suite verifying fail-closed behavior at every boundary."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from rbe_501_so101.control.guards import PhysicalGraspGuard
from rbe_501_so101.control.lowering_strategies import GuardedLoweringStrategy
from rbe_501_so101.core.calibration_models import GripperCalibrationModel
from rbe_501_so101.core.config import FeedforwardAndGraspConfig, SkillConfig, StationaryCaptureConfig
from rbe_501_so101.core.enums import FailureCategory, LoweringStatus
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.types import (
    DetectedObject,
    LoweringDecision,
    ObjectStatus,
    SceneObservation,
    WorldModel,
)
from rbe_501_so101.perception.stationary_capture import StationaryObservationCapturer
from rbe_501_so101.tasks.pick_place.task import PickPlaceTask
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.stacking.config import StackingConfig
from rbe_501_so101.tasks.stacking.task import StackingTask

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pr6_skills_sil_and_registry import (  # noqa: E402
    _FakeAbortToken,
    _FakeAnomaly,
    _FakeBackend,
    _FakeCollisionPort,
    _FakeGraspGuard,
    _FakePlanner,
    _FakeTracker,
    _SequenceObserver,
)


def _cal() -> GripperCalibrationModel:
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


def _world_obs(cubes: dict[str, tuple[float, float, int]], *, t: float = 1.0, table_z: float = 0.48241, side: float = 0.0254) -> SceneObservation:
    return SceneObservation(
        objects=tuple(
            DetectedObject(
                oid,
                FramePose(FrameId.WORLD, Pose.euler_z(0.0, [x, y, table_z + (lvl + 0.5) * side])),
                side,
                "sim",
                1.0,
                stack_level=lvl,
            )
            for oid, (x, y, lvl) in cubes.items()
        ),
        zones={"destination": FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.08, table_z]))},
        base_from_camera=FramePose(FrameId.WORLD, Pose.identity()),
        anchor_ids=(0, 6),
        timestamp_s=t,
    )


def test_fault_injection_glare_ghost_and_id_permutation() -> None:
    """1-frame glare ghost is dropped by quorum; swapped identical IDs preserve tracked identities."""
    obs_good = _world_obs({"cube_0": (0.02, 0.0, 0), "cube_1": (0.02, 0.08, 0)}, t=1.0)
    ghost = DetectedObject("ghost", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.15, 0.15, 0.495])), 0.0254, "sim", 0.5)
    obs_ghost = SceneObservation((*obs_good.objects, ghost), {}, obs_good.base_from_camera, (0, 6), 2.0)
    frames = [obs_ghost, obs_good, obs_good]

    class _Src:
        i = 0

        def capture_observation(self, prior: WorldModel | None = None) -> SceneObservation:
            o = frames[self.i]
            self.i += 1
            return o

    merged = StationaryObservationCapturer(_Src(), StationaryCaptureConfig(num_frames=3)).capture()
    assert {o.object_id for o in merged.objects} == {"cube_0", "cube_1"}

    # Permute IDs on next observation -> WorldModel preserves original cube_0/cube_1 positions.
    w0 = WorldModel().with_observation(merged)
    obs_swapped = _world_obs({"cube_1": (0.021, 0.0, 0), "cube_0": (0.019, 0.08, 0)}, t=3.0)
    w1 = w0.with_observation(obs_swapped)
    assert w1.get("cube_0").pose.position[1] == 0.0
    assert w1.get("cube_1").pose.position[1] == 0.08


def test_fault_injection_occluded_base_during_verify_stays_in_collision_scene() -> None:
    """Occluded base cube during Level-2 verify stays in CollisionScene and records base_shift_measured=False."""
    obs1 = _world_obs({"cube_0": (0.02, 0.0, 0), "cube_1": (0.02, -0.09, 0)}, t=1.0)
    obs_after_1 = _world_obs({"cube_1": (0.02, 0.0, 1)}, t=2.0)  # cube_0 occluded behind cube_1!
    collision = _FakeCollisionPort()

    class _InstantRelease:
        def step(self, z_cmd_m: float, z_actual_m: float, max_arm_speed_rad_s: float, *, z_eff_cmd_m: float | None = None) -> LoweringDecision:
            return LoweringDecision(LoweringStatus.READY_TO_RELEASE, z_actual_m, "calibrated_floor")

    ctx = SkillContext(
        backend=_FakeBackend(),
        planner=_FakePlanner(np.array([0.02, -0.09, 0.495]), np.array([0.02, 0.0, 0.52])),
        tracker=_FakeTracker(),
        grasp_guard=_FakeGraspGuard(confirm=True),
        lowering_factory=lambda _z: _InstantRelease(),
        anomaly=_FakeAnomaly(),
        observer=_SequenceObserver([obs1, obs_after_1]),
        collision_scene=collision,
        abort=_FakeAbortToken(),
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=SkillConfig(close_steps=12, open_steps=12, settle_steps=1, hold_steps=1),
        lowering_strategy=GuardedLoweringStrategy(),
    )
    res = StackingTask(skills=SkillKit.default(), cfg=StackingConfig(cube_ids=("cube_0", "cube_1"), max_stack_height=2)).run(ctx)
    assert res.success is True
    assert res.metrics["base_shift_measured"] is False
    assert res.metrics["base_shift_mm"] is None
    assert ctx.world.get("cube_0").is_visible is False
    assert "cube_0" in {b.object_id for b in collision.collision_scene.static_obstacles}


def test_fault_injection_high_lower_timeout_parks_closed_and_keeps_held_world() -> None:
    """High LOWER_TIMEOUT_HIGH keeps jaw CLOSED during recovery and leaves held_object_id synced."""
    obs1 = _world_obs({"cube_0": (0.02, -0.06, 0)}, t=1.0)
    backend = _FakeBackend()

    class _HoldingGuard(PhysicalGraspGuard):
        def update_confirm(self, measured_pct: float, gripper_load: float) -> bool:
            return True

        def check_retained(self, measured_pct: float) -> bool:
            return True

        def is_holding(self, measured_pct: float) -> bool:
            return True

    class _TimeoutHigh:
        def step(self, z_cmd_m: float, z_actual_m: float, max_arm_speed_rad_s: float, *, z_eff_cmd_m: float | None = None) -> LoweringDecision:
            return LoweringDecision(LoweringStatus.TIMEOUT, z_cmd_m, "lower_timeout")

    class _HighPlanner(_FakePlanner):
        def pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray:
            return np.array([0.02, 0.08, 0.56], dtype=float)  # far above table!

    cfg = SkillConfig(
        close_steps=2,
        open_steps=2,
        settle_steps=1,
        hold_steps=1,
        max_retries=2,
        feedforward_grasp=FeedforwardAndGraspConfig(release_timeout_max_z_err_m=0.006),
    )
    ctx = SkillContext(
        backend=backend,
        planner=_HighPlanner(np.array([0.02, -0.06, 0.495]), np.array([0.02, 0.08, 0.495])),
        tracker=_FakeTracker(),
        grasp_guard=_HoldingGuard(_cal(), cfg),
        lowering_factory=lambda _z: _TimeoutHigh(),
        anomaly=_FakeAnomaly(),
        observer=_SequenceObserver([obs1]),
        collision_scene=_FakeCollisionPort(),
        abort=_FakeAbortToken(),
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=cfg,
        lowering_strategy=GuardedLoweringStrategy(),
    )
    res = PickPlaceTask(skills=SkillKit.default()).run(ctx)
    assert res.success is False
    assert res.failure_category is FailureCategory.LOWER_TIMEOUT_HIGH
    assert ctx.world.held_object_id == "cube_0"
    assert ctx.world.get("cube_0").status is ObjectStatus.IN_HAND
    # Final recovery park goal must have kept gripper CLOSED (grasp_rad).
    assert backend.ramp_goals[-1][5] == cfg.grasp_rad


def test_fault_injection_grasp_miss_retries_with_open_park() -> None:
    """Grasp miss parks empty-handed (open jaw) and succeeds when retry acquires the cube."""
    obs1 = _world_obs({"cube_0": (0.02, -0.06, 0)}, t=1.0)
    obs2 = _world_obs({"cube_0": (0.02, 0.08, 0)}, t=2.0)
    backend = _FakeBackend()

    class _ConfirmOnSecondAttempt:
        def __init__(self) -> None:
            self.attempts = 0
            self.confirm_now = False

        def reset(self) -> None:
            self.attempts += 1
            self.confirm_now = self.attempts >= 2

        def update_confirm(self, measured_pct: float, gripper_load: float) -> bool:
            del measured_pct, gripper_load
            return self.confirm_now

        def confirm_grasp(self, samples: object) -> bool:
            del samples
            return self.confirm_now

        def check_retained(self, measured_pct: float) -> bool:
            del measured_pct
            return True

        def is_holding(self, measured_pct: float) -> bool:
            del measured_pct
            return False

    class _InstantRelease:
        def step(self, z_cmd_m: float, z_actual_m: float, max_arm_speed_rad_s: float, *, z_eff_cmd_m: float | None = None) -> LoweringDecision:
            return LoweringDecision(LoweringStatus.READY_TO_RELEASE, z_actual_m, "calibrated_floor")

    cfg = SkillConfig(close_steps=12, open_steps=12, settle_steps=1, hold_steps=1, max_retries=1)
    ctx = SkillContext(
        backend=backend,
        planner=_FakePlanner(np.array([0.02, -0.06, 0.495]), np.array([0.02, 0.08, 0.495])),
        tracker=_FakeTracker(),
        grasp_guard=_ConfirmOnSecondAttempt(),
        lowering_factory=lambda _z: _InstantRelease(),
        anomaly=_FakeAnomaly(),
        observer=_SequenceObserver([obs1, obs1, obs2]),
        collision_scene=_FakeCollisionPort(),
        abort=_FakeAbortToken(),
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=cfg,
        lowering_strategy=GuardedLoweringStrategy(),
    )
    res = PickPlaceTask(skills=SkillKit.default()).run(ctx)
    assert res.success is True
    assert res.retries_used == 1
    assert any(goal[5] == cfg.open_rad for goal in backend.ramp_goals)


def test_fault_injection_carry_slip_classified() -> None:
    """Carry slip during lift/carry raises typed FailureCategory.CARRY_SLIP."""
    obs1 = _world_obs({"cube_0": (0.02, -0.06, 0)}, t=1.0)
    backend = _FakeBackend()

    class _SlipGuard(_FakeGraspGuard):
        def check_retained(self, measured_pct: float) -> bool:
            del measured_pct
            return False

    cfg = SkillConfig(close_steps=12, open_steps=12, settle_steps=1, hold_steps=1, max_retries=0)
    ctx = SkillContext(
        backend=backend,
        planner=_FakePlanner(np.array([0.02, -0.06, 0.495]), np.array([0.02, 0.08, 0.495])),
        tracker=_FakeTracker(),
        grasp_guard=_SlipGuard(confirm=True),
        lowering_factory=lambda _z: None,  # type: ignore[arg-type,return-value]
        anomaly=_FakeAnomaly(),
        observer=_SequenceObserver([obs1]),
        collision_scene=_FakeCollisionPort(),
        abort=_FakeAbortToken(),
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=cfg,
        lowering_strategy=GuardedLoweringStrategy(),
    )
    res = PickPlaceTask(skills=SkillKit.default()).run(ctx)
    assert res.success is False
    assert res.failure_category is FailureCategory.CARRY_SLIP
