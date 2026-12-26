"""TDD tests for PR 6: Composable Skills, PickPlaceTask, PolicyRepository, Physics SIL, and TaskRegistry."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rbe_501_so101.app.registry import default_task_registry
from rbe_501_so101.app.wiring import build_task_runner
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.types import (
    CollisionScene,
    DetectedObject,
    JointLimits,
    PickPlan,
    PlacePlan,
    PlannedSegment,
    RobotState,
    RungMode,
    SafetyAbort,
    SceneObservation,
    SkillConfig,
    TrackingCommand,
    TransferPlan,
    WorldModel,
)
from rbe_501_so101.rl.policy_repo import PolicyCompatibilityError, TaskPolicyRepository
from rbe_501_so101.tasks.pick_place.repository import TaskTrialRepository
from rbe_501_so101.tasks.pick_place.task import PickPlaceTask
from rbe_501_so101.tasks.skills.context import RecoverableSkillFailure, SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.skills.observe import ObserveSkill
from rbe_501_so101.tasks.skills.park import ParkSkill
from rbe_501_so101.tasks.skills.pick import PickSkill
from rbe_501_so101.tasks.skills.place import PlaceSkill

# ---------------------------------------------------------------------------
# Lightweight protocol fakes for pure Layer 3 unit testing
# ---------------------------------------------------------------------------


class _FakeAbortToken:
    def __init__(self, trigger_after: int | None = None) -> None:
        self._trigger_after = trigger_after
        self.checks = 0

    def check(self) -> None:
        self.checks += 1
        if self._trigger_after is not None and self.checks >= self._trigger_after:
            raise SafetyAbort("fake_operator_abort")


class _FakeCollisionPort:
    def __init__(self) -> None:
        self._scene = CollisionScene()
        self.history: list[CollisionScene] = []

    @property
    def collision_scene(self) -> CollisionScene:
        return self._scene

    def set_collision_scene(self, scene: CollisionScene) -> None:
        self._scene = scene
        self.history.append(scene)


class _FakeBackend:
    def __init__(self, q_init: np.ndarray | None = None) -> None:
        self._q = np.zeros(6, dtype=float) if q_init is None else q_init.copy()
        self._cmd = self._q.copy()
        self.ramp_goals: list[np.ndarray] = []
        self.steps = 0

    @property
    def max_gripper_step_rad(self) -> float:
        return 0.1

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
        diff = float(np.clip(float(target_rad) - self._cmd[5], -self.max_gripper_step_rad, self.max_gripper_step_rad))
        self._cmd[5] += diff

    def step(self) -> RobotState:
        self.steps += 1
        self._q = self._cmd.copy()
        return self._state()

    def ramp_to(self, goal_q_rad: np.ndarray, duration_s: float) -> RobotState:
        self.ramp_goals.append(np.asarray(goal_q_rad, dtype=float).copy())
        self._cmd = np.asarray(goal_q_rad, dtype=float).copy()
        self._q = self._cmd.copy()
        return self._state()

    def joint_limits(self) -> JointLimits:
        return JointLimits(lower=np.full(5, -3.0), upper=np.full(5, 3.0))

    def gripper_limits_rad(self) -> tuple[float, float]:
        return (-0.3, 1.5)

    def gripper_pct_from_rad(self, angle_rad: float) -> float:
        return float((angle_rad + 0.3) / 1.8 * 100.0)

    def gripper_rad_from_pct(self, percent: float) -> float:
        return float(percent / 100.0 * 1.8 - 0.3)

    def latest_status(self) -> tuple[Any, ...]:
        return ()

    def close(self) -> None:
        return None

    def _state(self) -> RobotState:
        return RobotState(
            qpos=self._q.copy(),
            qvel=np.zeros(6, dtype=float),
            q_cmd=self._cmd.copy(),
            tcp_pos=np.array([0.02, 0.0, 0.55], dtype=float),
        )


class _FakeTracker:
    def __init__(self) -> None:
        self.resets = 0
        self.calls: list[str] = []

    def reset(self, qpos: np.ndarray | None = None, q_cmd: np.ndarray | None = None) -> None:
        del qpos, q_cmd
        self.resets += 1

    def compute_step(
        self,
        *,
        state: RobotState,
        q_ref: np.ndarray,
        phase: str,
        phase_progress: float,
        is_grasped: bool,
        context: Any = None,
        policy: Any = None,
    ) -> TrackingCommand:
        del phase_progress, is_grasped, context, policy
        self.calls.append(phase)
        delta = np.clip(q_ref[:5] - state.q_cmd[:5], -0.1, 0.1)
        z = np.zeros(5, dtype=float)
        return TrackingCommand(delta_arm_rad=delta, raw_residual_rad=z, applied_residual_rad=z, shield_alpha=1.0)


class _FakeGraspGuard:
    def __init__(self, *, confirm: bool = True, retained: bool = True) -> None:
        self._confirm = confirm
        self._retained = retained
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def update_confirm(self, measured_pct: float, gripper_load: float) -> bool:
        return self._confirm

    def confirm_grasp(self, samples: Any) -> bool:
        return self._confirm

    def check_retained(self, measured_pct: float) -> bool:
        return self._retained

    def is_holding(self, measured_pct: float) -> bool:
        del measured_pct
        return False


class _FakeLowering:
    def __init__(self, target_rest_z_m: float) -> None:
        self.target_rest_z_m = target_rest_z_m
        self.ticks = 0

    def step(
        self,
        z_cmd_m: float,
        z_actual_m: float,
        max_arm_speed_rad_s: float,
        *,
        z_eff_cmd_m: float | None = None,
    ) -> Any:
        from rbe_501_so101.control.guards import LoweringDecision, LoweringStatus

        self.ticks += 1
        if self.ticks == 1:
            return LoweringDecision(LoweringStatus.DESCENDING, z_cmd_m - 0.005)
        return LoweringDecision(LoweringStatus.READY_TO_RELEASE, z_actual_m, "calibrated_floor")


class _FakeAnomaly:
    def __init__(self) -> None:
        self.resets = 0
        self.records: list[Any] = []

    def reset_continuity(self) -> None:
        self.resets += 1

    def record_step(self, step_input: Any) -> None:
        return None


class _FakePlanner:
    def __init__(self, cube_xyz: np.ndarray, dest_xyz: np.ndarray) -> None:
        self._cube = cube_xyz.copy()
        self._dest = dest_xyz.copy()
        self.last_support_id: str | None = None

    def pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray:
        del q, held
        return np.array([self._dest[0], self._dest[1], 0.50], dtype=float)

    def tcp_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.pinch_forward(q), np.eye(3)

    def apply_gravity_ff(self, q_ref: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
        del scale
        return np.asarray(q_ref, dtype=float).copy()

    def solve_cartesian_q(
        self,
        xyz: np.ndarray,
        jaw_axis: np.ndarray,
        q_seed: np.ndarray,
        gripper_rad: float,
        *,
        held: bool = False,
    ) -> np.ndarray:
        del xyz, jaw_axis, held
        q = q_seed.copy()
        q[5] = gripper_rad
        return q

    def _seg(self, name: str, start_xyz: np.ndarray, end_xyz: np.ndarray, gripper_rad: float) -> PlannedSegment:
        qs = tuple(np.array([0.0, -0.2, 0.4, 0.2, 0.0, gripper_rad], dtype=float) for _ in range(3))
        xyz = tuple(p.copy() for p in np.linspace(start_xyz, end_xyz, 3))
        return PlannedSegment(phase=name, waypoints_q=qs, waypoints_xyz=xyz, min_clearance_m=0.02)

    def plan_hover_world(
        self,
        target_world_m: np.ndarray,
        yaw_rad: float,
        q_start: np.ndarray,
        open_rad: float,
        *,
        hover_clearance_m: float | None = None,
    ) -> PlannedSegment:
        z_hi = target_world_m + np.array([0.0, 0.0, hover_clearance_m or 0.04])
        return self._seg("hover", z_hi, z_hi, open_rad)

    def plan_pick(
        self,
        cube_world_m: np.ndarray,
        cube_yaw_rad: float,
        q_start: np.ndarray,
        *,
        object_id: str = "cube_0",
        open_rad: float,
        grasp_rad: float,
        placement_hint: np.ndarray | None = None,
    ) -> PickPlan:
        hi = cube_world_m + np.array([0.0, 0.0, 0.04])
        return PickPlan(
            object_id=object_id,
            cube_world_m=cube_world_m.copy(),
            cube_yaw_rad=cube_yaw_rad,
            jaw_axis_world=np.array([1.0, 0.0, 0.0]),
            wrist_roll_branch_offset_rad=0.0,
            min_clearance_m=0.02,
            hover=self._seg("hover", hi, hi, open_rad),
            descend=self._seg("descend", hi, cube_world_m, open_rad),
            lift=self._seg("lift", cube_world_m, hi, grasp_rad),
        )

    def plan_place(
        self,
        start_world_m: np.ndarray,
        start_axis: np.ndarray,
        target_world_m: np.ndarray,
        q_start: np.ndarray,
        *,
        grasp_rad: float,
        open_rad: float,
        carry_z_world_m: float | None = None,
        target_yaw_rad: float | None = None,
        support_id: str | None = None,
    ) -> PlacePlan:
        self.last_support_id = support_id
        hi = target_world_m + np.array([0.0, 0.0, 0.05])
        return PlacePlan(
            target_world_m=target_world_m.copy(),
            target_yaw_rad=target_yaw_rad,
            carry_z_world_m=float(hi[2]),
            jaw_axis_dest=start_axis.copy(),
            min_clearance_m=0.02,
            carry=self._seg("carry", start_world_m, hi, grasp_rad),
            lower_approach=self._seg("lower_approach", hi, target_world_m + np.array([0.0, 0.0, 0.01]), grasp_rad),
            lower_full=self._seg("lower_full", hi, target_world_m, grasp_rad),
            retreat=self._seg("retreat", target_world_m, hi, open_rad),
        )

    def plan_transfer(
        self,
        cube_pose_world: Pose,
        target_pose_world: Pose,
        q_start: np.ndarray,
        *,
        object_id: str = "cube_0",
        open_rad: float,
        grasp_rad: float,
        carry_z_world_m: float | None = None,
        target_yaw_rad: float | None = None,
        support_id: str | None = None,
    ) -> TransferPlan:
        pick = self.plan_pick(
            cube_pose_world.position, cube_pose_world.yaw, q_start, object_id=object_id, open_rad=open_rad, grasp_rad=grasp_rad
        )
        place = self.plan_place(
            pick.lift.waypoints_xyz[-1],
            pick.jaw_axis_world,
            target_pose_world.position,
            pick.lift.waypoints_q[-1],
            grasp_rad=grasp_rad,
            open_rad=open_rad,
            carry_z_world_m=carry_z_world_m,
            target_yaw_rad=target_yaw_rad,
            support_id=support_id,
        )
        return TransferPlan(
            object_id=object_id,
            cube_world_m=cube_pose_world.position.copy(),
            target_world_m=target_pose_world.position.copy(),
            wrist_roll_branch_offset_rad=0.0,
            min_clearance_m=0.02,
            segments={
                "hover": pick.hover,
                "descend": pick.descend,
                "lift": pick.lift,
                "carry": place.carry,
                "lower_approach": place.lower_approach,
                "lower_full": place.lower_full,
                "retreat": place.retreat,
            },
            pick=pick,
            place=place,
        )


class _SequenceObserver:
    def __init__(self, observations: list[SceneObservation]) -> None:
        self._obs = list(observations)
        self.priors: list[WorldModel | None] = []

    def capture(self, prior: WorldModel | None = None) -> SceneObservation:
        self.priors.append(prior)
        return self._obs.pop(0) if len(self._obs) > 1 else self._obs[0]


def _make_obs(cube_xy: tuple[float, float], dest_xy: tuple[float, float], *, side: float = 0.0254) -> SceneObservation:
    cube = DetectedObject(
        object_id="cube_0",
        pose=FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.1, [cube_xy[0], cube_xy[1], side / 2.0])),
        side_m=side,
        source="fake",
        confidence=1.0,
    )
    dest = FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.0, [dest_xy[0], dest_xy[1], 0.0]))
    return SceneObservation(
        objects=(cube,),
        zones={"destination": dest},
        base_from_camera=FramePose(FrameId.ROBOT_MOUNT, Pose.identity()),
        anchor_ids=(0, 6),
        timestamp_s=1.0,
    )


def _make_skill_ctx(
    *,
    obs_list: list[SceneObservation],
    confirm_grasp: bool = True,
    abort_after: int | None = None,
) -> tuple[SkillContext, SkillKit, _FakeCollisionPort, _FakeBackend]:
    mount_world = Pose.euler_z(0.0, [-0.20, 0.0, 0.48])
    converter = FrameConverter(world_from_mount=mount_world)
    backend = _FakeBackend()
    collision = _FakeCollisionPort()
    abort = _FakeAbortToken(trigger_after=abort_after)
    tracker = _FakeTracker()
    grasp_guard = _FakeGraspGuard(confirm=confirm_grasp)
    anomaly = _FakeAnomaly()
    observer = _SequenceObserver(obs_list)
    cube_world = converter.to_world(obs_list[0].object("cube_0").pose).pose.position
    dest_world = converter.to_world(obs_list[0].zones["destination"]).pose.position
    planner = _FakePlanner(cube_world, dest_world)
    cfg = SkillConfig(close_steps=12, open_steps=12, settle_steps=1, hold_steps=2)

    from rbe_501_so101.tasks.skills.lowering import GuardedLoweringStrategy

    ctx = SkillContext(
        backend=backend,
        planner=planner,
        tracker=tracker,
        grasp_guard=grasp_guard,
        lowering_factory=lambda rest_z: _FakeLowering(rest_z),
        anomaly=anomaly,
        observer=observer,
        collision_scene=collision,
        abort=abort,
        converter=converter,
        config=cfg,
        lowering_strategy=GuardedLoweringStrategy(),
    )
    park = ParkSkill()
    observe = ObserveSkill(park=park)
    pick = PickSkill()
    place = PlaceSkill()
    return ctx, SkillKit(park=park, observe=observe, pick=pick, place=place), collision, backend


# ---------------------------------------------------------------------------
# 1. Composable Skills unit tests
# ---------------------------------------------------------------------------


def test_skills_park_observe_pick_place_sync_world_and_collision_scene() -> None:
    """Skills compose cleanly, sync `WorldModel` and `CollisionScene`, and exempt support during lowering."""
    obs1 = _make_obs((0.22, -0.06), (0.22, 0.06))
    obs2 = _make_obs((0.22, 0.06), (0.22, 0.06))
    ctx, kit, collision, _ = _make_skill_ctx(obs_list=[obs1, obs2])

    kit.park.run(ctx)
    obs_res = kit.observe.run(ctx, required_objects=("cube_0",), required_zones=("destination",))
    assert "cube_0" in ctx.world.objects
    assert any(o.object_id == "cube_0" for o in collision.collision_scene.static_obstacles)

    cube_world = ctx.converter.to_world(obs_res.observation.object("cube_0").pose).pose
    dest_world = ctx.converter.to_world(obs_res.observation.zones["destination"]).pose
    target_world = Pose.euler_z(0.0, [dest_world.position[0], dest_world.position[1], cube_world.position[2]])
    transfer = ctx.planner.plan_transfer(
        cube_world,
        target_world,
        ctx.last_state.qpos,
        object_id="cube_0",
        open_rad=ctx.config.open_rad,
        grasp_rad=ctx.config.grasp_rad,
    )

    pick_out = kit.pick.run(ctx, target=obs_res.observation.object("cube_0"), plan=transfer.pick)
    assert pick_out.held_object_id == "cube_0"
    assert ctx.world.held_object_id == "cube_0"
    assert collision.collision_scene.held_object is not None

    place_out = kit.place.run(
        ctx,
        object_id="cube_0",
        target_pose_world=target_world,
        support_z_world_m=ctx.config.table_z_world_m,
        plan=transfer.place,
        support_id="support_cube",
    )
    assert place_out.released is True
    assert ctx.world.held_object_id is None
    assert collision.collision_scene.held_object is None
    # Support cube must have been exempted during the lower/retreat window.
    assert any("support_cube" in scene.exempt_ids for scene in collision.history)


def test_pick_skill_raises_recoverable_failure_when_grasp_not_confirmed() -> None:
    """`PickSkill` raises `RecoverableSkillFailure` if `GraspGuard` rejects the grasp."""
    obs = _make_obs((0.22, -0.06), (0.22, 0.06))
    ctx, kit, _, _ = _make_skill_ctx(obs_list=[obs], confirm_grasp=False)
    kit.park.run(ctx)
    obs_res = kit.observe.run(ctx, required_objects=("cube_0",))
    with pytest.raises(RecoverableSkillFailure):
        kit.pick.run(ctx, target=obs_res.observation.object("cube_0"))


def test_skills_respect_cooperative_abort_token() -> None:
    """Triggering `AbortToken` during `ParkSkill` or `PickSkill` raises `SafetyAbort`."""
    obs = _make_obs((0.22, -0.06), (0.22, 0.06))
    ctx, kit, _, _ = _make_skill_ctx(obs_list=[obs], abort_after=1)
    with pytest.raises(SafetyAbort, match="fake_operator_abort"):
        kit.park.run(ctx)


# ---------------------------------------------------------------------------
# 2. PickPlaceTask Rungs A/B/C + TaskTrialRepository
# ---------------------------------------------------------------------------


def test_pick_place_task_rungs_a_b_c_and_task_partitioned_repository(tmp_path: Path) -> None:
    """`PickPlaceTask` executes Rungs A/B/C and saves task-tagged trial artifacts."""
    obs1 = _make_obs((0.22, -0.06), (0.22, 0.06))
    obs2 = _make_obs((0.222, 0.061), (0.22, 0.06))
    provenance = {"git_sha": "abc123", "files": {"setup": "deadbeef"}}

    for rung in (RungMode.HOVER, RungMode.PICK_LIFT, RungMode.FULL):
        ctx, kit, _, _ = _make_skill_ctx(obs_list=[obs1, obs2])
        task = PickPlaceTask(skills=kit, calibration_provenance=provenance)
        result = task.run(ctx, rung=rung)
        assert result.task == "pick_place"
        assert result.rung == rung
        assert result.success is True
        assert result.calibration_provenance == provenance
        if rung is RungMode.FULL:
            assert result.final_xy_error_mm is not None and result.final_xy_error_mm < 5.0

    repo = TaskTrialRepository(base_dir=tmp_path)
    saved = repo.save(result)
    assert saved.parent.parent == tmp_path / "pick_place"
    loaded = repo.load(saved)
    assert loaded["task"] == "pick_place"
    assert loaded["calibration_provenance"] == provenance


def test_pick_place_task_records_localization_error_as_failed_trial() -> None:
    """Perception `LocalizationError` must abort the trial cleanly instead of crashing the runner."""
    from rbe_501_so101.core.types import LocalizationError

    class _FailingObserver:
        def capture(self, prior: WorldModel | None = None) -> SceneObservation:
            del prior
            raise LocalizationError("Inconsistent anchor poses")

    obs = _make_obs((0.22, -0.06), (0.22, 0.06))
    ctx, kit, _, _ = _make_skill_ctx(obs_list=[obs])
    ctx.observer = _FailingObserver()
    result = PickPlaceTask(skills=kit).run(ctx, rung=RungMode.FULL)
    assert result.success is False
    assert "Inconsistent anchor poses" in result.failure_reason


# ---------------------------------------------------------------------------
# 3. Task-tagged PolicyRepository & zero-shot transfer guard
# ---------------------------------------------------------------------------


def test_policy_repository_enforces_task_and_obs_schema_and_allows_explicit_139d_transfer(tmp_path: Path) -> None:
    """`TaskPolicyRepository` blocks accidental cross-task loads and incompatible schemas, while allowing 139D transfer."""
    repo = TaskPolicyRepository(tmp_path / "pick_place_run")
    repo.save_metadata(
        task="pick_place",
        obs_schema="real_pick_place_v1",
        obs_dim=139,
        history_len=4,
        max_residual_rad=math.radians(3.0),
        calibration_provenance={"git_sha": "deadbeef"},
        extra={"timesteps": 1000},
    )
    meta = repo.load_metadata()
    assert meta.task == "pick_place"
    assert meta.obs_schema == "real_pick_place_v1"
    assert meta.obs_dim == 139
    assert meta.calibration_provenance == {"git_sha": "deadbeef"}

    # Compatible same-task validation passes.
    repo.validate_compatibility(expected_task="pick_place", expected_obs_schema="real_pick_place_v1", expected_obs_dim=139)

    # Unintended cross-task load raises PolicyCompatibilityError when allow_transfer=False.
    with pytest.raises(PolicyCompatibilityError, match="task mismatch"):
        repo.validate_compatibility(
            expected_task="stacking",
            expected_obs_schema="real_pick_place_v1",
            expected_obs_dim=139,
            allow_transfer=False,
        )

    # Explicit 139D zero-shot transfer succeeds when allow_transfer=True.
    repo.validate_compatibility(
        expected_task="stacking",
        expected_obs_schema="real_pick_place_v1",
        expected_obs_dim=139,
        allow_transfer=True,
    )

    # Incompatible obs_dim / obs_schema ALWAYS fails even with allow_transfer=True.
    with pytest.raises(PolicyCompatibilityError, match="obs_dim|obs_schema"):
        repo.validate_compatibility(
            expected_task="stacking",
            expected_obs_schema="stack_v1",
            expected_obs_dim=141,
            allow_transfer=True,
        )


# ---------------------------------------------------------------------------
# 4. Closed-loop Physics SIL (--sim) + TaskRegistry + CLI smoke test
# ---------------------------------------------------------------------------


def test_closed_loop_physics_sil_pick_place_rung_a_and_c() -> None:
    """`build_task_runner('pick_place', mode='sim')` runs real MuJoCo SIL through Rung A and Rung C."""
    registry = default_task_registry()
    assert "pick_place" in registry.list_tasks()

    runner = build_task_runner("pick_place", mode="sim", seed=0)
    try:
        res_a = runner.run(rung=RungMode.HOVER)
        assert res_a.task == "pick_place"
        assert res_a.success is True
    finally:
        runner.close()

    runner_c = build_task_runner("pick_place", mode="sim", seed=0)
    try:
        res_c = runner_c.run(rung=RungMode.FULL)
        assert res_c.task == "pick_place"
        assert res_c.success is True, f"Physics SIL Rung C failed: {res_c.failure_reason}"
        assert res_c.final_xy_error_mm is not None and res_c.final_xy_error_mm <= 15.0
    finally:
        runner_c.close()


def test_unified_run_task_cli_sim_smoke(tmp_path: Path) -> None:
    """`scripts/runs/run_task.py --task pick_place --rung a --sim` completes cleanly and writes trial JSON."""
    cmd = [
        sys.executable,
        "scripts/runs/run_task.py",
        "--task",
        "pick_place",
        "--rung",
        "a",
        "--sim",
        "--trials-dir",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    trial_files = list((tmp_path / "pick_place").rglob("trial.json"))
    assert len(trial_files) == 1
    payload = json.loads(trial_files[0].read_text(encoding="utf-8"))
    assert payload["task"] == "pick_place"
    assert payload["success"] is True
