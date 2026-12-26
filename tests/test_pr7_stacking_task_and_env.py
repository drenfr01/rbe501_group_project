"""TDD tests for PR 7: Multi-cube StackingTask, SO101StackReal-v0, TaskRegistry plugin, and physics SIL."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from rbe_501_so101.app.envs import make_stacking_env
from rbe_501_so101.app.registry import default_task_registry
from rbe_501_so101.app.wiring import build_task_runner
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.types import (
    DetectedObject,
    RungMode,
    SceneObservation,
    SkillConfig,
    WorldModel,
)
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.stacking.config import OBS_SCHEMA_STACK_V1, StackingConfig, StackingRLConfig
from rbe_501_so101.tasks.stacking.env import SO101StackRealEnv
from rbe_501_so101.tasks.stacking.task import StackingTask

# Reuse pure protocol fakes from PR 6 test module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pr6_skills_sil_and_registry import (  # noqa: E402
    _FakeAbortToken,
    _FakeAnomaly,
    _FakeBackend,
    _FakeCollisionPort,
    _FakeGraspGuard,
    _FakeLowering,
    _FakePlanner,
    _FakeTracker,
    _SequenceObserver,
)


class _RecordingPlanner(_FakePlanner):
    """Records every `plan_transfer` call so tests can verify re-observed targets and yaw alignment."""

    def __init__(self) -> None:
        super().__init__(np.array([0.02, -0.08, 0.495]), np.array([0.02, 0.0, 0.52]))
        self.transfer_calls: list[dict[str, Any]] = []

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
    ) -> Any:
        self.transfer_calls.append(
            {
                "object_id": object_id,
                "cube_xyz": cube_pose_world.position.copy(),
                "target_xyz": target_pose_world.position.copy(),
                "carry_z": carry_z_world_m,
                "target_yaw_rad": target_yaw_rad,
                "support_id": support_id,
            }
        )
        return super().plan_transfer(
            cube_pose_world,
            target_pose_world,
            q_start,
            object_id=object_id,
            open_rad=open_rad,
            grasp_rad=grasp_rad,
            carry_z_world_m=carry_z_world_m,
            target_yaw_rad=target_yaw_rad,
            support_id=support_id,
        )


def _stack_obs(
    cubes: dict[str, tuple[float, float, int, float]],
    *,
    side: float = 0.0254,
    table_z_mount: float = 0.00491,
) -> SceneObservation:
    """Build a multi-cube `SceneObservation` in `ROBOT_MOUNT` from `{id: (x, y, level, yaw)}`."""
    objs = tuple(
        DetectedObject(
            object_id=oid,
            pose=FramePose(
                FrameId.ROBOT_MOUNT,
                Pose.euler_z(yaw, [x, y, table_z_mount + (level + 0.5) * side]),
            ),
            side_m=side,
            source="fake",
            confidence=1.0,
            stack_level=level,
        )
        for oid, (x, y, level, yaw) in cubes.items()
    )
    return SceneObservation(
        objects=objs,
        zones={},
        base_from_camera=FramePose(FrameId.ROBOT_MOUNT, Pose.identity()),
        anchor_ids=(0, 6),
        timestamp_s=1.0,
    )


def _make_stack_ctx(obs_list: list[SceneObservation]) -> tuple[SkillContext, SkillKit, _RecordingPlanner, _SequenceObserver]:
    converter = FrameConverter(world_from_mount=Pose.euler_z(0.0, [-0.20, 0.0, 0.4775]))
    planner = _RecordingPlanner()
    observer = _SequenceObserver(obs_list)
    cfg = SkillConfig(
        table_z_world_m=0.4775 + 0.00491,
        close_steps=12,
        open_steps=12,
        settle_steps=1,
        hold_steps=2,
    )
    from rbe_501_so101.control.lowering_strategies import GuardedLoweringStrategy

    ctx = SkillContext(
        backend=_FakeBackend(),
        planner=planner,
        tracker=_FakeTracker(),
        grasp_guard=_FakeGraspGuard(confirm=True),
        lowering_factory=lambda rest_z: _FakeLowering(rest_z),
        anomaly=_FakeAnomaly(),
        observer=observer,
        collision_scene=_FakeCollisionPort(),
        abort=_FakeAbortToken(),
        converter=converter,
        config=cfg,
        lowering_strategy=GuardedLoweringStrategy(),
    )
    return ctx, SkillKit.default(), planner, observer


# ---------------------------------------------------------------------------
# 1. StackingTask Rung A / B / C & re-observation / topple abort unit tests
# ---------------------------------------------------------------------------


def test_stacking_task_rung_a_b_c_with_reobservation_and_yaw_alignment() -> None:
    """`StackingTask` runs Rung A (hover), Rung B (2-cube), and Rung C (3-cube re-observing level 1 before level 2)."""
    # Rung A: tower hover above cube_0
    obs_init = _stack_obs(
        {"cube_0": (0.22, 0.00, 0, 0.30), "cube_1": (0.22, -0.09, 0, 0.0), "cube_2": (0.22, 0.09, 0, 0.0)}
    )
    ctx_a, kit_a, _, _ = _make_stack_ctx([obs_init])
    res_a = StackingTask(skills=kit_a).run(ctx_a, rung=RungMode.HOVER)
    assert res_a.task == "stacking"
    assert res_a.success is True

    # Rung B: 2-cube stack (cube_1 onto cube_0)
    obs_after_1 = _stack_obs(
        {"cube_0": (0.22, 0.00, 0, 0.30), "cube_1": (0.222, 0.001, 1, 0.31), "cube_2": (0.22, 0.09, 0, 0.0)}
    )
    ctx_b, kit_b, planner_b, observer_b = _make_stack_ctx([obs_init, obs_after_1])
    res_b = StackingTask(skills=kit_b).run(ctx_b, rung=RungMode.PICK_LIFT)
    assert res_b.success is True
    assert len(planner_b.transfer_calls) == 1
    assert planner_b.transfer_calls[0]["object_id"] == "cube_1"
    assert planner_b.transfer_calls[0]["support_id"] == "cube_0"
    assert np.isclose(planner_b.transfer_calls[0]["target_yaw_rad"], 0.30)
    # Second observation must receive the updated WorldModel prior.
    assert observer_b.priors[1] is not None and isinstance(observer_b.priors[1], WorldModel)

    # Rung C: 3-cube stack — level 2 must target the RE-OBSERVED position & yaw of cube_1 (0.222, 0.001, yaw=0.31)!
    obs_after_2 = _stack_obs(
        {"cube_0": (0.22, 0.00, 0, 0.30), "cube_1": (0.222, 0.001, 1, 0.31), "cube_2": (0.223, 0.002, 2, 0.32)}
    )
    ctx_c, kit_c, planner_c, _ = _make_stack_ctx([obs_init, obs_after_1, obs_after_2])
    res_c = StackingTask(skills=kit_c).run(ctx_c, rung=RungMode.FULL)
    assert res_c.success is True
    assert len(planner_c.transfer_calls) == 2
    call2 = planner_c.transfer_calls[1]
    assert call2["object_id"] == "cube_2"
    assert call2["support_id"] == "cube_1"
    assert np.isclose(call2["target_yaw_rad"], 0.31)
    # Target XY in WORLD = mount_pos_x (-0.20) + 0.222 = 0.022, y = 0.001
    assert np.allclose(call2["target_xyz"][:2], [0.022, 0.001], atol=1e-4)
    assert res_c.metrics["stacked_levels"] == 2


def test_stacking_task_aborts_cleanly_when_tower_topples_between_levels() -> None:
    """If re-observation detects `cube_1` fell off `cube_0`, Rung C aborts before attempting level 2."""
    obs_init = _stack_obs(
        {"cube_0": (0.22, 0.00, 0, 0.0), "cube_1": (0.22, -0.09, 0, 0.0), "cube_2": (0.22, 0.09, 0, 0.0)}
    )
    obs_toppled = _stack_obs(
        {"cube_0": (0.22, 0.00, 0, 0.0), "cube_1": (0.25, -0.03, 0, 0.0), "cube_2": (0.22, 0.09, 0, 0.0)}
    )
    ctx, kit, planner, _ = _make_stack_ctx([obs_init, obs_toppled])
    res = StackingTask(skills=kit, cfg=StackingConfig(max_retries=0)).run(ctx, rung=RungMode.FULL)
    assert res.success is False
    assert "cube_1" in res.failure_reason
    # Must NOT have attempted level 2 after detecting topple!
    assert len(planner.transfer_calls) == 1


# ---------------------------------------------------------------------------
# 2. SO101StackReal-v0 RL environment & picklable factory tests
# ---------------------------------------------------------------------------


def test_stacking_env_139d_default_141d_opt_in_nominal_shield_and_rollout() -> None:
    """`SO101StackRealEnv` defaults to 139D, supports 141D opt-in, isolates nominal shield, and tracks base shift."""
    # Default 139D contract (compatible with 139D pick_place policies)
    env_139 = SO101StackRealEnv(rl_cfg=StackingRLConfig(randomize_dynamics=False))
    try:
        assert env_139.observation_space.shape == (139,)
        # Nominal shield isolation: safety monitor MUST NOT share backend.model!
        assert env_139._safety._model is not env_139.backend.model
        obs, _ = env_139.reset(seed=0)
        assert obs.shape == (139,)
        assert np.all(np.isfinite(obs))

        zero = np.zeros(5, dtype=np.float32)
        done = False
        steps = 0
        info: dict[str, Any] = {}
        while not done and steps < 500:
            obs, reward, terminated, truncated, info = env_139.step(zero)
            assert np.isfinite(reward)
            assert obs.shape == (139,)
            done = bool(terminated or truncated)
            steps += 1
        assert done
        assert "max_base_shift_mm" in info
        assert "mean_shield_alpha" in info
        assert "stacked_stable" in info
        assert info["grasped"] is True
        assert info["success"] is True, f"Nominal zero-action stack failed: {info}"
    finally:
        env_139.close()

    # Opt-in 141D stack_v1 ablation
    env_141 = SO101StackRealEnv(rl_cfg=StackingRLConfig(obs_schema=OBS_SCHEMA_STACK_V1, randomize_dynamics=False))
    try:
        assert env_141.observation_space.shape == (141,)
        obs141, _ = env_141.reset(seed=1)
        assert obs141.shape == (141,)
    finally:
        env_141.close()


def test_make_stacking_env_factory_is_picklable_for_subproc_vec_env() -> None:
    """`make_stacking_env()` returns a top-level picklable factory safe for `SubprocVecEnv`."""
    factory = make_stacking_env(rl_cfg=StackingRLConfig(randomize_dynamics=False), seed=7)
    restored = pickle.loads(pickle.dumps(factory))
    env = restored()
    try:
        assert env.observation_space.shape == (139,)
    finally:
        env.close()


# ---------------------------------------------------------------------------
# 3. TaskRegistry + Closed-loop multi-cube physics SIL + CLI smoke test
# ---------------------------------------------------------------------------


def test_stacking_registered_and_runs_closed_loop_physics_sil_rung_a_and_b(tmp_path: Path) -> None:
    """`"stacking"` is registered in `default_task_registry()` and executes physics SIL Rung A and Rung B."""
    registry = default_task_registry()
    assert "stacking" in registry.list_tasks()
    assert "pick_place" in registry.list_tasks()

    # Rung A via CLI smoke test
    cmd = [
        sys.executable,
        "scripts/runs/run_task.py",
        "--task",
        "stacking",
        "--rung",
        "a",
        "--sim",
        "--trials-dir",
        str(tmp_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    saved = list((tmp_path / "stacking").rglob("trial.json"))
    assert len(saved) == 1
    assert json.loads(saved[0].read_text(encoding="utf-8"))["task"] == "stacking"

    # Rung C (3-cube stack) in closed-loop multi-cube MuJoCo physics SIL!
    runner_c = build_task_runner("stacking", mode="sim", seed=0)
    try:
        res_c = runner_c.run(rung=RungMode.FULL)
        assert res_c.task == "stacking"
        assert res_c.success is True, f"Physics SIL 3-cube stack failed: {res_c.failure_reason} metrics={res_c.metrics}"
        assert res_c.metrics["stacked_levels"] == 2
    finally:
        runner_c.close()
