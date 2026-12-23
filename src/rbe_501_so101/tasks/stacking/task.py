"""`StackingTask`: Rungs A/B/C multi-cube stacking composed purely from `SkillKit` and `core/` protocols."""

from __future__ import annotations

from typing import Any

import numpy as np

from rbe_501_so101.core.enums import TaskName
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.protocols import ResidualPolicy
from rbe_501_so101.core.types import (
    LevelStabilityVerdict,
    LocalizationError,
    PlanningError,
    RungMode,
    SafetyAbort,
    SceneObservation,
    StackLevelOutcome,
    StackRunOutcome,
    TaskTrialResult,
)
from rbe_501_so101.tasks.skills.context import RecoverableSkillFailure, SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.stacking.config import StackingConfig

TASK_NAME = TaskName.STACKING


class StackingTask:
    """Multi-cube stacking orchestrator supporting Rung A (hover), Rung B (2-cube), and Rung C (3-cube)."""

    def __init__(
        self,
        *,
        skills: SkillKit | None = None,
        cfg: StackingConfig = StackingConfig(),
        calibration_provenance: dict[str, Any] | None = None,
        policy_info: dict[str, Any] | None = None,
    ) -> None:
        self._skills = skills or SkillKit.default()
        self._cfg = cfg
        self._provenance = calibration_provenance
        self._policy_info = policy_info

    @property
    def name(self) -> str:
        """Canonical task name."""
        return TASK_NAME

    def run(
        self,
        ctx: SkillContext,
        *,
        rung: RungMode = RungMode.FULL,
        policy: ResidualPolicy | None = None,
    ) -> TaskTrialResult:
        """Execute Rung A (tower hover), Rung B (2-cube), or Rung C (3-cube with re-observation)."""
        failure_reason = ""
        success = False
        retries_used = 0
        metrics: dict[str, Any] = {"stacked_levels": 0, "level_errors_mm": []}
        final_xy_mm: float | None = None

        try:
            if rung is RungMode.HOVER:
                self._run_rung_a(ctx)
                success = True
            else:
                target_levels = 1 if rung is RungMode.PICK_LIFT else (self._cfg.max_stack_height - 1)
                run_outcome = self._run_stack_levels(
                    ctx, target_levels=target_levels, policy=policy, metrics=metrics
                )
                success = run_outcome.success
                failure_reason = run_outcome.failure_reason
                retries_used = run_outcome.retries_used
                final_xy_mm = run_outcome.level_errors_mm[-1] if run_outcome.level_errors_mm else None
        except (RecoverableSkillFailure, PlanningError, LocalizationError) as exc:
            failure_reason = str(exc)
            self._safe_park(ctx)
        except SafetyAbort as exc:
            failure_reason = f"safety_abort: {exc}"

        return TaskTrialResult(
            task=TASK_NAME,
            rung=rung,
            success=success,
            failure_reason="" if success else failure_reason,
            retries_used=retries_used,
            final_xy_error_mm=final_xy_mm,
            observations=tuple(ctx.observations),
            transitions=tuple(ctx.transitions),
            anomalies=ctx.serialize_anomalies(),
            steps=tuple(ctx.steps),
            policy_info=self._policy_info,
            calibration_provenance=self._provenance,
            metrics=metrics,
        )

    def _run_rung_a(self, ctx: SkillContext) -> None:
        """Rung A (Tower Hover): `Park -> Observe -> Hover above base cube + N * side -> Park`."""
        base_id = self._cfg.cube_ids[0]
        self._skills.park.run(ctx)
        obs = self._skills.observe.run(ctx, required_objects=(base_id,))
        base = obs.observation.object(base_id)
        base_world = ctx.converter.to_world(base.pose).pose
        tower_top = base_world.position.copy()
        tower_top[2] = ctx.config.table_z_world_m + self._cfg.max_stack_height * base.side_m
        q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
        hover_seg = ctx.planner.plan_hover_world(
            tower_top,
            base_world.yaw,
            q_start,
            ctx.config.open_rad,
            hover_clearance_m=ctx.config.hover_clearance_m,
        )
        ctx.track_segment(hover_seg, phase_name="hover", policy=None, is_grasped=False)
        self._skills.park.run(ctx)

    def _run_stack_levels(
        self,
        ctx: SkillContext,
        *,
        target_levels: int,
        policy: ResidualPolicy | None,
        metrics: dict[str, Any],
    ) -> StackRunOutcome:
        """Sequentially stack `level = 1 .. target_levels`, re-observing after every placement."""
        cube_ids = self._cfg.cube_ids
        self._skills.park.run(ctx)
        obs = self._skills.observe.run(ctx, required_objects=cube_ids[: target_levels + 1]).observation
        base_init_xy = ctx.converter.to_world(obs.object(cube_ids[0]).pose).pose.position[:2].copy()
        retries_used = 0
        level_errors: list[float] = []

        for level in range(1, target_levels + 1):
            support_id = cube_ids[level - 1]
            top_id = cube_ids[level]
            obs, level_outcome = self._stack_one_level(
                ctx,
                obs=obs,
                level=level,
                support_id=support_id,
                top_id=top_id,
                base_init_xy=base_init_xy,
                policy=policy,
            )
            retries_used += level_outcome.retries_used
            if level_outcome.xy_error_mm is not None:
                level_errors.append(level_outcome.xy_error_mm)
            metrics["level_errors_mm"].append(
                {"level": level, "object_id": top_id, "xy_mm": level_outcome.xy_error_mm}
            )
            if not level_outcome.success:
                return StackRunOutcome(
                    success=False,
                    failure_reason=level_outcome.failure_reason,
                    stacked_levels=level - 1,
                    level_errors_mm=tuple(level_errors),
                    retries_used=retries_used,
                )
            metrics["stacked_levels"] = level
        return StackRunOutcome(
            success=True,
            failure_reason="",
            stacked_levels=target_levels,
            level_errors_mm=tuple(level_errors),
            retries_used=retries_used,
        )

    def _stack_one_level(
        self,
        ctx: SkillContext,
        *,
        obs: SceneObservation,
        level: int,
        support_id: str,
        top_id: str,
        base_init_xy: np.ndarray,
        policy: ResidualPolicy | None,
    ) -> tuple[SceneObservation, StackLevelOutcome]:
        """Plan, pick, place, park, and re-observe one stacking level with clean topple detection."""
        retries = 0
        for attempt in range(self._cfg.max_retries + 1):
            try:
                support_obj = obs.object(support_id)
                top_obj = obs.object(top_id)
                support_world = ctx.converter.to_world(support_obj.pose).pose
                top_world = ctx.converter.to_world(top_obj.pose).pose
                side = top_obj.side_m
                support_top_z = ctx.config.table_z_world_m + level * side
                target_world = Pose.euler_z(
                    support_world.yaw,
                    [support_world.position[0], support_world.position[1], support_top_z + side / 2.0],
                )
                carry_z = max(float(top_world.position[2]), float(target_world.position[2])) + self._cfg.carry_clearance_m
                q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
                transfer = ctx.planner.plan_transfer(
                    top_world,
                    target_world,
                    q_start,
                    object_id=top_id,
                    open_rad=ctx.config.open_rad,
                    grasp_rad=ctx.config.grasp_rad,
                    carry_z_world_m=carry_z,
                    target_yaw_rad=support_world.yaw,
                    support_id=support_id,
                )
                self._skills.pick.run(ctx, target=top_obj, policy=policy, plan=transfer.pick)
                self._skills.place.run(
                    ctx,
                    object_id=top_id,
                    target_pose_world=target_world,
                    support_z_world_m=support_top_z,
                    policy=policy,
                    plan=transfer.place,
                    support_id=support_id,
                )
                self._skills.park.run(ctx)
                next_obs = self._skills.observe.run(ctx, required_objects=(support_id, top_id)).observation
                verdict = self._verify_level_stability(
                    ctx, next_obs, level=level, support_id=support_id, top_id=top_id, base_init_xy=base_init_xy
                )
                return next_obs, StackLevelOutcome(
                    success=verdict.stable,
                    failure_reason=verdict.reason,
                    xy_error_mm=verdict.xy_error_mm,
                    retries_used=retries,
                )
            except (RecoverableSkillFailure, PlanningError) as exc:
                retries += 1
                self._safe_park(ctx)
                if attempt >= self._cfg.max_retries:
                    return obs, StackLevelOutcome(False, f"level_{level}_{top_id}: {exc}", None, retries)
                obs = self._skills.observe.run(ctx, required_objects=(support_id, top_id)).observation
        return obs, StackLevelOutcome(False, f"level_{level}_{top_id}_exhausted", None, retries)

    def _verify_level_stability(
        self,
        ctx: SkillContext,
        obs: SceneObservation,
        *,
        level: int,
        support_id: str,
        top_id: str,
        base_init_xy: np.ndarray,
    ) -> LevelStabilityVerdict:
        """Check post-placement tower integrity, base shift, XY alignment, and Z stack height."""
        support_w = ctx.converter.to_world(obs.object(support_id).pose).pose
        top_obj = obs.object(top_id)
        top_w = ctx.converter.to_world(top_obj.pose).pose
        xy_err_m = float(np.linalg.norm(top_w.position[:2] - support_w.position[:2]))
        expected_z = ctx.config.table_z_world_m + (level + 0.5) * top_obj.side_m
        z_err_m = abs(float(top_w.position[2]) - expected_z)
        base_id = self._cfg.cube_ids[0]
        if base_id in {o.object_id for o in obs.objects}:
            base_now_xy = ctx.converter.to_world(obs.object(base_id).pose).pose.position[:2]
            if float(np.linalg.norm(base_now_xy - base_init_xy)) > self._cfg.tower_shift_abort_m:
                return LevelStabilityVerdict(False, f"{top_id}_shifted_base_tower", xy_err_m * 1000.0)
        if top_obj.stack_level < level or z_err_m > self._cfg.z_tol_m:
            return LevelStabilityVerdict(
                False, f"{top_id}_toppled_or_wrong_height(z_err={z_err_m * 1000:.1f}mm)", xy_err_m * 1000.0
            )
        if xy_err_m > self._cfg.xy_tol_m:
            return LevelStabilityVerdict(False, f"{top_id}_xy_err_{xy_err_m * 1000:.1f}mm_exceeds_tol", xy_err_m * 1000.0)
        return LevelStabilityVerdict(True, "", xy_err_m * 1000.0)

    def _safe_park(self, ctx: SkillContext) -> None:
        """Attempt safe jaw open and park on recoverable failure."""
        try:
            self._skills.park.run(ctx, open_rad=ctx.config.open_rad)
        except SafetyAbort:
            return
