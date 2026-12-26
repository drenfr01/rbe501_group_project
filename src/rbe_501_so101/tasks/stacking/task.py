"""`StackingTask`: Rungs A/B/C multi-cube stacking reading `WORLD`-only `ctx.world` everywhere."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from rbe_501_so101.core.enums import FailureCategory, TaskName
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.protocols import ResidualPolicy
from rbe_501_so101.core.types import (
    LevelStabilityVerdict,
    LocalizationError,
    PlanningError,
    RecoverableSkillFailure,
    RungMode,
    SafetyAbort,
    SafetyAbortSeverity,
    StackLevelOutcome,
    StackRunOutcome,
    TaskTrialResult,
)
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.skills.recovery import RecoveryManager
from rbe_501_so101.tasks.stacking.config import StackingConfig

TASK_NAME = TaskName.STACKING


@dataclass(frozen=True, slots=True)
class _TaskRungResult:
    """Typed result of executing one stacking task rung."""

    success: bool
    final_xy_error_mm: float | None = None
    failure_reason: str = ""
    failure_category: FailureCategory = FailureCategory.NONE
    retries_used: int = 0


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
        self._recovery = RecoveryManager(park=self._skills.park)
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
        metrics: dict[str, Any] = {
            "stacked_levels": 0,
            "level_errors_mm": [],
            "base_shift_measured": None,
            "base_shift_mm": None,
        }
        del policy
        res = self._execute_task_rung(ctx, rung=rung, metrics=metrics)
        return TaskTrialResult(
            task=TASK_NAME,
            rung=rung,
            success=res.success,
            failure_reason="" if res.success else res.failure_reason,
            failure_category=FailureCategory.NONE if res.success else res.failure_category,
            retries_used=res.retries_used,
            final_xy_error_mm=res.final_xy_error_mm,
            observations=tuple(ctx.observations),
            transitions=tuple(ctx.transitions),
            anomalies=ctx.serialize_anomalies(),
            steps=tuple(ctx.steps),
            policy_info=self._policy_info,
            calibration_provenance=self._provenance,
            metrics=metrics,
        )

    def _execute_task_rung(
        self,
        ctx: SkillContext,
        *,
        rung: RungMode,
        metrics: dict[str, Any],
    ) -> _TaskRungResult:
        """Dispatch the requested stacking rung and classify any failure safely."""
        try:
            if rung is RungMode.HOVER:
                self._run_rung_a(ctx)
                return _TaskRungResult(success=True)
            target_levels = 1 if rung is RungMode.PICK_LIFT else (self._cfg.max_stack_height - 1)
            run_outcome = self._run_stack_levels(ctx, target_levels=target_levels, metrics=metrics)
            final_xy = run_outcome.level_errors_mm[-1] if run_outcome.level_errors_mm else None
            cat = FailureCategory.NONE if run_outcome.success else run_outcome.failure_category
            return _TaskRungResult(
                success=run_outcome.success,
                final_xy_error_mm=final_xy,
                failure_reason=run_outcome.failure_reason,
                failure_category=cat,
                retries_used=run_outcome.retries_used,
            )
        except (RecoverableSkillFailure, PlanningError, LocalizationError) as exc:
            self._recovery.recover(ctx)
            return _TaskRungResult(False, None, str(exc), exc.category, 0)
        except SafetyAbort as exc:
            if exc.severity is SafetyAbortSeverity.SOFT:
                self._recovery.recover(ctx)
            return _TaskRungResult(False, None, f"safety_abort: {exc}", exc.category, 0)

    def _run_rung_a(self, ctx: SkillContext) -> None:
        """Rung A (Tower Hover): `Park -> Observe -> Hover above base cube + N * side -> Park`."""
        base_id = self._cfg.cube_ids[0]
        self._skills.park.run(ctx)
        self._skills.observe.run(ctx, required_visible_objects=(base_id,))
        base = ctx.world.get(base_id)
        tower_top = base.pose.position.copy()
        tower_top[2] = ctx.config.table_z_world_m + self._cfg.max_stack_height * base.side_m
        q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
        t0 = time.perf_counter()
        hover_seg = ctx.planner.plan_hover_world(
            tower_top,
            base.pose.yaw,
            q_start,
            ctx.config.open_rad,
            hover_clearance_m=ctx.config.hover_clearance_m,
        )
        ctx.plan_ms += (time.perf_counter() - t0) * 1000.0
        ctx.track_segment(hover_seg, phase_name="hover", is_grasped=False)
        self._skills.park.run(ctx)

    def _run_stack_levels(
        self,
        ctx: SkillContext,
        *,
        target_levels: int,
        metrics: dict[str, Any],
    ) -> StackRunOutcome:
        """Sequentially stack `level = 1 .. target_levels`, reading `ctx.world` after every observe."""
        cube_ids = self._cfg.cube_ids
        self._skills.park.run(ctx)
        self._skills.observe.run(ctx, required_visible_objects=cube_ids[: target_levels + 1])
        base_init_xy = ctx.world.get(cube_ids[0]).pose.position[:2].copy()
        retries_used = 0
        level_errors: list[float] = []

        for level in range(1, target_levels + 1):
            support_id = cube_ids[level - 1]
            top_id = cube_ids[level]
            level_outcome = self._stack_one_level(
                ctx,
                level=level,
                support_id=support_id,
                top_id=top_id,
                base_init_xy=base_init_xy,
                metrics=metrics,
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
                    failure_category=level_outcome.failure_category,
                )
            metrics["stacked_levels"] = level
        return StackRunOutcome(
            success=True,
            failure_reason="",
            stacked_levels=target_levels,
            level_errors_mm=tuple(level_errors),
            retries_used=retries_used,
            failure_category=FailureCategory.NONE,
        )

    def _stack_one_level(
        self,
        ctx: SkillContext,
        *,
        level: int,
        support_id: str,
        top_id: str,
        base_init_xy: np.ndarray,
        metrics: dict[str, Any],
    ) -> StackLevelOutcome:
        """Plan, pick, place, park, and re-observe one stacking level reading `ctx.world`."""
        retries = 0
        last_cat = FailureCategory.NONE
        for attempt in range(self._cfg.max_retries + 1):
            try:
                support_obj = ctx.world.get(support_id)
                top_obj = ctx.world.get(top_id)
                support_world = support_obj.pose.pose
                top_world = top_obj.pose.pose
                side = top_obj.side_m
                support_top_z = ctx.config.table_z_world_m + level * side
                target_world = Pose.euler_z(
                    support_world.yaw,
                    [support_world.position[0], support_world.position[1], support_top_z + side / 2.0],
                )
                carry_z = max(float(top_world.position[2]), float(target_world.position[2])) + self._cfg.carry_clearance_m
                q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
                t0 = time.perf_counter()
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
                ctx.plan_ms += (time.perf_counter() - t0) * 1000.0
                self._skills.pick.run(ctx, target=top_obj, plan=transfer.pick)
                self._skills.place.run(
                    ctx,
                    object_id=top_id,
                    target_pose_world=target_world,
                    support_z_world_m=support_top_z,
                    plan=transfer.place,
                    support_id=support_id,
                    target_level=level,
                )
                self._skills.park.run(ctx)
                self._skills.observe.run(
                    ctx,
                    required_visible_objects=(top_id,),
                    required_objects=(support_id,),
                    allow_occluded_objects=frozenset({support_id}),
                )
                verdict = self._verify_level_stability(
                    ctx,
                    level=level,
                    support_id=support_id,
                    top_id=top_id,
                    base_init_xy=base_init_xy,
                    metrics=metrics,
                )
                return self._outcome_from_verdict(verdict, retries)
            except (RecoverableSkillFailure, PlanningError) as exc:
                retries += 1
                last_cat = exc.category
                if self._recovery.recover(ctx).parked_closed or attempt >= self._cfg.max_retries:
                    return StackLevelOutcome(False, f"level_{level}_{top_id}: {exc}", None, retries, last_cat)
                self._skills.observe.run(
                    ctx,
                    required_visible_objects=(top_id,),
                    required_objects=(support_id,),
                    allow_occluded_objects=frozenset({support_id}),
                )
        return StackLevelOutcome(False, f"level_{level}_{top_id}_exhausted", None, retries, last_cat)

    @staticmethod
    def _outcome_from_verdict(verdict: LevelStabilityVerdict, retries: int) -> StackLevelOutcome:
        """Convert a post-placement `LevelStabilityVerdict` into a typed `StackLevelOutcome`."""
        cat = FailureCategory.NONE if verdict.stable else FailureCategory.TOWER_TOPPLE
        return StackLevelOutcome(verdict.stable, verdict.reason, verdict.xy_error_mm, retries, cat)

    def _verify_level_stability(
        self,
        ctx: SkillContext,
        *,
        level: int,
        support_id: str,
        top_id: str,
        base_init_xy: np.ndarray,
        metrics: dict[str, Any],
    ) -> LevelStabilityVerdict:
        """Check post-placement tower integrity from `ctx.world`, gating base-shift on visibility."""
        support_w = ctx.world.get(support_id).pose.pose
        top_obj = ctx.world.get(top_id)
        top_w = top_obj.pose.pose
        xy_err_m = float(np.linalg.norm(top_w.position[:2] - support_w.position[:2]))
        expected_z = ctx.config.table_z_world_m + (level + 0.5) * top_obj.side_m
        z_err_m = abs(float(top_w.position[2]) - expected_z)
        base_id = self._cfg.cube_ids[0]
        if base_id in ctx.world.objects and ctx.world.objects[base_id].is_visible:
            base_shift_m = float(np.linalg.norm(ctx.world.get(base_id).pose.position[:2] - base_init_xy))
            metrics["base_shift_measured"] = True
            metrics["base_shift_mm"] = base_shift_m * 1000.0
            if base_shift_m > self._cfg.tower_shift_abort_m:
                return LevelStabilityVerdict(False, f"{top_id}_shifted_base_tower", xy_err_m * 1000.0)
        else:
            metrics["base_shift_measured"] = False
            metrics["base_shift_mm"] = None
        if top_obj.stack_level < level or z_err_m > self._cfg.z_tol_m:
            return LevelStabilityVerdict(
                False, f"{top_id}_toppled_or_wrong_height(z_err={z_err_m * 1000:.1f}mm)", xy_err_m * 1000.0
            )
        if xy_err_m > self._cfg.xy_tol_m:
            return LevelStabilityVerdict(False, f"{top_id}_xy_err_{xy_err_m * 1000:.1f}mm_exceeds_tol", xy_err_m * 1000.0)
        return LevelStabilityVerdict(True, "", xy_err_m * 1000.0)
