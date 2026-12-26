"""`PickPlaceTask`: Rungs A/B/C pick-and-place composed purely from `SkillKit` and `core/` protocols."""

from __future__ import annotations

from typing import Any

import numpy as np

from rbe_501_so101.core.enums import FailureCategory, SkillPhase, TaskName, WorkspaceZoneId
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.protocols import ResidualPolicy
from rbe_501_so101.core.types import (
    LocalizationError,
    PlanningError,
    RecoverableSkillFailure,
    RungCOutcome,
    RungMode,
    SafetyAbort,
    TaskTrialResult,
)
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.skills.recovery import RecoveryManager

TASK_NAME = TaskName.PICK_PLACE


class PickPlaceTask:
    """Single-cube pick-and-place orchestrator supporting Rungs A, B, and C with retries."""

    def __init__(
        self,
        *,
        skills: SkillKit | None = None,
        object_id: str = "cube_0",
        destination_zone: WorkspaceZoneId | str = WorkspaceZoneId.DESTINATION,
        calibration_provenance: dict[str, Any] | None = None,
        policy_info: dict[str, Any] | None = None,
    ) -> None:
        self._skills = skills or SkillKit.default()
        self._recovery = RecoveryManager(park=self._skills.park)
        self._object_id = object_id
        self._dest_zone = destination_zone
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
        """Run Rung A, B, or C with bounded recoverable retries and safe park exit."""
        success, final_xy_mm, failure_reason, failure_category, retries_used = self._run_attempts(
            ctx, rung=rung, policy=policy
        )
        return TaskTrialResult(
            task=TASK_NAME,
            rung=rung,
            success=success,
            failure_reason="" if success else failure_reason,
            failure_category=FailureCategory.NONE if success else failure_category,
            retries_used=min(retries_used, ctx.config.max_retries),
            final_xy_error_mm=final_xy_mm,
            observations=tuple(ctx.observations),
            transitions=tuple(ctx.transitions),
            anomalies=ctx.serialize_anomalies(),
            steps=tuple(ctx.steps),
            policy_info=self._policy_info,
            calibration_provenance=self._provenance,
        )

    def _run_attempts(
        self,
        ctx: SkillContext,
        *,
        rung: RungMode,
        policy: ResidualPolicy | None,
    ) -> tuple[bool, float | None, str, FailureCategory, int]:
        """Execute bounded retry loop returning `(success, final_xy_mm, reason, category, retries)`."""
        retries_used = 0
        failure_reason = ""
        failure_category = FailureCategory.NONE
        final_xy_mm: float | None = None
        for attempt in range(ctx.config.max_retries + 1):
            try:
                success, final_xy_mm, failure_reason = self._execute_rung(ctx, rung=rung, policy=policy)
                return success, final_xy_mm, failure_reason, failure_category, retries_used
            except (RecoverableSkillFailure, PlanningError) as exc:
                failure_reason, failure_category, retries_used = str(exc), exc.category, attempt + 1
                if self._recovery.recover(ctx).parked_closed:
                    break
            except LocalizationError as exc:
                failure_reason, failure_category = str(exc), exc.category
                self._recovery.recover(ctx)
                break
            except SafetyAbort as exc:
                failure_reason, failure_category = f"safety_abort: {exc}", exc.category
                break
        return False, final_xy_mm, failure_reason, failure_category, retries_used

    def _execute_rung(
        self,
        ctx: SkillContext,
        *,
        rung: RungMode,
        policy: ResidualPolicy | None,
    ) -> tuple[bool, float | None, str]:
        """Dispatch one attempt of Rung A, B, or C and return `(success, final_xy_mm, reason)`."""
        if rung is RungMode.HOVER:
            self._run_rung_a(ctx)
            return True, None, ""
        if rung is RungMode.PICK_LIFT:
            self._run_rung_b(ctx, policy=policy)
            return True, None, ""
        outcome = self._run_rung_c(ctx, policy=policy)
        reason = ""
        if not outcome.success and outcome.final_xy_error_mm is not None:
            reason = f"xy_error_{outcome.final_xy_error_mm:.2f}mm_exceeds_tol"
        return outcome.success, outcome.final_xy_error_mm, reason

    def _run_rung_a(self, ctx: SkillContext) -> None:
        """Rung A: `Park -> Observe -> Hover -> Park`."""
        self._skills.park.run(ctx)
        self._skills.observe.run(ctx, required_visible_objects=(self._object_id,))
        cube = ctx.world.get(self._object_id)
        cube_world = cube.pose.pose
        q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
        hover_seg = ctx.planner.plan_hover_world(
            cube_world.position,
            cube_world.yaw,
            q_start,
            ctx.config.open_rad,
            hover_clearance_m=ctx.config.hover_clearance_m,
        )
        ctx.track_segment(hover_seg, phase_name="hover", policy=None, is_grasped=False)
        self._skills.park.run(ctx)

    def _run_rung_b(self, ctx: SkillContext, *, policy: ResidualPolicy | None) -> None:
        """Rung B: `Park -> Observe -> Pick -> Hold -> Lower-back -> Release -> Retreat -> Park`."""
        self._skills.park.run(ctx)
        self._skills.observe.run(ctx, required_visible_objects=(self._object_id,))
        cube = ctx.world.get(self._object_id)
        cube_world = cube.pose.pose
        pick_out = self._skills.pick.run(ctx, target=cube, policy=policy)
        self._hold_in_place(ctx, pick_out.lift_state.q_cmd[:5])
        self._skills.place.run(
            ctx,
            object_id=self._object_id,
            target_pose_world=cube_world,
            support_z_world_m=ctx.config.table_z_world_m,
            policy=policy,
            jaw_axis_world=pick_out.jaw_axis_world,
        )
        self._skills.park.run(ctx)

    def _run_rung_c(self, ctx: SkillContext, *, policy: ResidualPolicy | None) -> RungCOutcome:
        """Rung C: `Park -> Observe -> plan_transfer -> Pick -> Place -> Park -> Observe verify`."""
        self._skills.park.run(ctx)
        obs1 = self._skills.observe.run(
            ctx,
            required_visible_objects=(self._object_id,),
            required_zones=(self._dest_zone,),
        )
        cube = ctx.world.get(self._object_id)
        cube_world = cube.pose.pose
        dest_world = ctx.converter.to_world(obs1.observation.zones[self._dest_zone]).pose
        target_world = Pose.euler_z(
            dest_world.yaw,
            [dest_world.position[0], dest_world.position[1], ctx.config.table_z_world_m + cube.side_m / 2.0],
        )
        q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
        carry_z = max(float(cube_world.position[2]), float(target_world.position[2])) + ctx.config.carry_clearance_m
        transfer = ctx.planner.plan_transfer(
            cube_world,
            target_world,
            q_start,
            object_id=self._object_id,
            open_rad=ctx.config.open_rad,
            grasp_rad=ctx.config.grasp_rad,
            carry_z_world_m=carry_z,
        )
        self._skills.pick.run(ctx, target=cube, policy=policy, plan=transfer.pick)
        self._skills.place.run(
            ctx,
            object_id=self._object_id,
            target_pose_world=target_world,
            support_z_world_m=ctx.config.table_z_world_m,
            policy=policy,
            plan=transfer.place,
        )
        self._skills.park.run(ctx)
        self._skills.observe.run(ctx, required_visible_objects=(self._object_id,))
        final_cube = ctx.world.get(self._object_id).pose.pose
        xy_err_m = float(np.linalg.norm(final_cube.position[:2] - target_world.position[:2]))
        return RungCOutcome(success=xy_err_m <= ctx.config.xy_success_tol_m, final_xy_error_mm=xy_err_m * 1000.0)

    def _hold_in_place(self, ctx: SkillContext, arm_cmd: np.ndarray) -> None:
        """Hold lifted cube statically for `hold_steps` ticks while checking slip."""
        ctx.transition(SkillPhase.HOLD, "verify_grasp_retention")
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        for idx in range(ctx.config.hold_steps):
            ctx.abort.check()
            delta = np.clip(arm_cmd - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(ctx.config.grasp_rad)
            state = ctx.step_and_trace(phase_step=idx + 1, phase_budget=ctx.config.hold_steps, is_grasped=True)
            jaw_pct = float(ctx.backend.gripper_pct_from_rad(state.gripper_qpos))
            if not ctx.grasp_guard.check_retained(jaw_pct):
                raise RecoverableSkillFailure(
                    f"Slip detected during hold (jaw={jaw_pct:.1f}%)",
                    category=FailureCategory.CARRY_SLIP,
                )
