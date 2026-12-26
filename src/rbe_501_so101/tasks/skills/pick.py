"""`PickSkill`: hover, descend, close jaw, confirm grasp, update `WorldModel`, and lift."""

from __future__ import annotations

from typing import Any

import numpy as np

from rbe_501_so101.core.config import ARM_DOF
from rbe_501_so101.core.enums import FailureCategory, SkillPhase
from rbe_501_so101.core.protocols import ResidualPolicy
from rbe_501_so101.core.types import (
    DetectedObject,
    GraspConfirmResult,
    PickPlan,
    RecoverableSkillFailure,
    RobotState,
    TrackedObject,
)
from rbe_501_so101.tasks.skills.context import PickOutcome, SkillContext


def _apply_gravity_ff_scaled(planner: Any, q_ref: np.ndarray, scale: float) -> np.ndarray:
    """Apply scaled gravity feedforward, supporting legacy 1-arg test fakes."""
    try:
        return np.asarray(planner.apply_gravity_ff(q_ref, scale=scale), dtype=float)
    except TypeError:
        return np.asarray(planner.apply_gravity_ff(q_ref), dtype=float)


class PickSkill:
    """Execute a pre-validated `PickPlan` (or standalone pick) and confirm grasp."""

    def run(
        self,
        ctx: SkillContext,
        *,
        target: DetectedObject | TrackedObject,
        policy: ResidualPolicy | None = None,
        plan: PickPlan | None = None,
        placement_hint: np.ndarray | None = None,
    ) -> PickOutcome:
        """Hover -> settle -> reset tracker -> descend -> close -> confirm -> commit world -> lift."""
        ctx.abort.check()
        pick_plan = plan if plan is not None else self._plan_standalone(ctx, target, placement_hint)
        ctx.grasp_guard.reset()
        ctx.sync_collision_scene(exempt_object_ids=frozenset({target.object_id}))

        ctx.track_segment(pick_plan.hover, phase_name=SkillPhase.HOVER, policy=None, is_grasped=False)
        settled = self._settle(ctx, pick_plan.hover.waypoints_q[-1])
        ctx.tracker.reset(settled.qpos, settled.q_cmd)
        ctx.track_segment(pick_plan.descend, phase_name=SkillPhase.DESCEND, policy=policy, is_grasped=False)

        grasp_result, closed_state = self._close_and_confirm(ctx, pick_plan.descend.waypoints_q[-1])
        if not grasp_result.confirmed:
            self._open_jaw(ctx, closed_state.arm_q_cmd)
            raise RecoverableSkillFailure(
                f"Grasp not confirmed for '{target.object_id}'",
                category=FailureCategory.GRASP_MISS,
            )

        ctx.commit_world(ctx.world.mark_picked(target.object_id))
        lift_state = ctx.track_segment(
            pick_plan.lift,
            phase_name=SkillPhase.LIFT,
            policy=policy,
            is_grasped=True,
            check_slip=True,
        )
        return PickOutcome(
            held_object_id=target.object_id,
            lift_state=lift_state,
            jaw_axis_world=pick_plan.jaw_axis_world.copy(),
        )

    def _plan_standalone(
        self,
        ctx: SkillContext,
        target: DetectedObject | TrackedObject,
        placement_hint: np.ndarray | None,
    ) -> PickPlan:
        """Build a standalone `PickPlan` when no joint `TransferPlan` was supplied."""
        cube_world = ctx.converter.to_world(target.pose).pose
        q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
        return ctx.planner.plan_pick(
            cube_world.position,
            cube_world.yaw,
            q_start,
            object_id=target.object_id,
            open_rad=ctx.config.open_rad,
            grasp_rad=ctx.config.grasp_rad,
            placement_hint=placement_hint,
        )

    def _settle(self, ctx: SkillContext, q_hold: np.ndarray) -> RobotState:
        """Hold hover pose briefly so structural vibration damps before descent."""
        ctx.transition(SkillPhase.SETTLE, "damp_hover_motion")
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        for idx in range(ctx.config.settle_steps):
            ctx.abort.check()
            q_ff = ctx.planner.apply_gravity_ff(q_hold)
            delta = np.clip(q_ff[:ARM_DOF] - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(float(q_hold[ARM_DOF]))
            state = ctx.step_and_trace(phase_step=idx + 1, phase_budget=ctx.config.settle_steps, is_grasped=False)
        return state

    def _close_and_confirm(self, ctx: SkillContext, q_grasp_arm: np.ndarray) -> tuple[GraspConfirmResult, RobotState]:
        """Close the gripper smoothly at downward FF scale and verify held-cube encoder feedback."""
        ctx.transition(SkillPhase.CLOSE, "close_jaw_and_confirm")
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        confirmed = False
        jaw_pct = float(ctx.backend.gripper_pct_from_rad(state.gripper_qpos))
        q_ff = _apply_gravity_ff_scaled(
            ctx.planner, q_grasp_arm, ctx.config.feedforward_grasp.downward_gravity_ff_scale
        )
        for idx in range(ctx.config.close_steps):
            ctx.abort.check()
            delta = np.clip(q_ff[:ARM_DOF] - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(ctx.config.grasp_rad)
            state = ctx.step_and_trace(phase_step=idx + 1, phase_budget=ctx.config.close_steps, is_grasped=confirmed)
            jaw_pct = float(ctx.backend.gripper_pct_from_rad(state.gripper_qpos))
            grip_load = self._gripper_load(ctx)
            if ctx.grasp_guard.update_confirm(jaw_pct, grip_load):
                confirmed = True
        return GraspConfirmResult(confirmed=confirmed, measured_pct=jaw_pct), state

    def _open_jaw(self, ctx: SkillContext, arm_cmd: np.ndarray) -> None:
        """Release the jaw in place after a rejected grasp before retrying."""
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        for idx in range(ctx.config.open_steps):
            ctx.abort.check()
            delta = np.clip(arm_cmd - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(ctx.config.open_rad)
            state = ctx.step_and_trace(phase_step=idx + 1, phase_budget=ctx.config.open_steps, is_grasped=False)

    @staticmethod
    def _gripper_load(ctx: SkillContext) -> float:
        """Extract gripper servo load fraction (or NaN if unavailable)."""
        status = ctx.backend.latest_status()
        if not status:
            return float("nan")
        return float(status[-1].load_fraction)
