"""`PlaceSkill`: carry, exempt support, delegate lowering, single-owner relax, verified release, retreat."""

from __future__ import annotations

import numpy as np

from rbe_501_so101.core.enums import FailureCategory, SkillPhase
from rbe_501_so101.core.geometry import FrameId, FramePose, Pose
from rbe_501_so101.core.protocols import ResidualPolicy
from rbe_501_so101.core.step_helpers import zero_stress_relax_delta
from rbe_501_so101.core.types import PlacePlan, RecoverableSkillFailure, RobotState, TrackingContext
from rbe_501_so101.tasks.skills.context import PlaceOutcome, SkillContext


class PlaceSkill:
    """Execute a pre-validated `PlacePlan` (or standalone place) with injected `LoweringStrategy`."""

    def run(
        self,
        ctx: SkillContext,
        *,
        object_id: str,
        target_pose_world: Pose,
        support_z_world_m: float,
        policy: ResidualPolicy | None = None,
        plan: PlacePlan | None = None,
        jaw_axis_world: np.ndarray | None = None,
        support_id: str | None = None,
        target_level: int = 0,
    ) -> PlaceOutcome:
        """Carry -> exempt support -> lower -> relax -> verify open -> commit world -> retreat."""
        ctx.abort.check()
        if ctx.lowering_strategy is None:
            raise RuntimeError("SkillContext.lowering_strategy must be configured before PlaceSkill.run()")
        place_plan = plan if plan is not None else self._plan_standalone(
            ctx, target_pose_world, jaw_axis_world, support_id
        )
        track_ctx = TrackingContext(support_top_z_m=float(support_z_world_m), target_level=int(target_level))
        ctx.track_segment(
            place_plan.carry,
            phase_name=SkillPhase.CARRY,
            policy=policy,
            is_grasped=True,
            check_slip=True,
            context=track_ctx,
        )

        exempt = frozenset({support_id}) if support_id is not None else frozenset()
        ctx.sync_collision_scene(exempt_object_ids=exempt)
        try:
            trigger_reason = ctx.lowering_strategy.lower(
                ctx,
                place_plan,
                target_pose_world=target_pose_world,
                support_z_world_m=support_z_world_m,
                context=track_ctx,
            )
            self._zero_stress_relax(ctx, reason=trigger_reason)
            self._open_jaw(ctx)
            placed_fp = FramePose(FrameId.WORLD, target_pose_world)
            if object_id in ctx.world.objects:
                ctx.commit_world(
                    ctx.world.mark_placed(object_id, placed_fp, support_id=support_id),
                    exempt_object_ids=exempt | {object_id},
                )
            retreat_state = ctx.track_segment(
                place_plan.retreat,
                phase_name=SkillPhase.RETREAT,
                policy=None,
                is_grasped=False,
            )
        finally:
            ctx.sync_collision_scene()

        return PlaceOutcome(
            object_id=object_id,
            retreat_state=retreat_state,
            released=True,
            trigger_reason=trigger_reason,
        )

    def _plan_standalone(
        self,
        ctx: SkillContext,
        target_pose_world: Pose,
        jaw_axis_world: np.ndarray | None,
        support_id: str | None,
    ) -> PlacePlan:
        """Build a standalone `PlacePlan` from the current robot state."""
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        start_xyz = ctx.planner.pinch_forward(state.qpos)
        axis = np.array([1.0, 0.0, 0.0]) if jaw_axis_world is None else jaw_axis_world
        carry_z = max(float(start_xyz[2]), float(target_pose_world.position[2])) + ctx.config.carry_clearance_m
        return ctx.planner.plan_place(
            start_xyz,
            axis,
            target_pose_world.position,
            state.qpos,
            grasp_rad=ctx.config.grasp_rad,
            open_rad=ctx.config.open_rad,
            carry_z_world_m=carry_z,
            target_yaw_rad=target_pose_world.yaw,
            support_id=support_id,
        )

    def _zero_stress_relax(self, ctx: SkillContext, *, reason: str) -> RobotState:
        """Single owner of zero-stress relax executed unconditionally after every lowering strategy."""
        ctx.transition(SkillPhase.LOWER_RELAXED, reason or "zero_stress_relax")
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        for idx in range(ctx.config.relax_steps):
            ctx.abort.check()
            delta = zero_stress_relax_delta(state.arm_qpos, state.arm_q_cmd, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(ctx.config.grasp_rad)
            state = ctx.step_and_trace(
                phase_step=idx + 1,
                phase_budget=ctx.config.relax_steps,
                is_grasped=True,
            )
        return state

    def _open_jaw(self, ctx: SkillContext) -> RobotState:
        """Open the jaw smoothly while holding the arm stationary and verify encoder reached `open_rad`."""
        ctx.transition(SkillPhase.RELEASE, "open_jaw")
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        arm_hold = state.arm_q_cmd.copy()
        for idx in range(ctx.config.open_steps):
            ctx.abort.check()
            delta = np.clip(arm_hold - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(ctx.config.open_rad)
            state = ctx.step_and_trace(phase_step=idx + 1, phase_budget=ctx.config.open_steps, is_grasped=False)
        tol = ctx.config.feedforward_grasp.jaw_open_verify_tol_rad
        if abs(state.gripper_qpos - ctx.config.open_rad) > tol:
            raise RecoverableSkillFailure(
                f"jaw_failed_to_open_before_retreat (q={state.gripper_qpos:.3f}, target={ctx.config.open_rad:.3f})",
                category=FailureCategory.JAW_OPEN_FAILED,
            )
        return state
