"""`PlaceSkill`: carry, exempt support obstacle, lower (guarded or RL), release, retreat, update world."""

from __future__ import annotations

import numpy as np

from rbe_501_so101.core.config import ARM_DOF
from rbe_501_so101.core.enums import LoweringStatus, SkillPhase
from rbe_501_so101.core.geometry import FrameId, FramePose, Pose
from rbe_501_so101.core.protocols import ResidualPolicy
from rbe_501_so101.core.types import PlacePlan, RobotState
from rbe_501_so101.tasks.skills.context import PlaceOutcome, SkillContext


class PlaceSkill:
    """Execute a pre-validated `PlacePlan` (or standalone place) with support exemption."""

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
    ) -> PlaceOutcome:
        """Carry -> exempt support -> lower (guarded or RL) -> open -> retreat -> update world."""
        ctx.abort.check()
        place_plan = plan if plan is not None else self._plan_standalone(
            ctx, target_pose_world, jaw_axis_world, support_id
        )
        ctx.track_segment(place_plan.carry, phase_name=SkillPhase.CARRY, policy=policy, is_grasped=True, check_slip=True)

        exempt = frozenset({support_id}) if support_id is not None else frozenset()
        ctx.sync_collision_scene(exempt_object_ids=exempt)
        try:
            trigger_reason = self._execute_lower(
                ctx,
                place_plan,
                target_pose_world=target_pose_world,
                support_z_world_m=support_z_world_m,
                policy=policy,
            )
            self._open_jaw(ctx)
            retreat_state = ctx.track_segment(
                place_plan.retreat,
                phase_name=SkillPhase.RETREAT,
                policy=None,
                is_grasped=False,
            )
        finally:
            placed_fp = FramePose(FrameId.WORLD, target_pose_world)
            if object_id in ctx.world.objects:
                ctx.world = ctx.world.mark_placed(object_id, placed_fp, support_id=support_id)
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

    def _execute_lower(
        self,
        ctx: SkillContext,
        place_plan: PlacePlan,
        *,
        target_pose_world: Pose,
        support_z_world_m: float,
        policy: ResidualPolicy | None,
    ) -> str:
        """Run RL `lower_full` when a policy is active, otherwise run proprioceptive guarded lowering."""
        if policy is not None:
            ctx.track_segment(place_plan.lower_full, phase_name=SkillPhase.LOWER, policy=policy, is_grasped=True)
            return "rl_lower_full"
        ctx.track_segment(
            place_plan.lower_approach,
            phase_name=SkillPhase.LOWER_APPROACH,
            policy=None,
            is_grasped=True,
            check_slip=True,
        )
        return self._guarded_lower(ctx, place_plan, target_pose_world, support_z_world_m)

    def _guarded_lower(
        self,
        ctx: SkillContext,
        place_plan: PlacePlan,
        target_pose_world: Pose,
        support_z_world_m: float,
    ) -> str:
        """Descend incrementally inside the guard window until touchdown or calibrated floor."""
        ctx.transition(SkillPhase.LOWER_GUARDED, "proprioceptive_touchdown_search")
        rest_z = float(support_z_world_m) + ctx.config.cube_side_m / 2.0
        controller = ctx.lowering_factory(rest_z)
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        z_cmd = float(place_plan.lower_approach.waypoints_xyz[-1][2])
        q_seed = state.qpos.copy()
        for idx in range(ctx.config.lower_max_steps):
            ctx.abort.check()
            z_actual = float(ctx.planner.pinch_forward(state.qpos)[2])
            max_speed = float(np.max(np.abs(state.arm_qvel)))
            decision = controller.step(z_cmd, z_actual, max_speed)
            if decision.status in (LoweringStatus.READY_TO_RELEASE, LoweringStatus.TIMEOUT):
                return str(decision.trigger_reason)
            z_cmd = float(decision.next_z_cmd_m)
            if decision.status is LoweringStatus.RELAXING:
                delta = np.clip(state.arm_qpos - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            else:
                xyz = np.array([target_pose_world.position[0], target_pose_world.position[1], z_cmd], dtype=float)
                q_goal = ctx.planner.solve_cartesian_q(xyz, place_plan.jaw_axis_dest, q_seed, ctx.config.grasp_rad)
                q_seed = q_goal
                q_ff = ctx.planner.apply_gravity_ff(q_goal)
                delta = np.clip(q_ff[:ARM_DOF] - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(ctx.config.grasp_rad)
            state = ctx.step_and_trace(
                phase_step=idx + 1,
                phase_budget=ctx.config.lower_max_steps,
                is_grasped=True,
            )
        return "lower_max_steps"

    def _open_jaw(self, ctx: SkillContext) -> RobotState:
        """Open the jaw smoothly while holding the arm stationary at touchdown."""
        ctx.transition(SkillPhase.RELEASE, "open_jaw")
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        arm_hold = state.arm_q_cmd.copy()
        for idx in range(ctx.config.open_steps):
            ctx.abort.check()
            delta = np.clip(arm_hold - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(ctx.config.open_rad)
            state = ctx.step_and_trace(phase_step=idx + 1, phase_budget=ctx.config.open_steps, is_grasped=False)
        return state
