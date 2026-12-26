"""Injectable `LoweringStrategy` implementations living in Layer 3 (`tasks/skills/`)."""

from __future__ import annotations

import numpy as np

from rbe_501_so101.core.config import ARM_DOF
from rbe_501_so101.core.enums import FailureCategory, LoweringStatus, SkillPhase
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.types import PlacePlan, RecoverableSkillFailure, TrackingContext
from rbe_501_so101.tasks.skills.context import SkillContext

_Z_SOLVE_EPS_M = 1e-9


class GuardedLoweringStrategy:
    """Tracks `lower_approach` then runs proprioceptive guarded descent with slip & height guards."""

    def lower(
        self,
        ctx: SkillContext,
        place_plan: PlacePlan,
        *,
        target_pose_world: Pose,
        support_z_world_m: float,
        context: TrackingContext,
    ) -> str:
        """Descend with `held=True` IK and downward gravity FF until touchdown or safe timeout."""
        ctx.track_segment(
            place_plan.lower_approach,
            phase_name=SkillPhase.LOWER_APPROACH,
            is_grasped=True,
            check_slip=True,
            context=context,
        )
        return self._guarded_descend(ctx, place_plan, target_pose_world, support_z_world_m)

    def _guarded_descend(
        self,
        ctx: SkillContext,
        place_plan: PlacePlan,
        target_pose_world: Pose,
        support_z_world_m: float,
    ) -> str:
        """Run pure-detector guarded descent loop, guarding grasp retention and `TIMEOUT` height."""
        ctx.transition(SkillPhase.LOWER_GUARDED, "proprioceptive_touchdown_search")
        rest_z = float(support_z_world_m) + ctx.config.cube_side_m / 2.0
        ff_cfg = ctx.config.feedforward_grasp
        ff_scale = float(ff_cfg.downward_gravity_ff_scale)
        controller = ctx.lowering_factory(rest_z)
        state = ctx.last_state if ctx.last_state is not None else ctx.backend.step()
        z_cmd = float(place_plan.lower_approach.waypoints_xyz[-1][2])
        q_goal = self._solve_at_z(ctx, target_pose_world, z_cmd, place_plan.jaw_axis_dest, state.qpos)
        last_solved_z = z_cmd
        for idx in range(ctx.config.lower_max_steps):
            ctx.abort.check()
            z_actual = float(ctx.planner.pinch_forward(state.qpos, held=True)[2])
            q_ff = ctx.planner.apply_gravity_ff(q_goal, scale=ff_scale)
            z_eff_cmd = float(ctx.planner.pinch_forward(q_ff, held=True)[2])
            max_speed = float(np.max(np.abs(state.arm_qvel)))
            decision = controller.step(z_cmd, z_actual, max_speed, z_eff_cmd_m=z_eff_cmd)
            if decision.status is LoweringStatus.READY_TO_RELEASE:
                return str(decision.trigger_reason)
            if decision.status is LoweringStatus.TIMEOUT:
                self._check_timeout_height(z_actual, rest_z, ff_cfg.release_timeout_max_z_err_m)
                return str(decision.trigger_reason)
            next_z = float(decision.next_z_cmd_m)
            if abs(next_z - last_solved_z) > _Z_SOLVE_EPS_M:
                q_goal = self._solve_at_z(ctx, target_pose_world, next_z, place_plan.jaw_axis_dest, q_goal)
                q_ff = ctx.planner.apply_gravity_ff(q_goal, scale=ff_scale)
                last_solved_z = next_z
            z_cmd = next_z
            delta = np.clip(q_ff[:ARM_DOF] - state.arm_q_cmd, -ctx.config.arm_step_rad, ctx.config.arm_step_rad)
            ctx.backend.apply_delta(delta)
            ctx.backend.set_gripper_rad(ctx.config.grasp_rad)
            state = ctx.step_and_trace(
                phase_step=idx + 1,
                phase_budget=ctx.config.lower_max_steps,
                is_grasped=True,
            )
            self._check_slip(ctx, state.gripper_qpos)
        z_final = float(ctx.planner.pinch_forward(state.qpos, held=True)[2])
        self._check_timeout_height(z_final, rest_z, ff_cfg.release_timeout_max_z_err_m)
        return "lower_max_steps"

    @staticmethod
    def _solve_at_z(ctx: SkillContext, target: Pose, z_cmd: float, axis: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
        """Solve closed-jaw (`held=True`) IK at `(target.x, target.y, z_cmd)`."""
        xyz = np.array([target.position[0], target.position[1], z_cmd], dtype=float)
        return ctx.planner.solve_cartesian_q(xyz, axis, q_seed, ctx.config.grasp_rad, held=True)

    @staticmethod
    def _check_slip(ctx: SkillContext, gripper_qpos: float) -> None:
        """Abort with `CARRY_SLIP` if jaw telemetry shows the cube slipped during lowering."""
        jaw_pct = float(ctx.backend.gripper_pct_from_rad(gripper_qpos))
        if not ctx.grasp_guard.check_retained(jaw_pct):
            ctx.mark_held_dropped()
            raise RecoverableSkillFailure(
                f"Carry slip detected during lower_guarded (jaw={jaw_pct:.1f}%)",
                category=FailureCategory.CARRY_SLIP,
            )

    @staticmethod
    def _check_timeout_height(z_actual: float, rest_z: float, max_z_err_m: float) -> None:
        """Refuse jaw release when lowering timed out above the safe surface band."""
        if (z_actual - rest_z) > max_z_err_m:
            raise RecoverableSkillFailure(
                f"guarded_lower_timeout_above_surface (z_err={(z_actual - rest_z) * 1000.0:.1f} mm)",
                category=FailureCategory.LOWER_TIMEOUT_HIGH,
            )


class TrajectoryLoweringStrategy:
    """Tracks `place_plan.lower_full` through `SegmentTracker` with live slip protection."""

    def lower(
        self,
        ctx: SkillContext,
        place_plan: PlacePlan,
        *,
        target_pose_world: Pose,
        support_z_world_m: float,
        context: TrackingContext,
    ) -> str:
        """Track the full pre-planned vertical lowering segment with live `TrackingContext`."""
        del target_pose_world, support_z_world_m
        ctx.track_segment(
            place_plan.lower_full,
            phase_name=SkillPhase.LOWER,
            is_grasped=True,
            check_slip=True,
            context=context,
        )
        return "rl_lower_full"
