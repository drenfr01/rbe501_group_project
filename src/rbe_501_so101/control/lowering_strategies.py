"""Injectable `LoweringStrategy` implementations decoupling `PlaceSkill` from specific controllers."""

from __future__ import annotations

from typing import Any

import numpy as np

from rbe_501_so101.core.config import ARM_DOF
from rbe_501_so101.core.enums import FailureCategory, LoweringStatus, SkillPhase
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.types import PlacePlan, RecoverableSkillFailure, TrackingContext

_Z_SOLVE_EPS_M = 1e-9


def _call_pinch_fk(planner: Any, q: np.ndarray, *, held: bool) -> np.ndarray:
    """Call `pinch_forward(q, held=...)`, falling back cleanly for legacy 1-arg fakes."""
    try:
        return np.asarray(planner.pinch_forward(q, held=held), dtype=float)
    except TypeError:
        return np.asarray(planner.pinch_forward(q), dtype=float)


def _call_gravity_ff(planner: Any, q: np.ndarray, *, scale: float) -> np.ndarray:
    """Call `apply_gravity_ff(q, scale=...)`, falling back cleanly for legacy 1-arg fakes."""
    try:
        return np.asarray(planner.apply_gravity_ff(q, scale=scale), dtype=float)
    except TypeError:
        return np.asarray(planner.apply_gravity_ff(q), dtype=float)


def _call_solve_cartesian(
    planner: Any,
    xyz: np.ndarray,
    axis: np.ndarray,
    q_seed: np.ndarray,
    gripper_rad: float,
    *,
    held: bool,
) -> np.ndarray:
    """Call `solve_cartesian_q(..., held=...)`, falling back cleanly for legacy 4-arg fakes."""
    try:
        return np.asarray(planner.solve_cartesian_q(xyz, axis, q_seed, gripper_rad, held=held), dtype=float)
    except TypeError:
        return np.asarray(planner.solve_cartesian_q(xyz, axis, q_seed, gripper_rad), dtype=float)


class GuardedLoweringStrategy:
    """Tracks `lower_approach` then runs proprioceptive guarded descent with tick-accurate `z_eff_cmd_m`."""

    def lower(
        self,
        ctx: Any,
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
        ctx: Any,
        place_plan: PlacePlan,
        target_pose_world: Pose,
        support_z_world_m: float,
    ) -> str:
        """Run pure-detector guarded descent loop, guarding `TIMEOUT` release height."""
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
            z_actual = float(_call_pinch_fk(ctx.planner, state.qpos, held=True)[2])
            q_ff = _call_gravity_ff(ctx.planner, q_goal, scale=ff_scale)
            z_eff_cmd = float(_call_pinch_fk(ctx.planner, q_ff, held=True)[2])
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
                q_ff = _call_gravity_ff(ctx.planner, q_goal, scale=ff_scale)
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
        z_final = float(_call_pinch_fk(ctx.planner, state.qpos, held=True)[2])
        self._check_timeout_height(z_final, rest_z, ff_cfg.release_timeout_max_z_err_m)
        return "lower_max_steps"

    @staticmethod
    def _solve_at_z(ctx: Any, target: Pose, z_cmd: float, axis: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
        """Solve closed-jaw (`held=True`) IK at `(target.x, target.y, z_cmd)`."""
        xyz = np.array([target.position[0], target.position[1], z_cmd], dtype=float)
        return _call_solve_cartesian(ctx.planner, xyz, axis, q_seed, ctx.config.grasp_rad, held=True)

    @staticmethod
    def _check_timeout_height(z_actual: float, rest_z: float, max_z_err_m: float) -> None:
        """Refuse jaw release when lowering timed out above the safe surface band."""
        if (z_actual - rest_z) > max_z_err_m:
            raise RecoverableSkillFailure(
                f"guarded_lower_timeout_above_surface (z_err={(z_actual - rest_z) * 1000.0:.1f} mm)",
                category=FailureCategory.LOWER_TIMEOUT_HIGH,
            )


class TrajectoryLoweringStrategy:
    """Tracks `place_plan.lower_full` through `SegmentTracker` (used by RL / residual policies)."""

    def lower(
        self,
        ctx: Any,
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
            context=context,
        )
        return "rl_lower_full"
