"""Shared `RecoveryManager`: encoder-verified vertical escape + safe parking (Layer 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rbe_501_so101.core.enums import SkillPhase
from rbe_501_so101.core.types import ObjectStatus, PlanningError, RobotState, SafetyAbort
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.park import ParkSkill

_ESCAPE_RAMP_MAX_S = 1.0


@dataclass(frozen=True)
class RecoveryOutcome:
    """Result of one encoder-verified recovery park."""

    parked_closed: bool
    held_object_id: str | None
    state: RobotState | None


class RecoveryManager:
    """Single shared recovery handler checking gripper encoder truth and `WorldModel.held_object_id`."""

    def __init__(self, park: ParkSkill | None = None) -> None:
        self._park = park or ParkSkill()

    def recover(self, ctx: SkillContext) -> RecoveryOutcome:
        """Park open when empty-handed, or lift vertically and park CLOSED when holding a cube."""
        holding_id = ctx.world.held_object_id
        physically_holding = self._is_encoder_holding(ctx) or (holding_id is not None)
        jaw_target = ctx.config.grasp_rad if physically_holding else ctx.config.open_rad
        try:
            if physically_holding:
                self._vertical_escape_if_low(ctx)
            state = self._park.run(ctx, open_rad=jaw_target)
        except SafetyAbort:
            return RecoveryOutcome(parked_closed=physically_holding, held_object_id=holding_id, state=None)
        return RecoveryOutcome(
            parked_closed=physically_holding,
            held_object_id=holding_id,
            state=state,
        )

    @staticmethod
    def _safe_escape_z(ctx: SkillContext) -> float:
        """Compute a safe clearance Z above the highest known stationary object or table."""
        top_z = float(ctx.config.table_z_world_m)
        for obj in ctx.world.objects.values():
            if obj.object_id == ctx.world.held_object_id or obj.status is ObjectStatus.IN_HAND:
                continue
            top_z = max(top_z, float(obj.pose.position[2]) + obj.resolved_extents_m[2] / 2.0)
        return top_z + float(ctx.config.lift_height_m)

    def _vertical_escape_if_low(self, ctx: SkillContext) -> None:
        """Lift straight up with jaws closed before sweeping to park when low over the workspace."""
        state = ctx.last_state
        if state is None:
            return
        pinch = np.asarray(ctx.planner.pinch_forward(state.qpos, held=True), dtype=float)
        target_z = self._safe_escape_z(ctx)
        if float(pinch[2]) >= target_z - 1e-3:
            return
        _, rot = ctx.planner.tcp_pose(state.qpos)
        axis = np.array([rot[0, 0], rot[1, 0], 0.0], dtype=float)
        norm = float(np.linalg.norm(axis))
        axis = axis / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=float)
        lift_xyz = np.array([pinch[0], pinch[1], target_z], dtype=float)
        try:
            q_lift = ctx.planner.solve_cartesian_q(lift_xyz, axis, state.qpos, ctx.config.grasp_rad, held=True)
        except PlanningError:
            return
        ctx.transition(SkillPhase.RETRY_RECOVER, "vertical_escape_before_closed_park")
        dur = min(_ESCAPE_RAMP_MAX_S, float(ctx.config.park_duration_s))
        ctx.last_state = ctx.backend.ramp_to(ctx.planner.apply_gravity_ff(q_lift), dur)
        ctx.anomaly.reset_continuity()

    @staticmethod
    def _is_encoder_holding(ctx: SkillContext) -> bool:
        """Check whether the live gripper encoder indicates an object is trapped between jaws."""
        state = ctx.last_state
        if state is None:
            try:
                state = ctx.backend.step()
                ctx.last_state = state
            except SafetyAbort:
                return False
        jaw_pct = float(ctx.backend.gripper_pct_from_rad(state.gripper_qpos))
        return bool(ctx.grasp_guard.is_holding(jaw_pct))
