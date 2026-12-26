"""Shared `RecoveryManager`: encoder-verified safe parking preventing mid-air cube drops (Layer 3)."""

from __future__ import annotations

from dataclasses import dataclass

from rbe_501_so101.core.types import RobotState, SafetyAbort
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.park import ParkSkill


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
        """Park open when empty-handed, or park CLOSED when a cube is still physically held."""
        holding_id = ctx.world.held_object_id
        physically_holding = self._is_encoder_holding(ctx) or (holding_id is not None)
        jaw_target = ctx.config.grasp_rad if physically_holding else ctx.config.open_rad
        state: RobotState | None = None
        try:
            state = self._park.run(ctx, open_rad=jaw_target)
        except SafetyAbort:
            return RecoveryOutcome(parked_closed=physically_holding, held_object_id=holding_id, state=None)
        return RecoveryOutcome(
            parked_closed=physically_holding,
            held_object_id=holding_id,
            state=state,
        )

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
