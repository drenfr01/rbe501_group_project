"""`ParkSkill`: move the arm cleanly to an unobstructed observation pose."""

from __future__ import annotations

import numpy as np

from rbe_501_so101.core.config import ARM_DOF, TOTAL_DOF
from rbe_501_so101.core.enums import SkillPhase
from rbe_501_so101.core.types import RobotState
from rbe_501_so101.tasks.skills.context import SkillContext


class ParkSkill:
    """Smoothly ramp the arm to `observation_deg` and reset anomaly continuity."""

    def run(
        self,
        ctx: SkillContext,
        *,
        pose_deg: tuple[float, ...] | None = None,
        open_rad: float | None = None,
        duration_s: float | None = None,
    ) -> RobotState:
        """Move to the unobstructed park pose while polling `ctx.abort`."""
        ctx.abort.check()
        ctx.transition(SkillPhase.PARK, "ramp_to_observation_pose")
        target_deg = ctx.config.observation_deg if pose_deg is None else pose_deg
        goal = np.deg2rad(np.asarray(target_deg, dtype=float))
        if open_rad is not None and len(goal) >= TOTAL_DOF:
            goal[ARM_DOF] = float(open_rad)
        dur = ctx.config.park_duration_s if duration_s is None else float(duration_s)
        state = ctx.backend.ramp_to(goal, dur)
        ctx.anomaly.reset_continuity()
        ctx.last_state = state
        ctx.is_parked = True
        return state
