"""`ObserveSkill`: capture a stationary multi-object observation and sync `WorldModel`."""

from __future__ import annotations

from typing import Any

from rbe_501_so101.core.enums import SkillPhase
from rbe_501_so101.core.types import SceneObservation
from rbe_501_so101.tasks.skills.context import ObserveOutcome, RecoverableSkillFailure, SkillContext
from rbe_501_so101.tasks.skills.park import ParkSkill


def _summarize_observation(obs: SceneObservation) -> dict[str, Any]:
    """Build a compact JSON-serializable summary of one `SceneObservation`."""
    return {
        "timestamp_s": float(obs.timestamp_s),
        "anchor_ids": list(obs.anchor_ids),
        "objects": {
            obj.object_id: {
                "frame": str(obj.pose.frame),
                "xyz_m": [float(v) for v in obj.pose.position],
                "yaw_rad": float(obj.pose.yaw),
                "side_m": float(obj.side_m),
                "source": obj.source,
                "confidence": float(obj.confidence),
                "stack_level": int(obj.stack_level),
            }
            for obj in obs.objects
        },
        "zones": {
            name: {
                "frame": str(fp.frame),
                "xyz_m": [float(v) for v in fp.position],
                "yaw_rad": float(fp.yaw),
            }
            for name, fp in obs.zones.items()
        },
    }


class ObserveSkill:
    """Ensure parked, run `SceneObserver.capture(prior=ctx.world)`, and sync `CollisionScene`."""

    def __init__(self, park: ParkSkill | None = None) -> None:
        self._park = park or ParkSkill()

    def run(
        self,
        ctx: SkillContext,
        *,
        required_objects: tuple[str, ...] = (),
        required_zones: tuple[str, ...] = (),
        ensure_parked: bool = True,
    ) -> ObserveOutcome:
        """Capture and validate a workspace observation, updating `ctx.world` and obstacles."""
        ctx.abort.check()
        if ensure_parked and not ctx.is_parked:
            self._park.run(ctx)
        ctx.transition(SkillPhase.OBSERVE, "stationary_capture")
        ctx.abort.check()
        obs = ctx.observer.capture(prior=ctx.world if ctx.world.objects else None)
        self._validate_required(obs, required_objects, required_zones)
        ctx.world = ctx.world.with_observation(obs)
        ctx.sync_collision_scene()
        ctx.observations.append(_summarize_observation(obs))
        return ObserveOutcome(observation=obs, world=ctx.world)

    @staticmethod
    def _validate_required(
        obs: SceneObservation,
        required_objects: tuple[str, ...],
        required_zones: tuple[str, ...],
    ) -> None:
        """Raise `RecoverableSkillFailure` if any required object or zone is missing."""
        present_ids = {obj.object_id for obj in obs.objects}
        missing_objs = [oid for oid in required_objects if oid not in present_ids]
        missing_zones = [zid for zid in required_zones if zid not in obs.zones]
        if missing_objs or missing_zones:
            raise RecoverableSkillFailure(
                f"Observation missing objects={missing_objs}, zones={missing_zones}"
            )
