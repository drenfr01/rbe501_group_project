"""`ObserveSkill`: capture a stationary multi-object observation, reset clock, and commit `WorldModel`."""

from __future__ import annotations

import time
from typing import Any

from rbe_501_so101.core.enums import FailureCategory, SkillPhase
from rbe_501_so101.core.types import RecoverableSkillFailure, SceneObservation, WorldModel
from rbe_501_so101.tasks.skills.context import ObserveOutcome, SkillContext
from rbe_501_so101.tasks.skills.park import ParkSkill


def _summarize_observation(obs: SceneObservation, world: WorldModel) -> dict[str, Any]:
    """Build a compact JSON-serializable summary of one `SceneObservation` and `WorldModel` visibility."""
    return {
        "timestamp_s": float(obs.timestamp_s),
        "anchor_ids": list(obs.anchor_ids),
        "has_image": obs.image is not None,
        "objects": {
            obj.object_id: {
                "frame": str(obj.pose.frame),
                "xyz_m": [float(v) for v in obj.pose.position],
                "yaw_rad": float(obj.pose.yaw),
                "side_m": float(obj.side_m),
                "source": obj.source,
                "confidence": float(obj.confidence),
                "stack_level": int(obj.stack_level),
                "is_visible": bool(world.objects[obj.object_id].is_visible) if obj.object_id in world.objects else True,
                "last_observed_s": (
                    world.objects[obj.object_id].last_observed_s if obj.object_id in world.objects else float(obs.timestamp_s)
                ),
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
    """Ensure parked, run `SceneObserver.capture(prior=ctx.world)`, reset clock, and commit `WorldModel`."""

    def __init__(self, park: ParkSkill | None = None) -> None:
        self._park = park or ParkSkill()

    def run(
        self,
        ctx: SkillContext,
        *,
        required_objects: tuple[str, ...] = (),
        required_visible_objects: tuple[str, ...] = (),
        allow_occluded_objects: frozenset[str] = frozenset(),
        required_zones: tuple[str, ...] = (),
        ensure_parked: bool = True,
    ) -> ObserveOutcome:
        """Capture and validate a workspace observation, updating `ctx.world` and obstacles."""
        ctx.abort.check()
        if ensure_parked and not ctx.is_parked():
            self._park.run(ctx)
        ctx.transition(SkillPhase.OBSERVE, "stationary_capture")
        ctx.abort.check()
        t0 = time.perf_counter()
        obs = ctx.observer.capture(prior=ctx.world if ctx.world.objects else None)
        ctx.capture_ms += (time.perf_counter() - t0) * 1000.0
        ctx.resume_control_clock()
        new_world = ctx.world.with_observation(obs, converter=ctx.converter, associator=ctx.associator)
        ctx.commit_world(new_world)
        self._validate_required(
            ctx.world,
            obs,
            required_objects=required_objects,
            required_visible_objects=required_visible_objects,
            allow_occluded_objects=allow_occluded_objects,
            required_zones=required_zones,
        )
        ctx.observations.append(_summarize_observation(obs, ctx.world))
        return ObserveOutcome(observation=obs, world=ctx.world)

    @staticmethod
    def _validate_required(
        world: WorldModel,
        obs: SceneObservation,
        *,
        required_objects: tuple[str, ...],
        required_visible_objects: tuple[str, ...],
        allow_occluded_objects: frozenset[str],
        required_zones: tuple[str, ...],
    ) -> None:
        """Raise `RecoverableSkillFailure` if required objects, visible targets, or zones are absent."""
        missing_vis = [
            oid for oid in required_visible_objects if (oid not in world.objects or not world.objects[oid].is_visible)
        ]
        missing_objs = [
            oid
            for oid in required_objects
            if oid not in world.objects or (not world.objects[oid].is_visible and oid not in allow_occluded_objects)
        ]
        missing_zones = [zid for zid in required_zones if zid not in obs.zones]
        if missing_objs or missing_vis or missing_zones:
            raise RecoverableSkillFailure(
                f"Observation missing objects={missing_objs}, visible={missing_vis}, zones={missing_zones}",
                category=FailureCategory.PERCEPTION_MISS,
            )
