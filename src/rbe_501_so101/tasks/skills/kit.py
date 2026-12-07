"""`SkillKit`: immutable bundle of composable manipulation skills injected into tasks."""

from __future__ import annotations

from dataclasses import dataclass

from rbe_501_so101.tasks.skills.observe import ObserveSkill
from rbe_501_so101.tasks.skills.park import ParkSkill
from rbe_501_so101.tasks.skills.pick import PickSkill
from rbe_501_so101.tasks.skills.place import PlaceSkill


@dataclass(frozen=True)
class SkillKit:
    """Shared manipulation primitives composed by `PickPlaceTask`, `StackingTask`, and future tasks."""

    park: ParkSkill
    observe: ObserveSkill
    pick: PickSkill
    place: PlaceSkill

    @classmethod
    def default(cls) -> SkillKit:
        """Instantiate the standard four-skill kit with shared `ParkSkill`."""
        park = ParkSkill()
        return cls(park=park, observe=ObserveSkill(park=park), pick=PickSkill(), place=PlaceSkill())
