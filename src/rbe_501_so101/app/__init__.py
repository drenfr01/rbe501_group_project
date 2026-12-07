"""Layer 4 Composition Root: DI wiring, TaskRegistry, and picklable Gym env factories."""

from rbe_501_so101.app.envs import make_pick_place_env
from rbe_501_so101.app.registry import TaskRegistry
from rbe_501_so101.app.wiring import (
    build_live_abort_token,
    build_physical_planner,
    build_sim_abort_token,
)

__all__ = [
    "TaskRegistry",
    "build_live_abort_token",
    "build_physical_planner",
    "build_sim_abort_token",
    "make_pick_place_env",
]
