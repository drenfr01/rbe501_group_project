"""Task plugin registry mapping task names (e.g., `pick_place`, `stacking`) to `TaskPlugin`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rbe_501_so101.app.envs import make_pick_place_env, make_stacking_env
from rbe_501_so101.config import RealPickPlaceRLConfig
from rbe_501_so101.core.protocols import TaskPlugin
from rbe_501_so101.tasks.pick_place.task import PickPlaceTask
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.stacking.config import StackingConfig, StackingRLConfig
from rbe_501_so101.tasks.stacking.task import StackingTask


class TaskRegistry:
    """In-memory registry of manipulation tasks sharing the SO-101 stack."""

    def __init__(self) -> None:
        self._plugins: dict[str, TaskPlugin] = {}

    def register(self, plugin: TaskPlugin) -> None:
        """Register one `TaskPlugin` under its unique `plugin.name`."""
        if plugin.name in self._plugins:
            raise ValueError(f"Task '{plugin.name}' is already registered")
        self._plugins[plugin.name] = plugin

    def get(self, name: str) -> TaskPlugin:
        """Look up a registered task plugin by `name`, raising `KeyError` if absent."""
        if name not in self._plugins:
            known = ", ".join(sorted(self._plugins)) or "<none>"
            raise KeyError(f"Unknown task '{name}'. Registered tasks: {known}")
        return self._plugins[name]

    def list_tasks(self) -> tuple[str, ...]:
        """Return registered task names in sorted order."""
        return tuple(sorted(self._plugins))


def _build_pick_place_task(
    *,
    skills: SkillKit | None = None,
    calibration_provenance: dict[str, Any] | None = None,
    policy_info: dict[str, Any] | None = None,
) -> PickPlaceTask:
    """Factory creating `PickPlaceTask` with injected shared `SkillKit`."""
    return PickPlaceTask(
        skills=skills or SkillKit.default(),
        calibration_provenance=calibration_provenance,
        policy_info=policy_info,
    )


def _build_stacking_task(
    *,
    skills: SkillKit | None = None,
    cfg: StackingConfig = StackingConfig(),
    calibration_provenance: dict[str, Any] | None = None,
    policy_info: dict[str, Any] | None = None,
) -> StackingTask:
    """Factory creating `StackingTask` with injected shared `SkillKit`."""
    return StackingTask(
        skills=skills or SkillKit.default(),
        cfg=cfg,
        calibration_provenance=calibration_provenance,
        policy_info=policy_info,
    )


def default_task_registry() -> TaskRegistry:
    """Return a `TaskRegistry` populated with all built-in SO-101 manipulation tasks."""
    registry = TaskRegistry()
    registry.register(
        TaskPlugin(
            name="pick_place",
            default_rl_config=RealPickPlaceRLConfig,
            build_env_factory=make_pick_place_env,
            build_task=_build_pick_place_task,
            default_trials_dir=Path("data/trials"),
        )
    )
    registry.register(
        TaskPlugin(
            name="stacking",
            default_rl_config=StackingRLConfig,
            build_env_factory=make_stacking_env,
            build_task=_build_stacking_task,
            default_trials_dir=Path("data/trials"),
        )
    )
    return registry
