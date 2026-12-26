"""Open-ended Layer-4 registries for Perception, Planner, and Controller axes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder, build_obs_builder
from rbe_501_so101.control.residual_tracker import ResidualSegmentTracker
from rbe_501_so101.core.protocols import LoweringStrategy, ResidualPolicy
from rbe_501_so101.rl.policy_repo import TaskPolicyRepository
from rbe_501_so101.tasks.skills.lowering import GuardedLoweringStrategy, TrajectoryLoweringStrategy

FactoryFn = Callable[..., Any]


class _DummyObsEnv(gym.Env[np.ndarray, np.ndarray]):
    """Minimal Gymnasium shell enabling fail-closed `VecNormalize.load()` without spinning MuJoCo."""

    def __init__(self, obs_dim: int) -> None:
        super().__init__()
        self._obs_shape = (int(obs_dim),)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=self._obs_shape, dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        return np.zeros(self._obs_shape, dtype=np.float32), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        del action
        return np.zeros(self._obs_shape, dtype=np.float32), 0.0, True, False, {}


class _AxisRegistry:
    """Generic string-keyed plugin registry mirroring `TaskRegistry`."""

    def __init__(self, axis_name: str) -> None:
        self._axis = axis_name
        self._items: dict[str, FactoryFn] = {}

    def register(self, key: str, factory: FactoryFn) -> None:
        """Register one plugin factory under its unique string `key`."""
        if key in self._items:
            raise ValueError(f"{self._axis} plugin '{key}' is already registered")
        self._items[key] = factory

    def get(self, key: str) -> FactoryFn:
        """Look up a plugin factory by `key`, raising `KeyError` if unknown."""
        if key not in self._items:
            known = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(f"Unknown {self._axis} '{key}'. Registered: {known}")
        return self._items[key]

    def list_keys(self) -> tuple[str, ...]:
        """Return registered keys in sorted order."""
        return tuple(sorted(self._items))


class PerceptionRegistry(_AxisRegistry):
    """Open-ended registry of perception backends."""

    def __init__(self) -> None:
        super().__init__("perception")


class PlannerRegistry(_AxisRegistry):
    """Open-ended registry of System-2 planner backends."""

    def __init__(self) -> None:
        super().__init__("planner")


class ControllerRegistry(_AxisRegistry):
    """Open-ended registry of System-1 controller bundles."""

    def __init__(self) -> None:
        super().__init__("controller")


@dataclass(frozen=True)
class ControllerBundle:
    """Resolved System-1 tracker, lowering strategy, optional policy, and parity metadata."""

    tracker: ResidualSegmentTracker
    lowering_strategy: LoweringStrategy
    policy: ResidualPolicy | None
    policy_info: dict[str, Any] | None
    downward_ff_scale: float
    held_jaw_offset_m: float


def _stub_not_implemented(phase: str, label: str) -> FactoryFn:
    """Return a clean stub raising `NotImplementedError` for scheduled future phases."""

    def _raise(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise NotImplementedError(f"{label} is scheduled for {phase}")

    return _raise


def _resolve_lowering_strategy(lowering: str, *, default: str) -> LoweringStrategy:
    """Select `GuardedLoweringStrategy` vs. `TrajectoryLoweringStrategy`."""
    choice = default if lowering == "auto" else lowering
    if choice == "guarded":
        return GuardedLoweringStrategy()
    if choice == "trajectory":
        return TrajectoryLoweringStrategy()
    raise ValueError(f"Unknown lowering strategy '{lowering}'. Expected 'auto', 'guarded', or 'trajectory'.")


def _build_classical_controller(
    *,
    planner: Any,
    shield: Any,
    arm_rate_rad: float,
    max_residual_rad: float,
    history_len: int,
    policy_dir: Path | str | None = None,
    lowering: str = "auto",
    downward_ff_scale: float | None = None,
    held_jaw_offset_m: float = 0.0,
    ff_blend_steps: int = 3,
    **kwargs: Any,
) -> ControllerBundle:
    """Build classical IK + guarded lowering controller (rejects `--policy`)."""
    del kwargs
    if policy_dir is not None:
        raise ValueError("Controller 'classical' cannot be combined with --policy")
    ff_scale = 1.0 if downward_ff_scale is None else float(downward_ff_scale)
    tracker = ResidualSegmentTracker(
        pinch_fk=planner.pinch_forward,
        gravity_ff=planner.apply_gravity_ff,
        shield=shield,
        obs_builder=PickPlaceObsBuilder(history_len=history_len),
        arm_rate_rad=arm_rate_rad,
        max_residual_rad=max_residual_rad,
        policy=None,
        downward_ff_scale=ff_scale,
        ff_blend_steps=ff_blend_steps,
    )
    return ControllerBundle(
        tracker=tracker,
        lowering_strategy=_resolve_lowering_strategy(lowering, default="guarded"),
        policy=None,
        policy_info=None,
        downward_ff_scale=ff_scale,
        held_jaw_offset_m=held_jaw_offset_m,
    )


def _build_residual_sac_controller(
    *,
    planner: Any,
    shield: Any,
    arm_rate_rad: float,
    task_name: str,
    policy_dir: Path | str | None = None,
    allow_transfer: bool = False,
    lowering: str = "auto",
    downward_ff_scale: float | None = None,
    ff_blend_steps: int = 3,
    expected_control_dt_s: float | None = None,
    **kwargs: Any,
) -> ControllerBundle:
    """Build Residual SAC controller from `PolicyMetadata` with fail-closed `VecNormalize` loading."""
    del kwargs
    if policy_dir is None:
        raise ValueError("Controller 'residual_sac' requires --policy <run_dir>")
    repo = TaskPolicyRepository(Path(policy_dir))
    meta = repo.load_metadata()
    policy = repo.load_policy(
        tag="best",
        expected_task=task_name,
        expected_obs_schema=meta.obs_schema,
        expected_obs_dim=meta.obs_dim,
        expected_control_dt_s=expected_control_dt_s,
        allow_transfer=allow_transfer,
        dummy_env_factory=lambda: _DummyObsEnv(meta.obs_dim),
    )
    obs_builder = build_obs_builder(meta)
    ff_scale = meta.downward_ff_scale if downward_ff_scale is None else float(downward_ff_scale)
    tracker = ResidualSegmentTracker(
        pinch_fk=planner.pinch_forward,
        gravity_ff=planner.apply_gravity_ff,
        shield=shield,
        obs_builder=obs_builder,
        arm_rate_rad=arm_rate_rad,
        max_residual_rad=meta.max_residual_rad,
        policy=policy,
        downward_ff_scale=ff_scale,
        ff_blend_steps=ff_blend_steps,
    )
    policy_info = {
        "run_dir": str(repo.run_dir),
        "task": meta.task,
        "obs_schema": meta.obs_schema,
        "obs_dim": meta.obs_dim,
        "max_stack_level": meta.max_stack_level,
        "vecnormalize_sha256": meta.vecnormalize_sha256,
    }
    return ControllerBundle(
        tracker=tracker,
        lowering_strategy=_resolve_lowering_strategy(lowering, default="trajectory"),
        policy=policy,
        policy_info=policy_info,
        downward_ff_scale=ff_scale,
        held_jaw_offset_m=meta.held_jaw_offset_m,
    )


def default_perception_registry() -> PerceptionRegistry:
    """Return built-in `PerceptionRegistry` with Phase 2/4 stubs."""
    reg = PerceptionRegistry()
    reg.register("apriltag", lambda: "apriltag_only")
    reg.register("cv", lambda: "cv_only")
    reg.register("hybrid", lambda: "hybrid")
    reg.register("yolo_seg", _stub_not_implemented("Phase 2", "yolo_seg perception backend"))
    reg.register("gemini_er", _stub_not_implemented("Phase 4", "gemini_er perception backend"))
    return reg


def default_planner_registry() -> PlannerRegistry:
    """Return built-in `PlannerRegistry` with Phase 4 stub."""
    reg = PlannerRegistry()
    reg.register("fsm", lambda: "fsm")
    reg.register("gemini_er", _stub_not_implemented("Phase 4", "gemini_er planner backend"))
    return reg


def default_controller_registry() -> ControllerRegistry:
    """Return built-in `ControllerRegistry` (`classical` and `residual_sac`)."""
    reg = ControllerRegistry()
    reg.register("classical", _build_classical_controller)
    reg.register("residual_sac", _build_residual_sac_controller)
    return reg
