"""Top-level picklable Gymnasium environment factories safe for SB3 `SubprocVecEnv`."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym

from rbe_501_so101.config import (
    GripperConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceRLConfig,
)
from rbe_501_so101.envs.pick_place_real_env import SO101PickPlaceRealEnv
from rbe_501_so101.tasks.stacking.config import StackingRLConfig
from rbe_501_so101.tasks.stacking.env import SO101StackRealEnv


@dataclass(frozen=True)
class _PickPlaceEnvFactory:
    """Picklable callable instantiating `SO101PickPlaceRealEnv` inside each worker process."""

    env_cfg: PhysicalEnvironmentConfig
    rl_cfg: RealPickPlaceRLConfig
    pp_cfg: PhysicalPickPlaceConfig
    gripper_cfg: GripperConfig
    seed: int
    render_mode: str | None = None

    def __call__(self) -> gym.Env:
        """Instantiate and seed a fresh `SO101PickPlaceRealEnv`."""
        env = SO101PickPlaceRealEnv(
            env_cfg=self.env_cfg,
            rl_cfg=self.rl_cfg,
            pp_cfg=self.pp_cfg,
            gripper_cfg=self.gripper_cfg,
            render_mode=self.render_mode,
        )
        env.reset(seed=self.seed)
        return env


@dataclass(frozen=True)
class _StackingEnvFactory:
    """Picklable callable instantiating `SO101StackRealEnv` inside each worker process."""

    env_cfg: PhysicalEnvironmentConfig
    rl_cfg: StackingRLConfig
    pp_cfg: PhysicalPickPlaceConfig
    gripper_cfg: GripperConfig
    seed: int
    render_mode: str | None = None

    def __call__(self) -> gym.Env:
        """Instantiate and seed a fresh `SO101StackRealEnv`."""
        env = SO101StackRealEnv(
            env_cfg=self.env_cfg,
            rl_cfg=self.rl_cfg,
            pp_cfg=self.pp_cfg,
            gripper_cfg=self.gripper_cfg,
            render_mode=self.render_mode,
        )
        env.reset(seed=self.seed)
        return env


def make_pick_place_env(
    *,
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    rl_cfg: RealPickPlaceRLConfig = RealPickPlaceRLConfig(),
    pp_cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    gripper_cfg: GripperConfig = GripperConfig(),
    seed: int = 0,
    render_mode: str | None = None,
) -> _PickPlaceEnvFactory:
    """Return a picklable factory callable creating `SO101PickPlaceRealEnv`."""
    return _PickPlaceEnvFactory(
        env_cfg=env_cfg,
        rl_cfg=rl_cfg,
        pp_cfg=pp_cfg,
        gripper_cfg=gripper_cfg,
        seed=seed,
        render_mode=render_mode,
    )


def make_stacking_env(
    *,
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    rl_cfg: StackingRLConfig = StackingRLConfig(),
    pp_cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    gripper_cfg: GripperConfig = GripperConfig(),
    seed: int = 0,
    render_mode: str | None = None,
) -> _StackingEnvFactory:
    """Return a picklable factory callable creating `SO101StackRealEnv`."""
    return _StackingEnvFactory(
        env_cfg=env_cfg,
        rl_cfg=rl_cfg,
        pp_cfg=pp_cfg,
        gripper_cfg=gripper_cfg,
        seed=seed,
        render_mode=render_mode,
    )
