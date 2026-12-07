"""Frozen configuration dataclasses for multi-cube stacking and `SO101StackReal-v0`."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import radians

from rbe_501_so101.config import RealPickPlaceDynamicsConfig
from rbe_501_so101.core.enums import ObsSchema

OBS_SCHEMA_PICK_PLACE_V1 = ObsSchema.REAL_PICK_PLACE_V1
OBS_SCHEMA_STACK_V1 = ObsSchema.STACK_V1


@dataclass(frozen=True)
class StackingConfig:
    """Task-level stacking tolerances, tower geometry, and re-observation safety limits."""

    cube_ids: tuple[str, ...] = ("cube_0", "cube_1", "cube_2")
    max_stack_height: int = 3
    xy_tol_m: float = 0.006
    z_tol_m: float = 0.003
    base_disturbance_tol_m: float = 0.002
    tower_shift_abort_m: float = 0.008
    carry_clearance_m: float = 0.035
    speed_tol_m_s: float = 0.015
    settle_check_steps: int = 15
    max_retries: int = 1

    def __post_init__(self) -> None:
        if len(self.cube_ids) < 2:
            raise ValueError("Stacking requires at least 2 cube IDs")
        if self.max_stack_height < 2 or self.max_stack_height > len(self.cube_ids):
            raise ValueError("max_stack_height must be in [2, len(cube_ids)]")


@dataclass(frozen=True)
class StackingRLConfig:
    """RL hyperparameters and reward shaping for `SO101StackReal-v0` (139D default, 141D opt-in)."""

    obs_schema: ObsSchema | str = OBS_SCHEMA_PICK_PLACE_V1
    history_len: int = 6
    max_residual_rad: float = radians(8.0)
    base_radial_range_m: tuple[float, float] = (0.16, 0.25)
    base_azimuth_max_deg: float = 25.0
    pickup_radial_range_m: tuple[float, float] = (0.15, 0.26)
    pickup_azimuth_max_deg: float = 40.0
    min_separation_m: float = 0.075
    max_stack_level: int = 1
    randomize_dynamics: bool = True
    plan_pool_size: int = 0
    xy_tol_m: float = 0.006
    z_tol_m: float = 0.003
    base_disturbance_tol_m: float = 0.002
    speed_tol_m_s: float = 0.02
    carry_clearance_m: float = 0.035
    w_joint_track: float = 1.0
    w_cart_track: float = 1.0
    joint_track_scale_rad: float = 0.08
    cart_track_scale_m: float = 0.015
    w_action_delta: float = 0.20
    w_action_norm: float = 0.05
    w_shield_clip: float = 1.0
    w_base_disturbance: float = 5.0
    w_table_violation: float = 15.0
    r_grasp_success: float = 15.0
    r_stack_success: float = 35.0
    r_drop_penalty: float = -12.0
    dynamics: RealPickPlaceDynamicsConfig = field(
        default_factory=lambda: RealPickPlaceDynamicsConfig(table_z_jitter_m=0.0, use_actuator_calibration=False)
    )

    @property
    def obs_dim(self) -> int:
        """Exact observation vector dimension (`139` canonical, `141` opt-in `stack_v1`)."""
        base = 20 * self.history_len + 19
        return base + 2 if self.obs_schema == OBS_SCHEMA_STACK_V1 else base
