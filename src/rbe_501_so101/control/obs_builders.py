"""Shared `ObservationBuilder` implementations for 139D pick-place and 141D stacking policies."""

from __future__ import annotations

import numpy as np

from rbe_501_so101.control.residual_tracker import RealPickPlaceObservationBuilder
from rbe_501_so101.core.enums import ObsSchema
from rbe_501_so101.core.protocols import ObservationBuilder
from rbe_501_so101.core.types import ObsBuildInput, PolicyMetadata

STACK_Z_ABOVE_SUPPORT_SCALE_M = 0.10


class PickPlaceObsBuilder:
    """Canonical `139D` (`real_pick_place_v1`) hardware-observable observation builder."""

    def __init__(self, history_len: int = 6) -> None:
        self._inner = RealPickPlaceObservationBuilder(history_len=history_len)

    @property
    def history_len(self) -> int:
        """Number of stacked fast-changing encoder frames."""
        return self._inner.history_len

    @property
    def obs_dim(self) -> int:
        """Total flat observation dimension."""
        return self._inner.obs_dim

    @property
    def obs_schema(self) -> str:
        """Versioned schema identifier."""
        return str(ObsSchema.REAL_PICK_PLACE_V1)

    def reset(self, qpos_arm: np.ndarray, q_cmd_arm: np.ndarray) -> None:
        """Pre-fill internal encoder frame buffer at the start pose."""
        self._inner.reset(qpos_arm, q_cmd_arm)

    def build(self, step: ObsBuildInput) -> np.ndarray:
        """Build the flat `float32` `real_pick_place_v1` observation vector."""
        return self._inner.build(
            qpos=step.state.qpos,
            qvel=step.state.qvel,
            q_cmd=step.state.q_cmd,
            last_residual_rad=step.last_residual_rad,
            q_ref=step.q_ref,
            g_ff=step.g_ff,
            cart_err_m=step.cart_err_m,
            phase=step.phase,
            phase_progress=step.phase_progress,
            is_cube_grasped=step.is_grasped,
        )


class StackingObsBuilder:
    """`141D` (`stack_v1`) builder appending `[target_level_norm, z_above_support_norm]`."""

    def __init__(self, history_len: int = 6, max_stack_level: int = 1) -> None:
        if max_stack_level < 1:
            raise ValueError(f"max_stack_level must be >= 1, got {max_stack_level}")
        self._base = PickPlaceObsBuilder(history_len=history_len)
        self._max_stack_level = int(max_stack_level)

    @property
    def history_len(self) -> int:
        """Number of stacked fast-changing encoder frames."""
        return self._base.history_len

    @property
    def obs_dim(self) -> int:
        """Total flat observation dimension (`base + 2`)."""
        return self._base.obs_dim + 2

    @property
    def obs_schema(self) -> str:
        """Versioned schema identifier."""
        return str(ObsSchema.STACK_V1)

    def reset(self, qpos_arm: np.ndarray, q_cmd_arm: np.ndarray) -> None:
        """Reset underlying frame buffer."""
        self._base.reset(qpos_arm, q_cmd_arm)

    def build(self, step: ObsBuildInput) -> np.ndarray:
        """Append normalized target level and dynamic height above support top plane."""
        base_obs = self._base.build(step)
        support_z = step.context.support_top_z_m
        z_above = 0.0 if support_z is None else (float(step.pinch_z_actual_m) - float(support_z))
        level_norm = float(step.context.target_level) / float(self._max_stack_level)
        extras = np.array([level_norm, z_above / STACK_Z_ABOVE_SUPPORT_SCALE_M], dtype=np.float32)
        return np.concatenate([base_obs, extras]).astype(np.float32, copy=False)


def build_obs_builder(meta: PolicyMetadata) -> ObservationBuilder:
    """Instantiate and fail-closed validate an `ObservationBuilder` from `PolicyMetadata`."""
    schema = str(meta.obs_schema)
    if schema == str(ObsSchema.REAL_PICK_PLACE_V1):
        builder: ObservationBuilder = PickPlaceObsBuilder(history_len=meta.history_len)
    elif schema == str(ObsSchema.STACK_V1):
        builder = StackingObsBuilder(history_len=meta.history_len, max_stack_level=meta.max_stack_level)
    else:
        raise ValueError(f"Unsupported obs_schema '{schema}'")
    if builder.obs_dim != int(meta.obs_dim):
        raise ValueError(
            f"PolicyMetadata obs_dim mismatch for schema '{schema}': "
            f"metadata has {meta.obs_dim}, builder expects {builder.obs_dim}"
        )
    return builder
