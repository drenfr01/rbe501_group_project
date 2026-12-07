"""Compatibility re-exports for the shared observation builder and residual policy protocol."""

from rbe_501_so101.control.residual_tracker import (
    ACTIVE_PHASES,
    ARM_DOF,
    CONTEXT_DIM,
    FRAME_DIM,
    OBS_SCALE_CART_ERR,
    OBS_SCALE_GFF,
    OBS_SCALE_LAG,
    OBS_SCALE_QPOS,
    OBS_SCALE_QVEL,
    OBS_SCALE_REF_ERR,
    OBS_SCALE_RESIDUAL,
    OBS_SCHEMA_PICK_PLACE_V1,
    RealPickPlaceObservationBuilder,
    ResidualSegmentTracker,
    ZeroResidualPolicy,
)
from rbe_501_so101.core.protocols import ResidualPolicy

__all__ = [
    "ACTIVE_PHASES",
    "ARM_DOF",
    "CONTEXT_DIM",
    "FRAME_DIM",
    "OBS_SCALE_CART_ERR",
    "OBS_SCALE_GFF",
    "OBS_SCALE_LAG",
    "OBS_SCALE_QPOS",
    "OBS_SCALE_QVEL",
    "OBS_SCALE_REF_ERR",
    "OBS_SCALE_RESIDUAL",
    "OBS_SCHEMA_PICK_PLACE_V1",
    "RealPickPlaceObservationBuilder",
    "ResidualPolicy",
    "ResidualSegmentTracker",
    "ZeroResidualPolicy",
]
