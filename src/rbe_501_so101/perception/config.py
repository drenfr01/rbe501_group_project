"""Consolidated perception configuration exports (Layer 2)."""

from __future__ import annotations

from rbe_501_so101.core.config import (
    DEFAULT_CAMERA_WARMUP_FRAMES,
    CubeCvConfig,
    CubeDetectorMode,
    StationaryCaptureConfig,
)
from rbe_501_so101.perception.types import CameraStreamConfig

WHITE_BORDER_RATIO: float = 0.08

__all__ = [
    "DEFAULT_CAMERA_WARMUP_FRAMES",
    "WHITE_BORDER_RATIO",
    "CameraStreamConfig",
    "CubeCvConfig",
    "CubeDetectorMode",
    "StationaryCaptureConfig",
]
