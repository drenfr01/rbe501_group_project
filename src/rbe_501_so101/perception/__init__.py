"""Camera perception, calibration, and AprilTag utilities for the SO-101."""

from rbe_501_so101.perception.calibration import (
    CameraCalibrationRepository,
    CharucoCalibrator,
    OpenCVFrameSource,
    is_diverse_detection,
    measure_sharpness,
)
from rbe_501_so101.perception.protocols import FrameSource
from rbe_501_so101.perception.tag_sheet import (
    TagSheetConfig,
    generate_tag_sheet_pdf,
    render_charuco_board,
    render_marker,
)
from rbe_501_so101.perception.types import (
    CameraIntrinsics,
    CameraStreamConfig,
    CharucoDetection,
    IntrinsicCalibrationResult,
)

__all__ = [
    "CameraCalibrationRepository",
    "CameraIntrinsics",
    "CameraStreamConfig",
    "CharucoCalibrator",
    "CharucoDetection",
    "FrameSource",
    "IntrinsicCalibrationResult",
    "OpenCVFrameSource",
    "TagSheetConfig",
    "generate_tag_sheet_pdf",
    "is_diverse_detection",
    "measure_sharpness",
    "render_charuco_board",
    "render_marker",
]
