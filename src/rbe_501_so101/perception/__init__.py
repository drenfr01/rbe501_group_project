"""Optional RGB/AprilTag perception; baseline imports do not load OpenCV or render."""

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CameraCalibrationRepository": ("rbe_501_so101.perception.calibration", "CameraCalibrationRepository"),
    "CharucoCalibrator": ("rbe_501_so101.perception.calibration", "CharucoCalibrator"),
    "OpenCVFrameSource": ("rbe_501_so101.perception.calibration", "OpenCVFrameSource"),
    "is_diverse_detection": ("rbe_501_so101.perception.calibration", "is_diverse_detection"),
    "measure_sharpness": ("rbe_501_so101.perception.calibration", "measure_sharpness"),
    "FrameSource": ("rbe_501_so101.perception.protocols", "FrameSource"),
    "TagSheetConfig": ("rbe_501_so101.perception.tag_sheet", "TagSheetConfig"),
    "generate_tag_sheet_pdf": ("rbe_501_so101.perception.tag_sheet", "generate_tag_sheet_pdf"),
    "render_charuco_board": ("rbe_501_so101.perception.tag_sheet", "render_charuco_board"),
    "render_marker": ("rbe_501_so101.perception.tag_sheet", "render_marker"),
    "CameraIntrinsics": ("rbe_501_so101.perception.types", "CameraIntrinsics"),
    "CameraStreamConfig": ("rbe_501_so101.perception.types", "CameraStreamConfig"),
    "CharucoDetection": ("rbe_501_so101.perception.types", "CharucoDetection"),
    "IntrinsicCalibrationResult": ("rbe_501_so101.perception.types", "IntrinsicCalibrationResult"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily resolve perception exports without importing OpenCV at package load."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    return getattr(import_module(module_name), attr_name)
