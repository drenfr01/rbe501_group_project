"""Typed data structures for camera capture and intrinsic/extrinsic calibration."""

from dataclasses import dataclass

import numpy as np

from rbe_501_so101.core.calibration_models import CameraIntrinsicsModel

CameraIntrinsics = CameraIntrinsicsModel


@dataclass(frozen=True)
class CameraStreamConfig:
    """Video capture parameters for a V4L2/OpenCV camera stream."""

    device: str = "/dev/video0"
    width: int = 1920
    height: int = 1080
    fps: int = 30
    fourcc: str = "MJPG"
    focus: int | None = None
    exposure: int | None = None
    warmup_frames: int = 15

    def __post_init__(self) -> None:
        """Require positive frame dimensions, frame rate, and four-character codec."""
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError("Camera width, height, and fps must be positive")
        if len(self.fourcc) != 4:
            raise ValueError("fourcc must be a 4-character codec string")


@dataclass(frozen=True)
class CharucoDetection:
    """Detected ChArUco internal chessboard corners and IDs for one frame."""

    corners: np.ndarray
    ids: np.ndarray
    num_markers: int

    @property
    def num_corners(self) -> int:
        """Number of interpolated internal ChArUco corners."""
        return int(len(self.ids))

    @property
    def centroid_px(self) -> np.ndarray:
        """Mean (x, y) pixel location of detected corners."""
        return np.mean(self.corners.reshape(-1, 2), axis=0)


@dataclass(frozen=True)
class IntrinsicCalibrationResult:
    """Solved intrinsics along with per-frame reprojection RMSE diagnostics."""

    intrinsics: CameraIntrinsics
    per_frame_rmse_px: tuple[float, ...]
