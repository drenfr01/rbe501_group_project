"""Typed data structures for camera capture and intrinsic/extrinsic calibration."""

from dataclasses import dataclass

import numpy as np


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
class CameraIntrinsics:
    """Calibrated pinhole camera matrix, radial/tangential distortion, and locked settings."""

    width: int
    height: int
    camera_matrix: tuple[tuple[float, ...], ...]
    dist_coeffs: tuple[float, ...]
    reprojection_rmse_px: float
    num_frames: int
    focus: int | None = None
    exposure: int | None = None
    device_name: str = ""

    def __post_init__(self) -> None:
        """Validate matrix dimensions and finite positive image resolution."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Intrinsics width and height must be positive")
        if len(self.camera_matrix) != 3 or any(len(row) != 3 for row in self.camera_matrix):
            raise ValueError("camera_matrix must be 3x3")
        if len(self.dist_coeffs) < 4:
            raise ValueError("dist_coeffs must contain at least 4 distortion coefficients")

    def k_matrix(self) -> np.ndarray:
        """Return the 3x3 float64 pinhole camera matrix K."""
        return np.asarray(self.camera_matrix, dtype=np.float64)

    def dist_array(self) -> np.ndarray:
        """Return the 1D float64 OpenCV distortion coefficient vector."""
        return np.asarray(self.dist_coeffs, dtype=np.float64)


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
