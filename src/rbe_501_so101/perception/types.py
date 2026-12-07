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


@dataclass(frozen=True, slots=True)
class BGRColor:
    """8-bit OpenCV BGR color triple with channels in `[0, 255]`."""

    b: int
    g: int
    r: int

    def __post_init__(self) -> None:
        """Validate 8-bit BGR channel bounds."""
        if not (0 <= self.b <= 255 and 0 <= self.g <= 255 and 0 <= self.r <= 255):
            raise ValueError(f"BGRColor channels must be in [0, 255], got ({self.b}, {self.g}, {self.r})")

    def as_tuple(self) -> tuple[int, int, int]:
        """Return `(b, g, r)` as a plain 3-tuple for OpenCV drawing calls."""
        return (self.b, self.g, self.r)


@dataclass(frozen=True, slots=True)
class PixelPoint:
    """2D integer pixel coordinate `(x, y)` in an image frame."""

    x: int
    y: int

    def as_tuple(self) -> tuple[int, int]:
        """Return `(x, y)` as a plain 2-tuple."""
        return (self.x, self.y)


@dataclass(frozen=True, slots=True)
class CubePoseIou:
    """Planar 3D cube fit `(x_m, y_m, yaw_rad)` and silhouette overlap IoU."""

    x_m: float
    y_m: float
    yaw_rad: float
    iou: float


@dataclass(frozen=True, slots=True)
class CaptureBanner:
    """Overlay status banner text and OpenCV BGR color."""

    text: str
    color: BGRColor


@dataclass(frozen=True, slots=True)
class SceneAggregateResult:
    """Aggregated multi-frame stationary capture statistics before final `SceneEstimate` packaging."""

    frames_used: int
    cube_positions_m: tuple[np.ndarray, ...]
    cube_yaws_rad: tuple[float, ...]
    dest_positions_m: tuple[np.ndarray, ...] = ()
    anchor_ids: tuple[int, ...] = ()
