"""Physical calibration storage and offline ChArUco estimation, independent of MuJoCo."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from rbe_501_so101.perception.detection import DICTIONARY_ID


@dataclass(frozen=True)
class Calibration:
    """Intrinsics apply only to the recorded image dimensions and camera settings."""

    width: int
    height: int
    intrinsic: np.ndarray
    distortion: np.ndarray
    camera_model: str
    rms_px: float

    def __post_init__(self) -> None:
        """Reject missing, nonfinite or singular calibration values."""
        if self.intrinsic.shape != (3, 3) or not np.all(np.isfinite(self.intrinsic)):
            raise ValueError("Finite 3x3 camera matrix required")
        if min(self.width, self.height, self.intrinsic[0, 0], self.intrinsic[1, 1]) <= 0:
            raise ValueError("Positive dimensions and focal lengths required")
        if self.distortion.size not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(self.distortion)):
            raise ValueError("Valid OpenCV distortion coefficients required")
        if not np.allclose(self.intrinsic[2], [0, 0, 1]) or np.linalg.det(self.intrinsic) <= 0:
            raise ValueError("Invalid camera matrix homogeneous row or determinant")
        if not np.isfinite(self.rms_px) or self.rms_px < 0:
            raise ValueError("Finite nonnegative calibration RMS error required")


@dataclass(frozen=True)
class CalibrationRepository:
    """Persist calibration separately from provisional simulation configuration."""

    path: Path

    def save(self, calibration: Calibration, metadata: dict) -> None:
        """Refuse to overwrite a previous physical calibration."""
        record = asdict(calibration)
        record["intrinsic"] = calibration.intrinsic.tolist()
        record["distortion"] = calibration.distortion.tolist()
        record["metadata"] = metadata
        with self.path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)

    def load(self) -> Calibration:
        """Validate recorded camera parameters instead of accepting template placeholders."""
        record = json.loads(self.path.read_text(encoding="utf-8"))
        record.pop("metadata", None)
        record["intrinsic"] = np.asarray(record["intrinsic"], dtype=float)
        record["distortion"] = np.asarray(record["distortion"], dtype=float)
        return Calibration(**record)


@dataclass(frozen=True)
class BoardConfig:
    """Proposed board; verify rendered ID map and legacy convention against the actual print."""

    squares_x: int = 7
    squares_y: int = 5
    square_m: float = .025
    marker_m: float = .018
    legacy_pattern: bool = False
    marker_ids: tuple[int, ...] = tuple(range(17))

    def board(self):
        """Build an explicit ID layout; never silently infer the printed board identity."""
        dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY_ID)
        board = cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_m,
                                     self.marker_m, dictionary, np.array(self.marker_ids, dtype=np.int32))
        board.setLegacyPattern(self.legacy_pattern)
        return board


def calibrate_images(paths: list[Path], cfg: BoardConfig, camera_model: str) -> tuple[Calibration, dict]:
    """Estimate from 20+ accepted diverse images; diversity still requires human inspection."""
    detector = cv2.aruco.CharucoDetector(cfg.board())
    corners, ids, accepted, resolution = [], [], [], None
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        size = (image.shape[1], image.shape[0])
        if resolution is not None and size != resolution:
            raise ValueError("All calibration images must have the same resolution")
        resolution = size
        found, labels, _, _ = detector.detectBoard(image)
        if labels is not None and len(labels) >= 8:
            corners.append(found)
            ids.append(labels)
            accepted.append(str(path))
    if len(accepted) < 20:
        raise ValueError(f"Need at least 20 accepted board views, found {len(accepted)}")
    rms, matrix, distortion, _, _ = cv2.aruco.calibrateCameraCharuco(corners, ids, cfg.board(), resolution, None, None)
    return Calibration(*resolution, matrix, distortion.ravel(), camera_model, float(rms)), {"accepted_images": accepted, "board": asdict(cfg)}
