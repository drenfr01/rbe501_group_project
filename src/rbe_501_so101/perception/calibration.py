"""Physical calibration storage, offline ChArUco estimation, and live V4L2 calibration tools."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from rbe_501_so101.perception.detection import DICTIONARY_ID
from rbe_501_so101.perception.tag_sheet import TagSheetConfig
from rbe_501_so101.perception.types import (
    CameraIntrinsics,
    CameraStreamConfig,
    CharucoDetection,
    IntrinsicCalibrationResult,
)

CALIBRATION_SCHEMA_VERSION = 1
MIN_CORNERS_PER_VIEW = 6
MIN_VIEWS_FOR_CALIBRATION = 6
DEFAULT_CALIBRATION_PATH = Path("data/calibration/camera_calibration.json")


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
        if record.get("schema") == CALIBRATION_SCHEMA_VERSION and isinstance(record.get("intrinsics"), dict):
            raw = record["intrinsics"]
            return Calibration(
                width=int(raw["width"]),
                height=int(raw["height"]),
                intrinsic=np.asarray(raw["camera_matrix"], dtype=float),
                distortion=np.asarray(raw["dist_coeffs"], dtype=float),
                camera_model=str(raw.get("device_name") or "unknown"),
                rms_px=float(raw["reprojection_rmse_px"]),
            )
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
        board = cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_m,
            self.marker_m,
            dictionary,
            np.array(self.marker_ids, dtype=np.int32),
        )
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
    return Calibration(*resolution, matrix, distortion.ravel(), camera_model, float(rms)), {
        "accepted_images": accepted,
        "board": asdict(cfg),
    }


def measure_sharpness(frame: np.ndarray) -> float:
    """Return Laplacian variance of an image (higher means sharper edges)."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_diverse_detection(
    accepted: Sequence[CharucoDetection],
    candidate: CharucoDetection,
    min_shift_px: float = 40.0,
) -> bool:
    """True when the candidate board centroid moved far enough from prior accepted views."""
    if not accepted:
        return True
    center = candidate.centroid_px
    return all(float(np.linalg.norm(center - prev.centroid_px)) >= min_shift_px for prev in accepted)


class CharucoCalibrator:
    """Detect ChArUco corners and solve OpenCV pinhole camera intrinsics."""

    def __init__(self, cfg: TagSheetConfig = TagSheetConfig()) -> None:
        """Build the ChArUco board and detector matching the printed calibration sheet."""
        self.cfg = cfg
        dictionary = cv2.aruco.getPredefinedDictionary(cfg.dictionary_id)
        self.board = cv2.aruco.CharucoBoard(
            (cfg.charuco_cols, cfg.charuco_rows),
            cfg.charuco_square_mm / 1000.0,
            cfg.charuco_marker_mm / 1000.0,
            dictionary,
        )
        self.detector = cv2.aruco.CharucoDetector(self.board)

    def detect(self, frame_bgr: np.ndarray, min_corners: int = MIN_CORNERS_PER_VIEW) -> CharucoDetection | None:
        """Detect ChArUco corners in a BGR frame; return None if too few corners are found."""
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _, marker_ids = self.detector.detectBoard(gray)
        if corners is None or ids is None or len(ids) < min_corners:
            return None
        num_markers = 0 if marker_ids is None else int(len(marker_ids))
        return CharucoDetection(corners=corners.astype(np.float32), ids=ids.astype(np.int32), num_markers=num_markers)

    def calibrate(
        self,
        detections: Sequence[CharucoDetection],
        image_size: tuple[int, int],
        focus: int | None = None,
        exposure: int | None = None,
        device_name: str = "",
    ) -> IntrinsicCalibrationResult:
        """Solve pinhole camera matrix and distortion coefficients from ChArUco detections."""
        if len(detections) < MIN_VIEWS_FOR_CALIBRATION:
            raise ValueError(f"Need at least {MIN_VIEWS_FOR_CALIBRATION} valid ChArUco views")
        obj_points, img_points = self._match_views(detections)
        pinhole_flags = cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
        rmse, k_mat, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, image_size, None, None, flags=pinhole_flags
        )
        per_frame = _per_frame_rmse(obj_points, img_points, rvecs, tvecs, k_mat, dist)
        intrinsics = CameraIntrinsics(
            width=int(image_size[0]),
            height=int(image_size[1]),
            camera_matrix=np.asarray(k_mat, dtype=np.float64),
            dist_coeffs=np.asarray(dist, dtype=np.float64).ravel(),
            reprojection_rmse_px=float(rmse),
            num_frames=len(detections),
            focus=focus,
            exposure=exposure,
            device_name=device_name,
        )
        return IntrinsicCalibrationResult(intrinsics=intrinsics, per_frame_rmse_px=per_frame)

    def _match_views(self, detections: Sequence[CharucoDetection]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Convert detected ChArUco corners and IDs into 3D/2D correspondence lists."""
        obj_points: list[np.ndarray] = []
        img_points: list[np.ndarray] = []
        for det in detections:
            obj, img = self.board.matchImagePoints(det.corners, det.ids)
            if obj is not None and img is not None and len(obj) >= MIN_CORNERS_PER_VIEW:
                obj_points.append(obj)
                img_points.append(img)
        if len(obj_points) < MIN_VIEWS_FOR_CALIBRATION:
            raise ValueError("Not enough valid matched ChArUco views for calibration")
        return obj_points, img_points


def _per_frame_rmse(
    obj_points: Sequence[np.ndarray],
    img_points: Sequence[np.ndarray],
    rvecs: Sequence[np.ndarray],
    tvecs: Sequence[np.ndarray],
    k_mat: np.ndarray,
    dist: np.ndarray,
) -> tuple[float, ...]:
    """Compute per-view reprojection RMSE in pixels for outlier inspection."""
    errors: list[float] = []
    for obj, img, rvec, tvec in zip(obj_points, img_points, rvecs, tvecs, strict=True):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, k_mat, dist)
        diff = img.reshape(-1, 2) - projected.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))))
    return tuple(errors)


class OpenCVFrameSource:
    """V4L2/OpenCV camera wrapper with deterministic codec, focus, and exposure setup."""

    def __init__(self, cfg: CameraStreamConfig = CameraStreamConfig()) -> None:
        """Open the camera, apply locked focus/exposure if requested, and warm up frames."""
        self.cfg = cfg
        self._cap = cv2.VideoCapture(cfg.device, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera device: {cfg.device}")
        self._configure(cfg)
        for _ in range(cfg.warmup_frames):
            self._cap.read()

    def _configure(self, cfg: CameraStreamConfig) -> None:
        """Apply MJPG fourcc, resolution, FPS, and optional manual focus/exposure."""
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.fourcc))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        if cfg.focus is not None:
            self._cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            self._cap.set(cv2.CAP_PROP_FOCUS, cfg.focus)
        if cfg.exposure is not None:
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            self._cap.set(cv2.CAP_PROP_EXPOSURE, cfg.exposure)

    def set_focus(self, focus: int, settle_frames: int = 8) -> None:
        """Disable autofocus, apply a manual focus value, and drain settling frames."""
        self._cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self._cap.set(cv2.CAP_PROP_FOCUS, focus)
        for _ in range(settle_frames):
            self._cap.read()

    def read(self) -> np.ndarray:
        """Read one BGR frame or raise RuntimeError on capture failure."""
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame from {self.cfg.device}")
        return frame

    def close(self) -> None:
        """Release the underlying V4L2 camera handle."""
        self._cap.release()

    def __enter__(self) -> "OpenCVFrameSource":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


@dataclass(frozen=True)
class CameraCalibrationRepository:
    """Persist and validate versioned camera calibration JSON files."""

    path: Path = DEFAULT_CALIBRATION_PATH

    def save_intrinsics(self, intrinsics: CameraIntrinsics) -> Path:
        """Save calibrated intrinsics while preserving any existing extra sections."""
        payload = self._read_raw() if self.path.exists() else {"schema": CALIBRATION_SCHEMA_VERSION}
        payload["schema"] = CALIBRATION_SCHEMA_VERSION
        payload["intrinsics"] = {
            "width": int(intrinsics.width),
            "height": int(intrinsics.height),
            "camera_matrix": intrinsics.k_matrix().tolist(),
            "dist_coeffs": intrinsics.dist_array().tolist(),
            "reprojection_rmse_px": float(intrinsics.reprojection_rmse_px),
            "num_frames": int(intrinsics.num_frames),
            "focus": intrinsics.focus,
            "exposure": intrinsics.exposure,
            "device_name": intrinsics.device_name,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return self.path

    def load_intrinsics(self) -> CameraIntrinsics:
        """Load and validate CameraIntrinsics from disk."""
        payload = self._read_raw()
        if payload.get("schema") != CALIBRATION_SCHEMA_VERSION or "intrinsics" not in payload:
            raise ValueError(f"Invalid calibration schema in {self.path}")
        raw = payload["intrinsics"]
        return CameraIntrinsics(
            width=int(raw["width"]),
            height=int(raw["height"]),
            camera_matrix=np.asarray(raw["camera_matrix"], dtype=np.float64),
            dist_coeffs=np.asarray(raw["dist_coeffs"], dtype=np.float64).ravel(),
            reprojection_rmse_px=float(raw["reprojection_rmse_px"]),
            num_frames=int(raw["num_frames"]),
            focus=None if raw.get("focus") is None else int(raw["focus"]),
            exposure=None if raw.get("exposure") is None else int(raw["exposure"]),
            device_name=str(raw.get("device_name", "")),
        )

    def _read_raw(self) -> dict:
        """Read raw JSON payload from the repository file."""
        return json.loads(self.path.read_text(encoding="utf-8"))
