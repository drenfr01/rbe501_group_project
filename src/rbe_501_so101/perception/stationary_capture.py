"""Multi-frame stationary AprilTag localization with spread validation and strict 4-tag checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from rbe_501_so101.config import PhysicalEnvironmentConfig, PhysicalPickPlaceConfig
from rbe_501_so101.perception.detection import Detection, TagDetector
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationError, SceneEstimate
from rbe_501_so101.perception.physical_setup import PhysicalSetup
from rbe_501_so101.perception.planar import PlanarLocalizer
from rbe_501_so101.perception.usb_camera import UsbCamera


@runtime_checkable
class EstimateSource(Protocol):
    """Supplies single-frame `SceneEstimate` measurements in `robot_mount` coordinates."""

    def capture_estimate(self) -> SceneEstimate:
        """Capture and localize one stationary frame or raise `LocalizationError`."""
        ...


@dataclass(frozen=True)
class StationaryCaptureConfig:
    """Aggregation count and consistency thresholds for Photo 1 / Photo 2 captures."""

    num_frames: int = 5
    max_xy_spread_m: float = 0.0015
    max_yaw_spread_rad: float = math.radians(2.0)
    required_anchors: tuple[int, ...] = (0, 6)

    def __post_init__(self) -> None:
        """Reject non-positive frame counts or spread limits."""
        if self.num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        if self.max_xy_spread_m <= 0.0 or self.max_yaw_spread_rad <= 0.0:
            raise ValueError("spread thresholds must be positive")

    @classmethod
    def from_pick_place(cls, cfg: PhysicalPickPlaceConfig) -> StationaryCaptureConfig:
        """Build stationary capture thresholds from `PhysicalPickPlaceConfig`."""
        return cls(
            num_frames=cfg.stationary_frames,
            max_xy_spread_m=cfg.stationary_max_xy_spread_m,
            max_yaw_spread_rad=cfg.stationary_max_yaw_spread_rad,
        )


@dataclass(frozen=True)
class StationarySceneResult:
    """Aggregated stationary scene pose along with frame-to-frame spread diagnostics."""

    estimate: SceneEstimate
    num_frames: int
    cube_xy_spread_m: float
    dest_xy_spread_m: float
    cube_yaw_spread_rad: float


def circular_mean_rad(angles_rad: Sequence[float]) -> float:
    """Compute circular mean angle in (-pi, pi] without wraparound discontinuity."""
    arr = np.asarray(angles_rad, dtype=float)
    return float(np.arctan2(np.mean(np.sin(arr)), np.mean(np.cos(arr))))


def angular_diff_rad(a: float, b: float) -> float:
    """Shortest signed angular difference `a - b` wrapped into (-pi, pi]."""
    return float((a - b + math.pi) % (2.0 * math.pi) - math.pi)


class StationarySceneCapturer:
    """Capture N stationary frames, enforce required anchors, and reject motion/glare spread."""

    def __init__(
        self,
        source: EstimateSource,
        cfg: StationaryCaptureConfig = StationaryCaptureConfig(),
    ) -> None:
        self._source = source
        self._cfg = cfg

    def capture(self) -> StationarySceneResult:
        """Flush stale camera buffers (if supported), capture `num_frames`, and aggregate poses."""
        flush = getattr(self._source, "flush", None)
        if callable(flush):
            flush()
        frames = [self._capture_validated_frame() for _ in range(self._cfg.num_frames)]
        cube_pose, cube_xy_spread, cube_yaw_spread = _aggregate_poses([f.base_from_cube for f in frames])
        dest_pose, dest_xy_spread, _ = _aggregate_poses([f.base_from_destination for f in frames])
        self._check_spreads(cube_xy_spread, dest_xy_spread, cube_yaw_spread)
        last = frames[-1]
        merged = SceneEstimate(
            base_from_cube=cube_pose,
            base_from_destination=dest_pose,
            base_from_camera=last.base_from_camera,
            cube_tag_ids=last.cube_tag_ids,
            anchor_ids=last.anchor_ids,
            timestamp_s=last.timestamp_s,
        )
        return StationarySceneResult(merged, len(frames), cube_xy_spread, dest_xy_spread, cube_yaw_spread)

    def _capture_validated_frame(self) -> SceneEstimate:
        """Read one frame and require every configured anchor tag to be present."""
        estimate = self._source.capture_estimate()
        missing = [a for a in self._cfg.required_anchors if a not in estimate.anchor_ids]
        if missing:
            raise LocalizationError(f"Missing required anchor(s): {missing}")
        return estimate

    def _check_spreads(self, cube_xy: float, dest_xy: float, cube_yaw: float) -> None:
        """Reject frame batches whose position or yaw jitter exceeds configured limits."""
        if cube_xy > self._cfg.max_xy_spread_m:
            raise LocalizationError(
                f"Cube XY spread {cube_xy * 1000:.2f} mm exceeds {self._cfg.max_xy_spread_m * 1000:.2f} mm"
            )
        if dest_xy > self._cfg.max_xy_spread_m:
            raise LocalizationError(
                f"Destination XY spread {dest_xy * 1000:.2f} mm exceeds {self._cfg.max_xy_spread_m * 1000:.2f} mm"
            )
        if cube_yaw > self._cfg.max_yaw_spread_rad:
            raise LocalizationError(
                f"Cube yaw spread {math.degrees(cube_yaw):.2f} deg exceeds "
                f"{math.degrees(self._cfg.max_yaw_spread_rad):.2f} deg"
            )


def _aggregate_poses(poses: Sequence[Pose]) -> tuple[Pose, float, float]:
    """Return `(median_xyz + circular_mean_yaw Pose, max_xy_spread_m, max_yaw_spread_rad)`."""
    positions = np.array([p.position for p in poses], dtype=float)
    yaws = [float(p.yaw) for p in poses]
    med_pos = np.median(positions, axis=0)
    mean_yaw = circular_mean_rad(yaws)
    xy_spread = float(np.max(np.linalg.norm(positions[:, :2] - med_pos[:2], axis=1)))
    yaw_spread = float(max(abs(angular_diff_rad(y, mean_yaw)) for y in yaws))
    return Pose.euler_z(mean_yaw, med_pos), xy_spread, yaw_spread


def save_annotated_capture(
    frame_rgb: np.ndarray,
    detections: Sequence[Detection],
    expected_ids: Sequence[int],
    path: Path,
) -> None:
    """Save an RGB frame as an annotated JPEG showing detected vs. missing AprilTags."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    found_ids = sorted({d.tag_id for d in detections})
    missing_ids = sorted(set(expected_ids) - set(found_ids))
    for det in detections:
        pts = np.round(det.corners).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(bgr, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
        cx, cy = (int(round(det.center[0])), int(round(det.center[1])))
        cv2.putText(bgr, f"ID {det.tag_id}", (cx - 28, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    status = f"Detected: {found_ids}" + (f"  |  MISSING: {missing_ids}" if missing_ids else "  |  ALL OK")
    color = (0, 0, 255) if missing_ids else (0, 220, 0)
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 44), (20, 20, 20), thickness=-1)
    cv2.putText(bgr, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)


class UsbEstimateSource:
    """Live USB camera `EstimateSource` using `PhysicalSetup` + `PlanarLocalizer`."""

    def __init__(
        self,
        setup_path: Path,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        anchor_fit: str = "joint",
        snapshot_path: Path | None = None,
    ) -> None:
        self._setup = PhysicalSetup.load(setup_path, anchor_fit)
        self._env_cfg = env_cfg
        self._detector = TagDetector()
        self._localizer = PlanarLocalizer(self._setup.localization, self._setup.plane)
        self._snapshot_path = snapshot_path
        self._cam: UsbCamera | None = None

    def open(self) -> None:
        """Open `/dev/video*` with locked focus/codec and discard warmup frames."""
        if self._cam is not None:
            return
        cam = UsbCamera(
            self._env_cfg.camera_device,
            self._setup.calibration,
            self._setup.fps,
            backend=cv2.CAP_V4L2,
            focus=self._env_cfg.camera_focus,
            fourcc=self._env_cfg.camera_fourcc,
        )
        for _ in range(self._env_cfg.camera_warmup_frames):
            cam.read_rgb()
        self._cam = cam

    def flush(self) -> None:
        """Drain buffered V4L2 frames before a fresh stationary capture (e.g., Photo 2)."""
        if self._cam is None:
            self.open()
            return
        for _ in range(self._env_cfg.camera_warmup_frames):
            self._cam.read_rgb()

    def capture_estimate(self) -> SceneEstimate:
        """Capture one frame, optionally save an annotated snapshot, and run planar localization."""
        if self._cam is None:
            self.open()
        assert self._cam is not None
        frame = self._cam.capture()
        detections = self._detector.detect(frame, self._setup.sizes)
        if self._snapshot_path is not None:
            save_annotated_capture(frame.image, detections, tuple(self._setup.sizes), self._snapshot_path)
        return self._localizer.estimate_frame(frame, detections)

    def close(self) -> None:
        """Release the underlying USB camera handle."""
        if self._cam is not None:
            self._cam.close()
            self._cam = None
