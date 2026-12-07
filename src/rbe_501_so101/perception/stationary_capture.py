"""Multi-frame stationary perception aggregation, pure-source selection, and debug snapshots."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from rbe_501_so101.config import (
    CubeCvConfig,
    CubeDetectorMode,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
)
from rbe_501_so101.core.geometry import FrameId, FramePose
from rbe_501_so101.core.types import DetectedObject, SceneObservation, WorldModel
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.cube_localizer import CubeLocalizer, build_cube_localizer
from rbe_501_so101.perception.detection import Detection, TagDetector
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationError, SceneEstimate
from rbe_501_so101.perception.physical_setup import PhysicalSetup
from rbe_501_so101.perception.planar import PlanarLocalizer
from rbe_501_so101.perception.usb_camera import UsbCamera

_APRILTAG_SOURCE = "apriltag_planar"
_CUBE_TOP_TAG_ID = 1
_WIREFRAME_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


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
    max_cv_yaw_spread_rad: float = math.radians(5.0)
    required_anchors: tuple[int, ...] = (0, 6)

    def __post_init__(self) -> None:
        """Reject non-positive frame counts or spread limits."""
        if self.num_frames < 1:
            raise ValueError("num_frames must be >= 1")
        if self.max_xy_spread_m <= 0.0 or self.max_yaw_spread_rad <= 0.0 or self.max_cv_yaw_spread_rad <= 0.0:
            raise ValueError("spread thresholds must be positive")

    @classmethod
    def from_pick_place(cls, cfg: PhysicalPickPlaceConfig) -> StationaryCaptureConfig:
        """Build stationary capture thresholds from `PhysicalPickPlaceConfig`."""
        return cls(
            num_frames=cfg.stationary_frames,
            max_xy_spread_m=cfg.stationary_max_xy_spread_m,
            max_yaw_spread_rad=cfg.stationary_max_yaw_spread_rad,
            max_cv_yaw_spread_rad=cfg.stationary_max_cv_yaw_spread_rad,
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


def circular_mean_mod90_rad(angles_rad: Sequence[float]) -> float:
    """Compute 4-fold symmetric circular mean angle in `[0, pi/2)`."""
    arr = np.asarray(angles_rad, dtype=float)
    mean = float(np.arctan2(np.mean(np.sin(4.0 * arr)), np.mean(np.cos(4.0 * arr))) / 4.0)
    return float(mean % (math.pi / 2.0))


def angular_diff_mod90_rad(a: float, b: float) -> float:
    """Shortest signed angular difference `a - b` modulo `pi/2`, wrapped into `[-pi/4, pi/4)`."""
    half_pi = math.pi / 2.0
    quarter_pi = math.pi / 4.0
    return float((a - b + quarter_pi) % half_pi - quarter_pi)


def _select_pure_cube_frames(frames: Sequence[SceneEstimate]) -> list[SceneEstimate]:
    """Select one pure cube detector source from a burst without blending biased sensors."""
    by_source: dict[str, list[SceneEstimate]] = {}
    for frame in frames:
        by_source.setdefault(frame.cube_source, []).append(frame)
    if len(by_source) == 1:
        return list(frames)
    min_at_votes = math.ceil(len(frames) / 2)
    if len(by_source.get(_APRILTAG_SOURCE, ())) >= min_at_votes:
        return by_source[_APRILTAG_SOURCE]
    return max(by_source.values(), key=len)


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
        cube_frames = _select_pure_cube_frames(frames)
        use_mod90 = any(f.cube_yaw_mod90 for f in cube_frames)
        cube_pose, cube_xy_spread, cube_yaw_spread = _aggregate_poses(
            [f.base_from_cube for f in cube_frames], mod90=use_mod90
        )
        dest_pose, dest_xy_spread, _ = _aggregate_poses(
            [f.base_from_destination for f in frames], mod90=False
        )
        self._check_spreads(cube_xy_spread, dest_xy_spread, cube_yaw_spread, use_mod90=use_mod90)
        last = frames[-1]
        cube_last = cube_frames[-1]
        mean_conf = float(np.mean([f.cube_confidence for f in cube_frames]))
        merged = SceneEstimate(
            base_from_cube=cube_pose,
            base_from_destination=dest_pose,
            base_from_camera=last.base_from_camera,
            cube_tag_ids=cube_last.cube_tag_ids,
            anchor_ids=last.anchor_ids,
            timestamp_s=last.timestamp_s,
            cube_source=cube_last.cube_source,
            cube_confidence=mean_conf,
            cube_yaw_mod90=use_mod90,
        )
        return StationarySceneResult(merged, len(frames), cube_xy_spread, dest_xy_spread, cube_yaw_spread)

    def capture_observation(self, prior: WorldModel | None = None) -> SceneObservation:
        """Adapter exposing this single-cube capturer as a stateless `SceneObservation` producer."""
        del prior
        result = self.capture()
        est = result.estimate
        cube = DetectedObject(
            object_id="cube_0",
            pose=FramePose(FrameId.ROBOT_MOUNT, est.base_from_cube),
            side_m=0.0254,
            source=est.cube_source,
            confidence=float(est.cube_confidence),
            yaw_mod90=bool(est.cube_yaw_mod90),
            stack_level=0,
        )
        return SceneObservation(
            objects=(cube,),
            zones={"destination": FramePose(FrameId.ROBOT_MOUNT, est.base_from_destination)},
            base_from_camera=FramePose(FrameId.ROBOT_MOUNT, est.base_from_camera),
            anchor_ids=est.anchor_ids,
            timestamp_s=est.timestamp_s,
        )

    def _capture_validated_frame(self) -> SceneEstimate:
        """Read one frame and require every configured anchor tag to be present."""
        estimate = self._source.capture_estimate()
        missing = [a for a in self._cfg.required_anchors if a not in estimate.anchor_ids]
        if missing:
            raise LocalizationError(f"Missing required anchor(s): {missing}")
        return estimate

    def _check_spreads(self, cube_xy: float, dest_xy: float, cube_yaw: float, *, use_mod90: bool = False) -> None:
        """Reject frame batches whose position or yaw jitter exceeds configured limits."""
        if cube_xy > self._cfg.max_xy_spread_m:
            raise LocalizationError(
                f"Cube XY spread {cube_xy * 1000:.2f} mm exceeds {self._cfg.max_xy_spread_m * 1000:.2f} mm"
            )
        if dest_xy > self._cfg.max_xy_spread_m:
            raise LocalizationError(
                f"Destination XY spread {dest_xy * 1000:.2f} mm exceeds {self._cfg.max_xy_spread_m * 1000:.2f} mm"
            )
        yaw_limit = self._cfg.max_cv_yaw_spread_rad if use_mod90 else self._cfg.max_yaw_spread_rad
        if cube_yaw > yaw_limit:
            raise LocalizationError(
                f"Cube yaw spread {math.degrees(cube_yaw):.2f} deg exceeds "
                f"{math.degrees(yaw_limit):.2f} deg"
            )


def _aggregate_poses(poses: Sequence[Pose], *, mod90: bool = False) -> tuple[Pose, float, float]:
    """Return `(median_xyz + circular_mean_yaw Pose, max_xy_spread_m, max_yaw_spread_rad)`."""
    positions = np.array([p.position for p in poses], dtype=float)
    yaws = [float(p.yaw) for p in poses]
    med_pos = np.median(positions, axis=0)
    mean_yaw = circular_mean_mod90_rad(yaws) if mod90 else circular_mean_rad(yaws)
    diff_fn = angular_diff_mod90_rad if mod90 else angular_diff_rad
    xy_spread = float(np.max(np.linalg.norm(positions[:, :2] - med_pos[:2], axis=1)))
    yaw_spread = float(max(abs(diff_fn(y, mean_yaw)) for y in yaws))
    return Pose.euler_z(mean_yaw, med_pos), xy_spread, yaw_spread


@runtime_checkable
class ObservationSource(Protocol):
    """Supplies single-frame multi-object `SceneObservation` snapshots."""

    def capture_observation(self, prior: WorldModel | None = None) -> SceneObservation:
        """Capture and localize workspace objects for one frame."""
        ...


@dataclass(frozen=True)
class StationaryObservationResult:
    """Aggregated multi-object `SceneObservation` with per-object spread diagnostics."""

    observation: SceneObservation
    num_frames: int
    xy_spreads_m: dict[str, float]
    yaw_spreads_rad: dict[str, float]


class StationaryObservationCapturer:
    """Multi-object `SceneObserver` aggregating `N` stationary frames with spread rejection."""

    def __init__(
        self,
        source: ObservationSource,
        cfg: StationaryCaptureConfig = StationaryCaptureConfig(),
    ) -> None:
        self._source = source
        self._cfg = cfg

    def capture(self, prior: WorldModel | None = None) -> SceneObservation:
        """Capture, aggregate, and validate a stateless `SceneObservation`."""
        return self.capture_with_diagnostics(prior=prior).observation

    def capture_with_diagnostics(self, prior: WorldModel | None = None) -> StationaryObservationResult:
        """Flush stale frames (if supported), capture `num_frames`, aggregate objects & zones."""
        flush = getattr(self._source, "flush", None)
        if callable(flush):
            flush()
        frames = [self._capture_validated(prior) for _ in range(self._cfg.num_frames)]
        objects, xy_spreads, yaw_spreads = self._aggregate_objects(frames)
        zones = self._aggregate_zones(frames)
        last = frames[-1]
        merged = SceneObservation(
            objects=objects,
            zones=zones,
            base_from_camera=last.base_from_camera,
            anchor_ids=last.anchor_ids,
            timestamp_s=last.timestamp_s,
        )
        return StationaryObservationResult(merged, len(frames), xy_spreads, yaw_spreads)

    def _capture_validated(self, prior: WorldModel | None) -> SceneObservation:
        obs = self._source.capture_observation(prior=prior)
        missing = [a for a in self._cfg.required_anchors if a not in obs.anchor_ids]
        if missing:
            raise LocalizationError(f"Missing required anchor(s): {missing}")
        return obs

    def _aggregate_objects(
        self, frames: Sequence[SceneObservation]
    ) -> tuple[tuple[DetectedObject, ...], dict[str, float], dict[str, float]]:
        by_id: dict[str, list[DetectedObject]] = {}
        for f in frames:
            for obj in f.objects:
                by_id.setdefault(obj.object_id, []).append(obj)
        aggregated: list[DetectedObject] = []
        xy_spreads: dict[str, float] = {}
        yaw_spreads: dict[str, float] = {}
        for obj_id, samples in by_id.items():
            use_mod90 = any(s.yaw_mod90 for s in samples)
            pose, xy_sp, yaw_sp = _aggregate_poses([s.pose.pose for s in samples], mod90=use_mod90)
            self._validate_spread(obj_id, xy_sp, yaw_sp, use_mod90=use_mod90)
            xy_spreads[obj_id] = xy_sp
            yaw_spreads[obj_id] = yaw_sp
            latest = samples[-1]
            aggregated.append(
                DetectedObject(
                    object_id=obj_id,
                    pose=FramePose(latest.pose.frame, pose),
                    side_m=latest.side_m,
                    source=latest.source,
                    confidence=float(np.mean([s.confidence for s in samples])),
                    yaw_mod90=use_mod90,
                    stack_level=int(round(float(np.median([s.stack_level for s in samples])))),
                )
            )
        return tuple(aggregated), xy_spreads, yaw_spreads

    def _aggregate_zones(self, frames: Sequence[SceneObservation]) -> dict[str, FramePose]:
        by_zone: dict[str, list[FramePose]] = {}
        for f in frames:
            for name, fp in f.zones.items():
                by_zone.setdefault(name, []).append(fp)
        out: dict[str, FramePose] = {}
        for name, samples in by_zone.items():
            pose, xy_sp, _ = _aggregate_poses([s.pose for s in samples], mod90=False)
            if xy_sp > self._cfg.max_xy_spread_m:
                raise LocalizationError(
                    f"Zone '{name}' XY spread {xy_sp * 1000:.2f} mm exceeds {self._cfg.max_xy_spread_m * 1000:.2f} mm"
                )
            out[name] = FramePose(samples[-1].frame, pose)
        return out

    def _validate_spread(self, label: str, xy_sp: float, yaw_sp: float, *, use_mod90: bool) -> None:
        if xy_sp > self._cfg.max_xy_spread_m:
            raise LocalizationError(
                f"Object '{label}' XY spread {xy_sp * 1000:.2f} mm exceeds {self._cfg.max_xy_spread_m * 1000:.2f} mm"
            )
        yaw_limit = self._cfg.max_cv_yaw_spread_rad if use_mod90 else self._cfg.max_yaw_spread_rad
        if yaw_sp > yaw_limit:
            raise LocalizationError(
                f"Object '{label}' yaw spread {math.degrees(yaw_sp):.2f} deg exceeds {math.degrees(yaw_limit):.2f} deg"
            )


def _draw_cube_wireframe(
    bgr: np.ndarray,
    frame: CameraFrame,
    estimate: SceneEstimate,
    cube_side_m: float,
) -> None:
    """Project and draw a cyan 3D wireframe box around `estimate.base_from_cube`."""
    h = cube_side_m / 2.0
    local = np.array(
        [
            [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
            [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
        ],
        dtype=float,
    )
    pts_base = local @ estimate.base_from_cube.matrix[:3, :3].T + estimate.base_from_cube.position
    cam_from_base = estimate.base_from_camera.inverse()
    rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]
    pts = cv2.projectPoints(pts_base, rvec, cam_from_base.position, frame.intrinsic, frame.distortion)[0].reshape(8, 2)
    pts_int = np.round(pts).astype(int)
    for i, j in _WIREFRAME_EDGES:
        cv2.line(bgr, tuple(pts_int[i]), tuple(pts_int[j]), (255, 255, 0), 2, cv2.LINE_AA)


def _format_capture_banner(
    found_ids: list[int],
    expected_ids: Sequence[int],
    estimate: SceneEstimate | None,
    error_msg: str | None,
) -> tuple[str, tuple[int, int, int]]:
    """Build status banner text and BGR color for `save_annotated_capture`."""
    if error_msg:
        return f"Detected: {found_ids}  |  ERROR: {error_msg}", (0, 0, 255)
    if estimate is not None:
        return (
            f"Detected: {found_ids}  |  Cube: {estimate.cube_source} (conf={estimate.cube_confidence:.2f})",
            (0, 220, 0),
        )
    missing_ids = sorted(set(expected_ids) - set(found_ids))
    status = f"Detected: {found_ids}" + (f"  |  MISSING: {missing_ids}" if missing_ids else "  |  ALL OK")
    return status, ((0, 0, 255) if missing_ids else (0, 220, 0))


def save_annotated_capture(
    frame_rgb: np.ndarray,
    detections: Sequence[Detection],
    expected_ids: Sequence[int],
    path: Path,
    *,
    frame: CameraFrame | None = None,
    estimate: SceneEstimate | None = None,
    cube_side_m: float = 0.0254,
    error_msg: str | None = None,
) -> None:
    """Save an annotated debug JPEG with detected tags, optional 3D cube wireframe, and status banner."""
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    found_ids = sorted({d.tag_id for d in detections})
    for det in detections:
        pts = np.round(det.corners).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(bgr, [pts], isClosed=True, color=(0, 255, 0), thickness=3)
        cx, cy = (int(round(det.center[0])), int(round(det.center[1])))
        cv2.putText(bgr, f"ID {det.tag_id}", (cx - 28, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    if estimate is not None and frame is not None:
        _draw_cube_wireframe(bgr, frame, estimate, cube_side_m)
    status, color = _format_capture_banner(found_ids, expected_ids, estimate, error_msg)
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 44), (20, 20, 20), thickness=-1)
    cv2.putText(bgr, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.80, color, 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)


class UsbEstimateSource:
    """Live USB camera `EstimateSource` using `PhysicalSetup` + pluggable `CubeLocalizer`."""

    def __init__(
        self,
        setup_path: Path,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        anchor_fit: str = "joint",
        snapshot_path: Path | None = None,
        cube_localizer: CubeLocalizer | None = None,
        cube_detector_mode: CubeDetectorMode = CubeDetectorMode.HYBRID,
        cube_cv_cfg: CubeCvConfig = CubeCvConfig(),
    ) -> None:
        self._setup = PhysicalSetup.load(setup_path, anchor_fit)
        self._env_cfg = env_cfg
        self._detector = TagDetector()
        self._cube_detector_mode = cube_detector_mode
        resolved_localizer = cube_localizer or build_cube_localizer(
            cube_detector_mode, self._setup.plane, cube_cv_cfg, env_cfg
        )
        self._localizer = PlanarLocalizer(
            self._setup.localization, self._setup.plane, cube_localizer=resolved_localizer
        )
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

    def _detection_sizes(self) -> dict[int, float]:
        """Omit cube top Tag 1 from AprilTag detection when running in `cv_only` mode."""
        if self._cube_detector_mode is CubeDetectorMode.CV_ONLY:
            return {tid: sz for tid, sz in self._setup.sizes.items() if tid != _CUBE_TOP_TAG_ID}
        return self._setup.sizes

    def capture_estimate(self) -> SceneEstimate:
        """Capture one frame, localize, and always save an annotated snapshot via `try/finally`."""
        if self._cam is None:
            self.open()
        assert self._cam is not None
        frame = self._cam.capture()
        detect_sizes = self._detection_sizes()
        detections = self._detector.detect(frame, detect_sizes)
        estimate: SceneEstimate | None = None
        error_msg: str | None = None
        try:
            estimate = self._localizer.estimate_frame(frame, detections)
            return estimate
        except LocalizationError as exc:
            error_msg = str(exc)
            raise
        finally:
            if self._snapshot_path is not None:
                save_annotated_capture(
                    frame.image,
                    detections,
                    tuple(detect_sizes),
                    self._snapshot_path,
                    frame=frame,
                    estimate=estimate,
                    cube_side_m=self._setup.localization.cube_side_m,
                    error_msg=error_msg,
                )

    def close(self) -> None:
        """Release the underlying USB camera handle."""
        if self._cam is not None:
            self._cam.close()
            self._cam = None
