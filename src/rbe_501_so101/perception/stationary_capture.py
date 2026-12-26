"""Multi-frame stationary perception aggregation, pure-source selection, and debug snapshots."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import cv2
import numpy as np

from rbe_501_so101.config import (
    CubeCvConfig,
    CubeDetectorMode,
    PhysicalEnvironmentConfig,
)
from rbe_501_so101.core.config import PHYSICAL_CUBE_SIDE_M
from rbe_501_so101.core.config import StationaryCaptureConfig as StationaryCaptureConfig
from rbe_501_so101.core.enums import FailureCategory
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, rotation_error
from rbe_501_so101.core.matching import match_positions_3d
from rbe_501_so101.core.types import (
    CollisionScene,
    DetectedObject,
    ObjectSpec,
    ObstacleBox,
    SceneObservation,
    WorldModel,
)
from rbe_501_so101.core.types import (
    LocalizationError as CoreLocalizationError,
)
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.cube_localizer import CubeLocalizer, build_cube_localizer
from rbe_501_so101.perception.detection import Detection, TagDetector
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationError, SceneEstimate
from rbe_501_so101.perception.object_localizer import MultiObjectLocalizer
from rbe_501_so101.perception.overlay import (
    CameraProjection,
    draw_collision_scene,
    render_geometry_sanity_overlay,
)
from rbe_501_so101.perception.physical_setup import PhysicalSetup
from rbe_501_so101.perception.planar import PlanarLocalizer
from rbe_501_so101.perception.usb_camera import UsbCamera

OverlayStateFn = Callable[
    [],
    tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, CollisionScene | None],
]

_DEFAULT_MAX_POS_DRIFT_M = 0.002
_DEFAULT_MAX_ROT_DRIFT_RAD = math.radians(0.5)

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
        *,
        cube_side_m: float = PHYSICAL_CUBE_SIDE_M,
    ) -> None:
        self._source = source
        self._cfg = cfg
        self._cube_side_m = float(cube_side_m)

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
            side_m=self._cube_side_m,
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


class StationaryEstimateObserver:
    """`SceneObserver` wrapping aggregated single-cube `StationarySceneCapturer` results."""

    def __init__(self, capturer: StationarySceneCapturer, source: EstimateSource) -> None:
        self._capturer = capturer
        self._source = source

    def capture(self, prior: WorldModel | None = None) -> SceneObservation:
        """Capture, aggregate, and convert one stationary cube/destination observation."""
        return self._capturer.capture_observation(prior)

    def read_camera_settings(self) -> dict[str, float | int | str] | None:
        """Read back V4L2 camera settings when the underlying source supports it."""
        reader = getattr(self._source, "read_camera_settings", None)
        if callable(reader):
            return dict(reader())  # type: ignore[arg-type]
        return None

    def close(self) -> None:
        """Release the underlying camera when the estimate source supports `close()`."""
        closer = getattr(self._source, "close", None)
        if callable(closer):
            closer()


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
            image=last.image,
        )
        return StationaryObservationResult(merged, len(frames), xy_spreads, yaw_spreads)

    def read_camera_settings(self) -> dict[str, float | int | str] | None:
        """Read back V4L2 camera settings when the underlying source supports it."""
        reader = getattr(self._source, "read_camera_settings", None)
        if callable(reader):
            return dict(reader())  # type: ignore[arg-type]
        return None

    def set_overlay_state_fn(self, fn: OverlayStateFn | None) -> None:
        """Forward an optional live 3D overlay state provider to the underlying source."""
        setter = getattr(self._source, "set_overlay_state_fn", None)
        if callable(setter):
            setter(fn)

    def close(self) -> None:
        """Release the underlying camera source if it supports `close()`."""
        closer = getattr(self._source, "close", None)
        if callable(closer):
            closer()

    def _capture_validated(self, prior: WorldModel | None) -> SceneObservation:
        obs = self._source.capture_observation(prior=prior)
        _require_world_observation(obs)
        missing = [a for a in self._cfg.required_anchors if a not in obs.anchor_ids]
        if missing:
            raise LocalizationError(f"Missing required anchor(s): {missing}")
        return obs

    def _cluster_burst_detections(self, frames: Sequence[SceneObservation]) -> list[list[DetectedObject]]:
        """Cluster detections across frames within the burst by 3D proximity."""
        clusters: list[list[DetectedObject]] = []
        centers: list[np.ndarray] = []
        max_dist = self._cfg.burst_match_max_dist_m
        for frame in frames:
            if frame.objects:
                _merge_frame_into_clusters(clusters, centers, frame.objects, max_dist)
        return clusters

    @staticmethod
    def _select_pure_object_samples(samples: Sequence[DetectedObject]) -> list[DetectedObject]:
        """Select one pure detector source inside a cluster without blending biased sensors."""
        by_source: dict[str, list[DetectedObject]] = {}
        for sample in samples:
            by_source.setdefault(sample.source, []).append(sample)
        if len(by_source) == 1:
            return list(samples)
        min_at = math.ceil(len(samples) / 2)
        if len(by_source.get(_APRILTAG_SOURCE, ())) >= min_at:
            return by_source[_APRILTAG_SOURCE]
        return max(by_source.values(), key=len)

    def _aggregate_objects(
        self, frames: Sequence[SceneObservation]
    ) -> tuple[tuple[DetectedObject, ...], dict[str, float], dict[str, float]]:
        quorum = self._cfg.resolved_quorum
        clusters = self._cluster_burst_detections(frames)
        aggregated: list[DetectedObject] = []
        xy_spreads: dict[str, float] = {}
        yaw_spreads: dict[str, float] = {}
        for samples in clusters:
            if len(samples) < quorum:
                continue
            pure = self._select_pure_object_samples(samples)
            obj_id = _majority_id(pure)
            use_mod90 = any(s.yaw_mod90 for s in pure)
            pose, xy_sp, yaw_sp = _aggregate_poses([s.pose.pose for s in pure], mod90=use_mod90)
            self._validate_spread(obj_id, xy_sp, yaw_sp, use_mod90=use_mod90)
            xy_spreads[obj_id] = xy_sp
            yaw_spreads[obj_id] = yaw_sp
            latest = pure[-1]
            aggregated.append(
                DetectedObject(
                    object_id=obj_id,
                    pose=FramePose(latest.pose.frame, pose),
                    side_m=latest.side_m,
                    source=latest.source,
                    confidence=float(np.mean([s.confidence for s in pure])),
                    yaw_mod90=use_mod90,
                    stack_level=int(round(float(np.median([s.stack_level for s in pure])))),
                    extents_m=latest.extents_m,
                )
            )
        return tuple(aggregated), xy_spreads, yaw_spreads

    def _aggregate_zones(self, frames: Sequence[SceneObservation]) -> dict[str, FramePose]:
        quorum = self._cfg.resolved_quorum
        by_zone: dict[str, list[FramePose]] = {}
        for f in frames:
            for name, fp in f.zones.items():
                by_zone.setdefault(name, []).append(fp)
        out: dict[str, FramePose] = {}
        for name, samples in by_zone.items():
            if len(samples) < quorum:
                continue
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


def _merge_frame_into_clusters(
    clusters: list[list[DetectedObject]],
    centers: list[np.ndarray],
    objects: Sequence[DetectedObject],
    max_dist: float,
) -> None:
    """Match one frame's detections into existing burst clusters or open new tracks."""
    if not clusters:
        for obj in objects:
            clusters.append([obj])
            centers.append(obj.pose.position.copy())
        return
    prior_xyz = np.asarray(centers, dtype=float)
    det_xyz = np.array([obj.pose.position for obj in objects], dtype=float)
    res = match_positions_3d(prior_xyz, det_xyz, max_distance_m=max_dist)
    for ci, di in res.matched:
        clusters[ci].append(objects[di])
        centers[ci] = np.median(np.array([o.pose.position for o in clusters[ci]], dtype=float), axis=0)
    for di in res.unmatched_det:
        obj = objects[di]
        clusters.append([obj])
        centers.append(obj.pose.position.copy())


def _majority_id(samples: Sequence[DetectedObject]) -> str:
    """Return the most common `object_id` in `samples` with deterministic tie-break."""
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.object_id] = counts.get(sample.object_id, 0) + 1
    return min(counts, key=lambda oid: (-counts[oid], oid))


class _UsbCameraSession:
    """Shared USB camera lifecycle helper for `UsbEstimateSource` and `UsbObservationSource`."""

    def __init__(self, env_cfg: PhysicalEnvironmentConfig, setup: PhysicalSetup) -> None:
        self._env_cfg = env_cfg
        self._setup = setup
        self._cam: UsbCamera | None = None

    def open(self) -> None:
        """Open `/dev/video*` with locked focus/exposure/codec and discard warmup frames."""
        if self._cam is not None:
            return
        cam = UsbCamera(
            self._env_cfg.camera_device,
            self._setup.calibration,
            self._setup.fps,
            backend=cv2.CAP_V4L2,
            focus=self._env_cfg.camera_focus,
            fourcc=self._env_cfg.camera_fourcc,
            exposure=self._env_cfg.camera_exposure,
        )
        for _ in range(self._env_cfg.camera_warmup_frames):
            cam.read_rgb()
        self._cam = cam

    def flush(self) -> None:
        """Drain buffered V4L2 frames before a fresh stationary capture."""
        if self._cam is None:
            self.open()
            return
        for _ in range(self._env_cfg.camera_warmup_frames):
            self._cam.read_rgb()

    def capture(self) -> CameraFrame:
        """Capture one calibrated RGB frame, opening the device lazily if needed."""
        if self._cam is None:
            self.open()
        assert self._cam is not None
        return self._cam.capture()

    def read_camera_settings(self) -> dict[str, float | int | str]:
        """Read back actual V4L2 camera settings after warmup."""
        if self._cam is None:
            self.open()
        assert self._cam is not None
        return self._cam.read_camera_settings()

    def close(self) -> None:
        """Release the underlying USB camera handle."""
        if self._cam is not None:
            self._cam.close()
            self._cam = None


def _require_world_observation(obs: SceneObservation) -> None:
    """Fail fast if a multi-object `SceneObservation` contains any non-`WORLD` pose."""
    if obs.base_from_camera.frame is not FrameId.WORLD:
        raise ValueError(f"StationaryObservationCapturer requires FrameId.WORLD camera pose, got {obs.base_from_camera.frame}")
    for obj in obs.objects:
        if obj.pose.frame is not FrameId.WORLD:
            raise ValueError(
                f"StationaryObservationCapturer requires FrameId.WORLD for '{obj.object_id}', got {obj.pose.frame}"
            )
    for name, zone in obs.zones.items():
        if zone.frame is not FrameId.WORLD:
            raise ValueError(f"StationaryObservationCapturer requires FrameId.WORLD for zone '{name}', got {zone.frame}")


def _serialize_world_model(world: WorldModel | None) -> dict[str, Any] | None:
    """Serialize a `WorldModel` snapshot into JSON-compatible replay metadata."""
    if world is None:
        return None
    return {
        "held_object_id": world.held_object_id,
        "objects": {
            oid: {
                "frame": str(obj.pose.frame),
                "xyz_m": [float(v) for v in obj.pose.position],
                "yaw_rad": float(obj.pose.yaw),
                "side_m": float(obj.side_m),
                "status": str(obj.status),
                "support_id": obj.support_id,
                "stack_level": int(obj.stack_level),
                "is_visible": bool(obj.is_visible),
                "last_observed_s": obj.last_observed_s,
            }
            for oid, obj in world.objects.items()
        },
    }


def _render_3d_overlay_rgb(
    frame: CameraFrame,
    obs: SceneObservation | None,
    overlay_state_fn: OverlayStateFn | None,
) -> np.ndarray:
    """Render 3D sanity overlay (TCP axes, pinch points, obstacles) or detected boxes onto RGB."""
    if obs is None or obs.world_from_camera.frame is not FrameId.WORLD:
        return frame.image
    proj = CameraProjection.from_frame(frame, obs.world_from_camera.pose)
    if overlay_state_fn is not None:
        tcp_pos, tcp_rot, pick_pt, held_pt, scene = overlay_state_fn()
        return render_geometry_sanity_overlay(
            frame.image,
            proj,
            tcp_pos,
            tcp_rot,
            pick_pinch_world=pick_pt,
            held_pinch_world=held_pt,
            scene=scene,
        )
    canvas = frame.image.copy()
    boxes = tuple(
        ObstacleBox(
            object_id=o.object_id,
            center_world_m=o.pose.position.copy(),
            half_extents_m=np.asarray(o.resolved_extents_m, dtype=float) / 2.0,
            yaw_rad=o.pose.yaw,
        )
        for o in obs.objects
        if o.pose.frame is FrameId.WORLD
    )
    if boxes:
        draw_collision_scene(canvas, proj, CollisionScene(static_obstacles=boxes))
    return canvas


def _save_observation_artifacts(
    artifacts_dir: Path,
    idx: int,
    frame: CameraFrame,
    detections: Sequence[Detection],
    expected_ids: Sequence[int],
    obs: SceneObservation | None,
    error_msg: str | None,
    *,
    prior: WorldModel | None = None,
    overlay_state_fn: OverlayStateFn | None = None,
) -> None:
    """Persist timestamped raw PNG, 3D-annotated JPEG overlay, and replay JSON (with extrinsics & WorldModel)."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    prefix = artifacts_dir / f"obs_{idx:03d}"
    cv2.imwrite(str(prefix.with_name(f"{prefix.name}_raw.png")), cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR))
    overlay_rgb = _render_3d_overlay_rgb(frame, obs, overlay_state_fn)
    save_annotated_capture(
        overlay_rgb,
        detections,
        expected_ids,
        prefix.with_name(f"{prefix.name}_overlay.jpg"),
        error_msg=error_msg,
    )
    payload: dict[str, Any] = {
        "index": idx,
        "timestamp_s": float(frame.timestamp_s),
        "error": error_msg,
        "world_from_camera_4x4": None if obs is None else obs.world_from_camera.matrix.tolist(),
        "world_model": _serialize_world_model(prior),
        "objects": [] if obs is None else [
            {
                "object_id": o.object_id,
                "frame": str(o.pose.frame),
                "xyz_m": [float(v) for v in o.pose.position],
                "yaw_rad": float(o.pose.yaw),
                "source": o.source,
                "confidence": float(o.confidence),
                "stack_level": int(o.stack_level),
            }
            for o in obs.objects
        ],
        "anchor_ids": [] if obs is None else list(obs.anchor_ids),
    }
    prefix.with_name(f"{prefix.name}_obs.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


class UsbObservationSource:
    """Live multi-object USB `ObservationSource` with drift watchdog and per-observe replay saving."""

    def __init__(
        self,
        setup_path: Path,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        *,
        object_specs: tuple[ObjectSpec, ...],
        multi_localizer: MultiObjectLocalizer | None = None,
        anchor_fit: str = "joint",
        require_destination: bool = False,
        converter: FrameConverter | None = None,
        artifacts_dir: Path | None = None,
        baseline_world_from_camera: Pose | None = None,
        max_pos_drift_m: float = _DEFAULT_MAX_POS_DRIFT_M,
        max_rot_drift_rad: float = _DEFAULT_MAX_ROT_DRIFT_RAD,
        overlay_state_fn: OverlayStateFn | None = None,
    ) -> None:
        self._setup = PhysicalSetup.load(setup_path, anchor_fit)
        self._env_cfg = env_cfg
        self._object_specs = object_specs
        self._multi_localizer = multi_localizer
        self._detector = TagDetector()
        resolved_converter = converter or FrameConverter.from_mount_position(env_cfg.robot_mount_pos_m)
        self._localizer = PlanarLocalizer(
            self._setup.localization,
            self._setup.plane,
            require_destination=require_destination,
            converter=resolved_converter,
        )
        self._session = _UsbCameraSession(env_cfg, self._setup)
        self._artifacts_dir = artifacts_dir
        self._overlay_state_fn = overlay_state_fn
        self._capture_idx = 0
        resolved_baseline = baseline_world_from_camera
        if resolved_baseline is None and self._setup.base_from_camera is not None:
            resolved_baseline = resolved_converter.to_world(
                FramePose(FrameId.ROBOT_MOUNT, self._setup.base_from_camera)
            ).pose
        self._baseline_cam = resolved_baseline
        self._max_pos_drift_m = float(max_pos_drift_m)
        self._max_rot_drift_rad = float(max_rot_drift_rad)

    def set_overlay_state_fn(self, fn: OverlayStateFn | None) -> None:
        """Attach or replace the live 3D overlay state provider used for debug snapshots."""
        self._overlay_state_fn = fn

    def open(self) -> None:
        """Open the shared USB camera session."""
        self._session.open()

    def flush(self) -> None:
        """Drain buffered frames before a fresh stationary burst."""
        self._session.flush()

    def read_camera_settings(self) -> dict[str, float | int | str]:
        """Read back actual V4L2 camera settings."""
        return self._session.read_camera_settings()

    def _check_camera_drift(self, world_from_camera: Pose) -> None:
        """Abort with `CALIBRATION_DRIFT` if solved camera pose shifted from baseline."""
        if self._baseline_cam is None:
            self._baseline_cam = world_from_camera
            return
        pos_err = float(np.linalg.norm(world_from_camera.position - self._baseline_cam.position))
        rot_err = rotation_error(world_from_camera, self._baseline_cam)
        if pos_err > self._max_pos_drift_m or rot_err > self._max_rot_drift_rad:
            raise CoreLocalizationError(
                f"Camera extrinsics drifted: pos={pos_err * 1000.0:.2f} mm, rot={math.degrees(rot_err):.2f} deg",
                category=FailureCategory.CALIBRATION_DRIFT,
            )

    def capture_observation(self, prior: WorldModel | None = None) -> SceneObservation:
        """Capture one frame, localize in `WORLD`, check drift, and save replay artifacts."""
        frame = self._session.capture()
        detections = self._detector.detect(frame, self._setup.sizes)
        obs: SceneObservation | None = None
        error_msg: str | None = None
        try:
            obs = self._localizer.observe_frame(
                frame,
                detections,
                object_specs=self._object_specs,
                multi_localizer=self._multi_localizer,
                prior=prior,
            )
            self._check_camera_drift(obs.world_from_camera.pose)
            return obs
        except (LocalizationError, CoreLocalizationError) as exc:
            error_msg = str(exc)
            raise
        finally:
            if self._artifacts_dir is not None:
                _save_observation_artifacts(
                    self._artifacts_dir,
                    self._capture_idx,
                    frame,
                    detections,
                    tuple(self._setup.sizes),
                    obs,
                    error_msg,
                    prior=prior,
                    overlay_state_fn=self._overlay_state_fn,
                )
            self._capture_idx += 1

    def close(self) -> None:
        """Release the shared USB camera session."""
        self._session.close()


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
        *,
        pan_base_xy: np.ndarray | None = None,
    ) -> None:
        self._setup = PhysicalSetup.load(setup_path, anchor_fit)
        self._env_cfg = env_cfg
        self._detector = TagDetector()
        self._cube_detector_mode = cube_detector_mode
        resolved_localizer = cube_localizer or build_cube_localizer(
            cube_detector_mode, self._setup.plane, cube_cv_cfg, env_cfg, pan_base_xy=pan_base_xy
        )
        self._localizer = PlanarLocalizer(
            self._setup.localization, self._setup.plane, cube_localizer=resolved_localizer
        )
        self._snapshot_path = snapshot_path
        self._session = _UsbCameraSession(env_cfg, self._setup)

    def open(self) -> None:
        """Open `/dev/video*` with locked focus/codec and discard warmup frames."""
        self._session.open()

    def flush(self) -> None:
        """Drain buffered V4L2 frames before a fresh stationary capture (e.g., Photo 2)."""
        self._session.flush()

    def read_camera_settings(self) -> dict[str, float | int | str]:
        """Read back actual V4L2 camera settings."""
        return self._session.read_camera_settings()

    def _detection_sizes(self) -> dict[int, float]:
        """Omit cube top Tag 1 from AprilTag detection when running in `cv_only` mode."""
        if self._cube_detector_mode is CubeDetectorMode.CV_ONLY:
            return {tid: sz for tid, sz in self._setup.sizes.items() if tid != _CUBE_TOP_TAG_ID}
        return self._setup.sizes

    def capture_estimate(self) -> SceneEstimate:
        """Capture one frame, localize, and always save an annotated snapshot via `try/finally`."""
        frame = self._session.capture()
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
        self._session.close()
