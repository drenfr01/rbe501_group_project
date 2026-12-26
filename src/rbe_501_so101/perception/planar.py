"""Stationary upright-cube localization from image rays and configured planes only."""

from dataclasses import dataclass

import cv2
import numpy as np

from rbe_501_so101.config import SIM_TABLE_Z_BASE_M
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose
from rbe_501_so101.core.types import ObjectSpec, SceneImage, SceneObservation, WorldModel
from rbe_501_so101.perception.anchors import anchor_camera, validate_measurements
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.cube_localizer import (
    AprilTagCubeLocalizer,
    CubeLocalizationContext,
    CubeLocalizer,
)
from rbe_501_so101.perception.detection import Detection, square_corners
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationConfig, LocalizationError, SceneEstimate
from rbe_501_so101.perception.object_localizer import (
    AprilTagMultiObjectLocalizer,
    MultiObjectLocalizationContext,
    MultiObjectLocalizer,
)


@dataclass(frozen=True)
class PlaneConfig:
    """Surveyed geometry in the level robot-base frame; not inferred from simulator state."""

    table_z_base_m: float = SIM_TABLE_Z_BASE_M
    tag_black_m: float = .020
    maximum_shape_residual_m: float = .0015
    maximum_size_fraction_error: float = .15
    anchor_mode: str = "primary"
    destination_black_m: float = .050


def intersect_plane(origin: np.ndarray, rays: np.ndarray, height: float) -> np.ndarray:
    """Intersect forward rays with a horizontal plane; parallel/behind rays are invalid."""
    rays = np.asarray(rays, dtype=float)
    if not np.all(np.isfinite(rays)) or np.any(np.abs(rays[:, 2]) < 1e-8):
        raise LocalizationError("Invalid parallel ray-plane intersection")
    distance = (height - origin[2]) / rays[:, 2]
    if not np.all(np.isfinite(distance)) or np.any(distance <= 0):
        raise LocalizationError("Plane intersection behind camera")
    return origin + distance[:, None] * rays


def plane_tag(frame: CameraFrame, detection: Detection, camera: Pose, height: float,
              size: float, cfg: PlaneConfig) -> Pose:
    """Fit in-plane rotation to undistorted corner-ray intersections, without small-tag PnP."""
    normalized = cv2.undistortPoints(detection.corners.reshape(-1, 1, 2), frame.intrinsic,
                                    frame.distortion).reshape(4, 2)
    rays = np.column_stack([normalized, np.ones(4)]) @ camera.matrix[:3, :3].T
    points = intersect_plane(camera.position, rays, height)
    local = square_corners(size)[:, :2]
    centered = points[:, :2] - points[:, :2].mean(axis=0)
    u, _, vt = np.linalg.svd(local.T @ centered)
    rotation = vt.T @ np.diag([1., np.linalg.det(vt.T @ u.T)]) @ u.T
    residual = np.linalg.norm(centered - local @ rotation.T, axis=1).max()
    edges = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    if residual > cfg.maximum_shape_residual_m or np.max(abs(edges / size - 1)) > cfg.maximum_size_fraction_error:
        raise LocalizationError("Inconsistent planar tag geometry")
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return Pose.euler_z(yaw, points.mean(axis=0))


class PlanarLocalizer:
    """Only for initial/final stationary upright scenes, never for lifted/tilted tracking."""

    def __init__(
        self,
        cfg: LocalizationConfig,
        plane: PlaneConfig = PlaneConfig(),
        cube_localizer: CubeLocalizer | None = None,
        *,
        require_destination: bool = True,
        converter: FrameConverter | None = None,
    ) -> None:
        """Store physical survey values and pluggable cube localizer independently of a simulator."""
        self.cfg, self.plane = cfg, plane
        self._cube_localizer: CubeLocalizer = cube_localizer or AprilTagCubeLocalizer(self.plane)
        self._require_destination = bool(require_destination)
        self._converter = converter

    def observe_frame(
        self,
        frame: CameraFrame,
        detections: list[Detection],
        *,
        object_specs: tuple[ObjectSpec, ...],
        multi_localizer: MultiObjectLocalizer | None = None,
        prior: WorldModel | None = None,
        stationary_on_table: bool = True,
    ) -> SceneObservation:
        """Register camera via desk anchors, convert once to `WORLD`, and localize objects/zones."""
        if not stationary_on_table:
            raise LocalizationError("Planar mode requires stationary objects resting on level support planes")
        if self._converter is None:
            raise ValueError("PlanarLocalizer.observe_frame requires an explicit FrameConverter")
        measured = validate_measurements(detections, frame.timestamp_s, self.cfg)
        mount_from_camera, anchors = anchor_camera(frame, measured, self.cfg, self.plane.anchor_mode)
        world_from_camera = self._converter.to_world(FramePose(FrameId.ROBOT_MOUNT, mount_from_camera)).pose
        table_z_world_m = float(
            self._converter.to_world(
                FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.0, [0.0, 0.0, self.plane.table_z_base_m]))
            ).position[2]
        )
        zones: dict[str, FramePose] = {}
        if self.cfg.destination_id in measured:
            marker = plane_tag(
                frame,
                measured[self.cfg.destination_id],
                world_from_camera,
                table_z_world_m,
                self.plane.destination_black_m,
                self.plane,
            )
            target = marker @ Pose.euler_z(0.0, self.cfg.destination_offset_m)
            zones["destination"] = FramePose(FrameId.WORLD, target)
        elif self._require_destination:
            raise LocalizationError("Missing destination tag")
        localizer = multi_localizer or MultiObjectLocalizer((AprilTagMultiObjectLocalizer(self.plane),))
        ctx = MultiObjectLocalizationContext(
            frame=frame,
            world_from_camera=world_from_camera,
            detections=measured,
            table_z_world_m=table_z_world_m,
            object_specs=object_specs,
            prior=prior,
        )
        objects = localizer.localize(ctx)
        if not objects:
            raise LocalizationError("No workspace objects localized")
        scene_img = SceneImage(
            rgb=frame.image,
            intrinsic=frame.intrinsic,
            distortion=frame.distortion,
            timestamp_s=frame.timestamp_s,
        )
        return SceneObservation(
            objects=objects,
            zones=zones,
            base_from_camera=FramePose(FrameId.WORLD, world_from_camera),
            anchor_ids=anchors,
            timestamp_s=frame.timestamp_s,
            image=scene_img,
        )

    def estimate_frame(self, frame: CameraFrame, detections: list[Detection], *,
                       stationary_on_table: bool = True) -> SceneEstimate:
        """Register camera via desk anchors, localize destination tag, and delegate cube pose."""
        if not stationary_on_table:
            raise LocalizationError("Planar mode requires a stationary cube resting flat on the table")
        measured = validate_measurements(detections, frame.timestamp_s, self.cfg)
        camera, anchors = anchor_camera(frame, measured, self.cfg, self.plane.anchor_mode)
        if self.cfg.destination_id not in measured:
            raise LocalizationError("Missing destination tag")
        ctx = CubeLocalizationContext(
            frame=frame,
            base_from_camera=camera,
            detections=measured,
            table_z_base_m=self.plane.table_z_base_m,
            cube_side_m=self.cfg.cube_side_m,
        )
        cube_est = self._cube_localizer.localize(ctx)
        if cube_est is None:
            raise LocalizationError("Missing cube pose (all cube localizers failed)")
        marker = plane_tag(frame, measured[self.cfg.destination_id], camera, self.plane.table_z_base_m,
                           self.plane.destination_black_m, self.plane)
        target = marker @ Pose.euler_z(0, self.cfg.destination_offset_m)
        return SceneEstimate(
            base_from_cube=cube_est.base_from_cube,
            base_from_destination=target,
            base_from_camera=camera,
            cube_tag_ids=cube_est.tag_ids,
            anchor_ids=anchors,
            timestamp_s=frame.timestamp_s,
            cube_source=cube_est.source,
            cube_confidence=cube_est.confidence,
            cube_yaw_mod90=cube_est.yaw_mod90,
        )
