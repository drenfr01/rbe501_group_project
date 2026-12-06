"""Anchor-referenced localization with no MuJoCo imports or ground-truth fallback."""

from dataclasses import dataclass, field

import numpy as np

from rbe_501_so101.perception.detection import Detection
from rbe_501_so101.perception.geometry import Pose, cube_tags, rotation_error


class LocalizationError(ValueError):
    """An essential measurement is missing, stale, ambiguous or inconsistent."""


@dataclass(frozen=True)
class LocalizationConfig:
    """Measured anchor mounts in robot base coordinates; defaults are placeholders."""

    base_from_anchor: dict[int, Pose] = field(default_factory=lambda: {0: Pose.euler_z(0., [.14, -.13, .75])})
    cube_side_m: float = .025
    consistency_m: float = .008
    consistency_rad: float = np.deg2rad(12.)
    max_age_s: float = .15
    destination_id: int = 7
    destination_offset_m: tuple[float, float, float] = (0., .100, .0125)
    minimum_pose_gap_px: float = .05
    maximum_cube_tilt_rad: float = np.deg2rad(20.)
    anchor_black_sizes_m: dict[int, float] = field(default_factory=lambda: {0: .050, 6: .050})


@dataclass(frozen=True)
class SceneEstimate:
    """Accepted initial poses and provenance; no simulator handles enter this value."""

    base_from_cube: Pose
    base_from_destination: Pose
    base_from_camera: Pose
    cube_tag_ids: tuple[int, ...]
    anchor_ids: tuple[int, ...]
    timestamp_s: float
    cube_source: str = "apriltag_planar"
    cube_confidence: float = 1.0
    cube_yaw_mod90: bool = False


class Localizer:
    """Use anchor A, or explicitly configured B when A is absent; check all visible mounts."""

    def __init__(self, cfg: LocalizationConfig = LocalizationConfig()) -> None:
        """Keep calibration separate from every image measurement."""
        self.cfg = cfg
        self.mounts = {tag.tag_id: tag.parent_from_tag for tag in cube_tags(cfg.cube_side_m)}

    def estimate_frame(self, frame, detections: list[Detection], anchor_mode: str = "primary") -> SceneEstimate:
        """Optional joint anchor correction; preserve the original 3D estimator by default."""
        initial = self.estimate(detections, frame.timestamp_s)
        if anchor_mode == "primary":
            return initial
        from rbe_501_so101.perception.anchors import anchor_camera
        camera, ids = anchor_camera(frame, {d.tag_id: d for d in detections}, self.cfg, anchor_mode)
        correction = camera @ initial.base_from_camera.inverse()
        return SceneEstimate(correction @ initial.base_from_cube, correction @ initial.base_from_destination,
                             camera, initial.cube_tag_ids, ids, initial.timestamp_s)

    def consistent(self, poses: list[Pose], label: str) -> None:
        """Refuse conflicting measurements instead of averaging away a frame error."""
        for other in poses[1:]:
            if (np.linalg.norm(poses[0].position - other.position) > self.cfg.consistency_m
                    or rotation_error(poses[0], other) > self.cfg.consistency_rad):
                raise LocalizationError(f"Inconsistent {label} poses")

    def estimate(self, detections: list[Detection], timestamp_s: float) -> SceneEstimate:
        """Compose B_T_A inverse(C_T_A) C_T_tag inverse(cube_T_tag)."""
        by_id = {d.tag_id: d for d in detections}
        if len(by_id) != len(detections):
            raise LocalizationError("Duplicate tag IDs")
        anchors = [i for i in self.cfg.base_from_anchor if i in by_id]
        if not anchors:
            raise LocalizationError("Missing table anchor")
        for measurement in detections:
            age = timestamp_s - measurement.timestamp_s
            if age < -1e-6 or age > self.cfg.max_age_s:
                raise LocalizationError("Stale or future detection")
        cameras = [self.cfg.base_from_anchor[i] @ by_id[i].camera_from_tag.inverse() for i in anchors]
        self.consistent(cameras, "anchor")
        visible = [i for i in self.mounts if i in by_id]
        if not visible:
            raise LocalizationError("Missing cube tag")
        if any(by_id[i].ambiguity_gap_px < self.cfg.minimum_pose_gap_px for i in visible):
            raise LocalizationError("Ambiguous cube pose")
        cubes = [cameras[0] @ by_id[i].camera_from_tag @ self.mounts[i].inverse() for i in visible]
        if any(np.arccos(np.clip(p.matrix[2, 2], -1, 1)) > self.cfg.maximum_cube_tilt_rad for p in cubes):
            raise LocalizationError("Cube tilt outside upright-task assumption")
        self.consistent(cubes, "cube")
        if self.cfg.destination_id not in by_id:
            raise LocalizationError("Missing destination tag")
        offset = Pose.of(np.eye(3), self.cfg.destination_offset_m)
        target = cameras[0] @ by_id[self.cfg.destination_id].camera_from_tag @ offset
        return SceneEstimate(cubes[0], target, cameras[0], tuple(visible), tuple(anchors), timestamp_s)
