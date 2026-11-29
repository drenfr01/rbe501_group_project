"""Camera calibration from surveyed table tags; optional joint two-anchor image fit."""

import cv2
import numpy as np

from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection, square_corners
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationConfig, LocalizationError


def validate_measurements(detections: list[Detection], timestamp: float, cfg: LocalizationConfig) -> dict[int, Detection]:
    """Reject duplicate, stale, future and nonfinite measurements before composition."""
    result = {d.tag_id: d for d in detections}
    if len(result) != len(detections):
        raise LocalizationError("Duplicate tag IDs")
    for detection in detections:
        age = timestamp - detection.timestamp_s
        if not np.isfinite(age) or age < -1e-6 or age > cfg.max_age_s:
            raise LocalizationError("Stale or future detection")
        if detection.corners.shape != (4, 2) or not np.all(np.isfinite(detection.corners)):
            raise LocalizationError("Invalid image corners")
    return result


def anchor_camera(frame: CameraFrame, by_id: dict[int, Detection], cfg: LocalizationConfig,
                  mode: str = "primary") -> tuple[Pose, tuple[int, ...]]:
    """Check independent anchor poses before optionally fitting their corners jointly."""
    ids = tuple(i for i in cfg.base_from_anchor if i in by_id)
    if not ids:
        raise LocalizationError("Missing table anchor")
    cameras = [cfg.base_from_anchor[i] @ by_id[i].camera_from_tag.inverse() for i in ids]
    from rbe_501_so101.perception.geometry import rotation_error
    for other in cameras[1:]:
        if (np.linalg.norm(cameras[0].position - other.position) > cfg.consistency_m
                or rotation_error(cameras[0], other) > cfg.consistency_rad):
            raise LocalizationError("Inconsistent anchor poses")
    if mode == "primary" or len(ids) == 1:
        return cameras[0], ids
    if mode != "joint":
        raise ValueError("Anchor mode must be primary or joint")
    objects, pixels = [], []
    for tag_id in ids:
        mount = cfg.base_from_anchor[tag_id]
        objects.extend(square_corners(cfg.anchor_black_sizes_m[tag_id]) @ mount.matrix[:3, :3].T + mount.position)
        pixels.extend(by_id[tag_id].corners)
    camera_from_base = cameras[0].inverse()
    rvec = cv2.Rodrigues(camera_from_base.matrix[:3, :3])[0]
    ok, rotation, translation = cv2.solvePnP(np.array(objects), np.array(pixels), frame.intrinsic,
        frame.distortion, rvec, camera_from_base.position.copy(), True, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise LocalizationError("Invalid joint anchor fit")
    return Pose.of(cv2.Rodrigues(rotation)[0], translation.ravel()).inverse(), ids
