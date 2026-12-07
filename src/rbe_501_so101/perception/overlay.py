"""Display-only RGB overlay helpers for USB camera inspection and localization debugging."""

from __future__ import annotations

import cv2
import numpy as np

from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import SceneEstimate

TAG_COLOR = (0, 255, 0)
CUBE_CENTER_COLOR = (255, 235, 0)
TEXT_COLOR = (245, 245, 245)
PANEL_COLOR = (15, 20, 25)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text_panel(
    image: np.ndarray,
    lines: list[str],
    origin: tuple[int, int],
    color: tuple[int, int, int] = TEXT_COLOR,
    scale: float = 0.60,
) -> None:
    """Draw readable outlined text on a dark panel, clamped within the image."""
    widths = [cv2.getTextSize(line, FONT, scale, 1)[0][0] for line in lines]
    scale *= min(1.0, (image.shape[1] - 20) / max(1, max(widths)))
    sizes = [cv2.getTextSize(line, FONT, scale, 1)[0] for line in lines]
    line_height = max(s[1] for s in sizes) + 12
    width, height = max(s[0] for s in sizes) + 16, len(lines) * line_height + 8
    x = max(0, min(origin[0], image.shape[1] - width))
    y = max(0, min(origin[1], image.shape[0] - height))
    cv2.rectangle(image, (x, y), (x + width, y + height), PANEL_COLOR, -1)
    for index, line in enumerate(lines):
        point = (x + 8, y + (index + 1) * line_height - 4)
        cv2.putText(image, line, point, FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, point, FONT, scale, color, 1, cv2.LINE_AA)


def project(points: np.ndarray, camera_from_frame: Pose, frame: CameraFrame) -> np.ndarray:
    """Project 3D points into pixel coordinates using the supplied frame calibration."""
    rvec = cv2.Rodrigues(camera_from_frame.matrix[:3, :3])[0]
    projected, _ = cv2.projectPoints(
        np.asarray(points, dtype=float),
        rvec,
        camera_from_frame.position,
        frame.intrinsic,
        frame.distortion,
    )
    return projected.reshape(-1, 2)


def draw_tag(image: np.ndarray, frame: CameraFrame, detection: Detection, size_m: float) -> None:
    """Draw detected AprilTag boundaries, pose axes, and reprojection metrics."""
    points = detection.corners.astype(np.int32)
    cv2.polylines(image, [points], True, TAG_COLOR, 2)
    pose = detection.camera_from_tag
    cv2.drawFrameAxes(
        image,
        frame.intrinsic,
        frame.distortion,
        cv2.Rodrigues(pose.matrix[:3, :3])[0],
        pose.position,
        size_m / 2,
    )
    edge = np.linalg.norm(np.roll(detection.corners, -1, axis=0) - detection.corners, axis=1).mean()
    x, y = points.min(axis=0)
    text_panel(
        image,
        [f"Tag {detection.tag_id}", f"Reproj: {detection.reprojection_px:.2f} px | edge: {edge:.1f} px"],
        (int(x), int(y) - 58),
        TAG_COLOR,
        0.52,
    )


def draw_cube_center(image: np.ndarray, frame: CameraFrame, estimate: SceneEstimate) -> None:
    """Mark the estimated physical cube center on the RGB image."""
    camera_from_base = estimate.base_from_camera.inverse()
    center = estimate.base_from_cube.position
    camera_point = camera_from_base.matrix[:3, :3] @ center + camera_from_base.position
    if camera_point[2] <= 0:
        return
    point = project(center.reshape(1, 3), camera_from_base, frame)[0]
    if not np.all(np.isfinite(point)):
        return
    x, y = np.rint(point).astype(int)
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return
    cv2.drawMarker(image, (x, y), (0, 0, 0), cv2.MARKER_CROSS, 22, 5)
    cv2.drawMarker(image, (x, y), CUBE_CENTER_COLOR, cv2.MARKER_CROSS, 22, 2)
    text_panel(image, ["Cube center (estimated)"], (x + 42, y - 24), CUBE_CENTER_COLOR, 0.52)
