"""Display-only RGB overlay helpers for USB camera inspection and localization debugging."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from rbe_501_so101.core.arrays import freeze_array
from rbe_501_so101.core.types import CollisionScene, ObstacleBox
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import SceneEstimate

TAG_COLOR = (0, 255, 0)
CUBE_CENTER_COLOR = (255, 235, 0)
TEXT_COLOR = (245, 245, 245)
PANEL_COLOR = (15, 20, 25)
AXIS_COLORS_RGB: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("+X", (255, 40, 40)),
    ("+Y", (40, 235, 40)),
    ("+Z", (40, 110, 255)),
)
OBSTACLE_COLOR_RGB = (255, 165, 0)
HELD_BOX_COLOR_RGB = (255, 0, 255)
PICK_PINCH_COLOR_RGB = (0, 235, 255)
HELD_PINCH_COLOR_RGB = (255, 0, 200)
FONT = cv2.FONT_HERSHEY_SIMPLEX
_MIN_CAMERA_DEPTH_M = 1e-4
_PIXEL_CLAMP = 100_000
_BOX_CORNER_SIGNS: np.ndarray = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=float,
)
_BOX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


@dataclass(frozen=True, slots=True)
class CameraProjection:
    """Immutable camera calibration and extrinsics for world-to-pixel projection."""

    world_from_camera: Pose
    intrinsic: np.ndarray
    distortion: np.ndarray

    def __post_init__(self) -> None:
        """Freeze intrinsic and distortion arrays."""
        object.__setattr__(self, "intrinsic", freeze_array(self.intrinsic, shape=(3, 3)))
        object.__setattr__(self, "distortion", freeze_array(self.distortion))

    @classmethod
    def from_frame(cls, frame: CameraFrame, world_from_camera: Pose) -> Self:
        """Construct a projection helper from a `CameraFrame` and camera world pose."""
        return cls(
            world_from_camera=world_from_camera,
            intrinsic=frame.intrinsic,
            distortion=frame.distortion,
        )

    def project_world(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project `(N, 3)` world points to `(pixels_xy, valid_in_front_mask)`."""
        pts = np.asarray(points_world, dtype=float).reshape(-1, 3)
        cam_from_world = self.world_from_camera.inverse()
        rot = cam_from_world.matrix[:3, :3]
        trans = cam_from_world.position
        pts_cam = pts @ rot.T + trans
        in_front = np.all(np.isfinite(pts_cam), axis=1) & (pts_cam[:, 2] > _MIN_CAMERA_DEPTH_M)
        rvec = cv2.Rodrigues(rot)[0]
        projected, _ = cv2.projectPoints(pts, rvec, trans, self.intrinsic, self.distortion)
        pixels = projected.reshape(-1, 2)
        valid = in_front & np.all(np.isfinite(pixels), axis=1)
        return pixels, valid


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


def _to_int_pixel(px: np.ndarray) -> tuple[int, int]:
    """Clamp and round a 2D pixel vector to safe int32 drawing coordinates."""
    x = int(np.clip(round(float(px[0])), -_PIXEL_CLAMP, _PIXEL_CLAMP))
    y = int(np.clip(round(float(px[1])), -_PIXEL_CLAMP, _PIXEL_CLAMP))
    return (x, y)


def _draw_clipped_segment(
    image: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> bool:
    """Clip a 2D segment to image bounds and draw it, returning True if visible."""
    h, w = image.shape[:2]
    inside, c0, c1 = cv2.clipLine((0, 0, w, h), _to_int_pixel(p0), _to_int_pixel(p1))
    if not inside:
        return False
    cv2.line(image, c0, c1, color, thickness, cv2.LINE_AA)
    return True


def _rot_z(yaw_rad: float) -> np.ndarray:
    """3x3 rotation matrix around world +Z by `yaw_rad`."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _draw_obb_wireframe(
    image: np.ndarray,
    proj: CameraProjection,
    center_world: np.ndarray,
    rot_world: np.ndarray,
    half_extents: np.ndarray,
    color: tuple[int, int, int],
    label: str = "",
) -> None:
    """Project and draw an oriented 3D bounding box wireframe safely clipped to `image`."""
    local_corners = _BOX_CORNER_SIGNS * np.asarray(half_extents, dtype=float)
    world_corners = np.asarray(center_world, dtype=float) + local_corners @ np.asarray(rot_world, dtype=float).T
    pixels, valid = proj.project_world(world_corners)
    for i, j in _BOX_EDGES:
        if valid[i] and valid[j]:
            _draw_clipped_segment(image, pixels[i], pixels[j], color, thickness=2)
    if label:
        _draw_world_label(image, proj, np.asarray(center_world, dtype=float), label, color)


def _draw_world_label(
    image: np.ndarray,
    proj: CameraProjection,
    point_world: np.ndarray,
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a compact text label near `point_world` when it projects inside `image`."""
    pixels, valid = proj.project_world(point_world.reshape(1, 3))
    if not valid[0]:
        return
    h, w = image.shape[:2]
    x, y = _to_int_pixel(pixels[0])
    if not (0 <= x < w and 0 <= y < h):
        return
    cv2.putText(image, label, (x + 4, max(12, y - 4)), FONT, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, (x + 4, max(12, y - 4)), FONT, 0.45, color, 1, cv2.LINE_AA)


def _draw_pinch_marker(
    image: np.ndarray,
    proj: CameraProjection,
    point_world: np.ndarray,
    label: str,
    color: tuple[int, int, int],
) -> None:
    """Draw a crosshair marker and label for a projected 3D pinch point."""
    pixels, valid = proj.project_world(np.asarray(point_world, dtype=float).reshape(1, 3))
    if not valid[0]:
        return
    h, w = image.shape[:2]
    x, y = _to_int_pixel(pixels[0])
    if not (0 <= x < w and 0 <= y < h):
        return
    cv2.drawMarker(image, (x, y), (0, 0, 0), cv2.MARKER_TILTED_CROSS, 14, 4)
    cv2.drawMarker(image, (x, y), color, cv2.MARKER_TILTED_CROSS, 14, 2)
    cv2.putText(image, label, (x + 8, max(12, y - 6)), FONT, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, (x + 8, max(12, y - 6)), FONT, 0.45, color, 1, cv2.LINE_AA)


def draw_frame_axes(
    image: np.ndarray,
    proj: CameraProjection,
    origin_world: np.ndarray,
    rot_world: np.ndarray,
    length_m: float = 0.03,
) -> None:
    """Draw RGB coordinate-frame triad (`+X` red, `+Y` green, `+Z` blue) with labels."""
    origin = np.asarray(origin_world, dtype=float)
    rot = np.asarray(rot_world, dtype=float)
    tips = np.vstack([origin, origin + rot[:, 0] * length_m, origin + rot[:, 1] * length_m, origin + rot[:, 2] * length_m])
    pixels, valid = proj.project_world(tips)
    if not valid[0]:
        return
    for axis_idx, (label, color) in enumerate(AXIS_COLORS_RGB):
        tip_idx = axis_idx + 1
        if valid[tip_idx] and _draw_clipped_segment(image, pixels[0], pixels[tip_idx], color, thickness=2):
            _draw_world_label(image, proj, tips[tip_idx], label, color)


def _draw_obstacle_box(image: np.ndarray, proj: CameraProjection, box: ObstacleBox) -> None:
    """Render one active `ObstacleBox` as an orange 3D wireframe."""
    _draw_obb_wireframe(
        image,
        proj,
        box.center_world_m,
        _rot_z(box.yaw_rad),
        box.half_extents_m,
        OBSTACLE_COLOR_RGB,
        label=box.object_id,
    )


def draw_collision_scene(
    image: np.ndarray,
    proj: CameraProjection,
    scene: CollisionScene,
    *,
    held_pose_world: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Project and draw active `ObstacleBox`es (orange) and optional `HeldObjectSpec` (magenta)."""
    for box in scene.active_obstacles():
        _draw_obstacle_box(image, proj, box)
    if scene.held_object is not None and held_pose_world is not None:
        held_center, held_rot = held_pose_world
        _draw_obb_wireframe(
            image,
            proj,
            held_center,
            held_rot,
            scene.held_object.half_extents_m,
            HELD_BOX_COLOR_RGB,
            label=f"held:{scene.held_object.object_id}",
        )


def _save_rgb_png(image_rgb: np.ndarray, out_path: Path) -> None:
    """Write an RGB uint8 overlay image as a lossless PNG file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"Failed to encode sanity overlay PNG for {out_path}")
    out_path.write_bytes(encoded.tobytes())


def render_geometry_sanity_overlay(
    image_rgb: np.ndarray,
    proj: CameraProjection,
    tcp_origin_world: np.ndarray,
    tcp_rot_world: np.ndarray,
    *,
    pick_pinch_world: np.ndarray | None = None,
    held_pinch_world: np.ndarray | None = None,
    scene: CollisionScene | None = None,
    axis_length_m: float = 0.03,
    out_path: Path | None = None,
) -> np.ndarray:
    """Render a non-mutating 3D sanity overlay (TCP triad, pinch points, and collision boxes)."""
    canvas = np.asarray(image_rgb, dtype=np.uint8).copy()
    if scene is not None:
        held_pose = None if held_pinch_world is None else (np.asarray(held_pinch_world, dtype=float), tcp_rot_world)
        draw_collision_scene(canvas, proj, scene, held_pose_world=held_pose)
    draw_frame_axes(canvas, proj, tcp_origin_world, tcp_rot_world, length_m=axis_length_m)
    if pick_pinch_world is not None:
        _draw_pinch_marker(canvas, proj, pick_pinch_world, "pick", PICK_PINCH_COLOR_RGB)
    if held_pinch_world is not None:
        _draw_pinch_marker(canvas, proj, held_pinch_world, "held", HELD_PINCH_COLOR_RGB)
    if out_path is not None:
        _save_rgb_png(canvas, out_path)
    return canvas
