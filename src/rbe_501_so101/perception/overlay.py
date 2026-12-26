"""Display-only RGB overlay helpers for USB camera inspection and localization debugging."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from rbe_501_so101.core.arrays import freeze_array
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.types import CollisionScene, ObstacleBox
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection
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
_MAX_NORM_RADIUS = 10.0
_CLIP_EPS = 1e-12
_LABEL_FONT_SCALE = 0.45
_LABEL_OFFSET_PX = (4, -4)
_PINCH_LABEL_OFFSET_PX = (8, -6)
_MIN_LABEL_Y_PX = 12
_PINCH_MARKER_SIZE_PX = 14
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
    """Immutable camera calibration and cached world-to-camera projection parameters."""

    world_from_camera: Pose
    intrinsic: np.ndarray
    distortion: np.ndarray
    _rot: np.ndarray = field(init=False, repr=False)
    _trans: np.ndarray = field(init=False, repr=False)
    _rvec: np.ndarray = field(init=False, repr=False)
    _has_distortion: bool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Freeze intrinsic/distortion arrays and precompute camera inverse and Rodrigues vector."""
        object.__setattr__(self, "intrinsic", freeze_array(self.intrinsic, shape=(3, 3)))
        object.__setattr__(self, "distortion", freeze_array(self.distortion))
        cam_from_world = self.world_from_camera.inverse()
        rot = freeze_array(cam_from_world.matrix[:3, :3], shape=(3, 3))
        trans = freeze_array(cam_from_world.position, shape=(3,))
        rvec = freeze_array(cv2.Rodrigues(rot)[0])
        object.__setattr__(self, "_rot", rot)
        object.__setattr__(self, "_trans", trans)
        object.__setattr__(self, "_rvec", rvec)
        object.__setattr__(self, "_has_distortion", bool(np.any(self.distortion != 0.0)))

    @classmethod
    def from_frame(cls, frame: CameraFrame, world_from_camera: Pose) -> Self:
        """Construct a projection helper from a `CameraFrame` and camera world pose."""
        return cls(
            world_from_camera=world_from_camera,
            intrinsic=frame.intrinsic,
            distortion=frame.distortion,
        )

    def project_world(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project `(N, 3)` world points to `(pixels_xy, valid_in_front_mask)` safely."""
        pts = np.asarray(points_world, dtype=float).reshape(-1, 3)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=float), np.empty((0,), dtype=bool)
        pts_cam = pts @ self._rot.T + self._trans
        finite = np.all(np.isfinite(pts_cam), axis=1)
        z_ok = pts_cam[:, 2] > _MIN_CAMERA_DEPTH_M
        in_front = finite & z_ok
        if self._has_distortion:
            radial_sq = pts_cam[:, 0] ** 2 + pts_cam[:, 1] ** 2
            in_front = in_front & (radial_sq <= (_MAX_NORM_RADIUS * np.maximum(pts_cam[:, 2], 0.0)) ** 2)
        pixels = np.full((len(pts), 2), np.nan, dtype=float)
        if np.any(in_front):
            projected, _ = cv2.projectPoints(pts[in_front], self._rvec, self._trans, self.intrinsic, self.distortion)
            pixels[in_front] = projected.reshape(-1, 2)
        valid = in_front & np.all(np.isfinite(pixels), axis=1)
        return pixels, valid


def text_panel(
    image: np.ndarray,
    lines: list[str],
    origin: tuple[int, int],
    color: tuple[int, int, int] = TEXT_COLOR,
    scale: float = 0.60,
) -> None:
    """Draw readable outlined text on a dark panel, clamped within the RGB image."""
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


def _clip_axis_interval(t0: float, t1: float, p: float, q: float) -> tuple[float, float] | None:
    """Shrink parametric segment interval `[t0, t1]` against half-plane `p * t <= q`."""
    if abs(p) < _CLIP_EPS:
        return None if q < 0.0 else (t0, t1)
    ratio = q / p
    lo, hi = (max(t0, ratio), t1) if p < 0.0 else (t0, min(t1, ratio))
    return None if lo > hi else (lo, hi)


def _clip_segment_to_rect(
    p0: np.ndarray,
    p1: np.ndarray,
    width: int,
    height: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Clip float 2D segment `[p0, p1]` to `[0, width - 1] x [0, height - 1]` preserving exact slope."""
    x0, y0 = float(p0[0]), float(p0[1])
    dx, dy = float(p1[0]) - x0, float(p1[1]) - y0
    bounds: tuple[float, float] | None = (0.0, 1.0)
    for p, q in ((-dx, x0), (dx, width - 1.0 - x0), (-dy, y0), (dy, height - 1.0 - y0)):
        bounds = _clip_axis_interval(bounds[0], bounds[1], p, q)
        if bounds is None:
            return None
    t0, t1 = bounds
    return (
        (int(round(x0 + t0 * dx)), int(round(y0 + t0 * dy))),
        (int(round(x0 + t1 * dx)), int(round(y0 + t1 * dy))),
    )


def _draw_clipped_segment(
    image_rgb: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    color_rgb: tuple[int, int, int],
    thickness: int = 2,
) -> bool:
    """Clip a 2D segment to RGB image bounds and draw it, returning True if visible."""
    h, w = image_rgb.shape[:2]
    clipped = _clip_segment_to_rect(p0, p1, w, h)
    if clipped is None:
        return False
    cv2.line(image_rgb, clipped[0], clipped[1], color_rgb, thickness, cv2.LINE_AA)
    return True


def _pixel_in_bounds(image_rgb: np.ndarray, pixel_xy: np.ndarray) -> tuple[int, int] | None:
    """Round a projected pixel coordinate to `(x, y)` if inside `image_rgb`, else `None`."""
    h, w = image_rgb.shape[:2]
    x, y = int(round(float(pixel_xy[0]))), int(round(float(pixel_xy[1])))
    return (x, y) if (0 <= x < w and 0 <= y < h) else None


def _put_outlined_text(
    image_rgb: np.ndarray,
    pixel_xy: np.ndarray,
    label: str,
    color_rgb: tuple[int, int, int],
    offset_px: tuple[int, int] = _LABEL_OFFSET_PX,
) -> None:
    """Draw outlined RGB text at an already-projected pixel coordinate when inside image bounds."""
    pt = _pixel_in_bounds(image_rgb, pixel_xy)
    if pt is None:
        return
    pos = (pt[0] + offset_px[0], max(_MIN_LABEL_Y_PX, pt[1] + offset_px[1]))
    cv2.putText(image_rgb, label, pos, FONT, _LABEL_FONT_SCALE, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image_rgb, label, pos, FONT, _LABEL_FONT_SCALE, color_rgb, 1, cv2.LINE_AA)


def _draw_obb_wireframe(
    image_rgb: np.ndarray,
    proj: CameraProjection,
    center_world: np.ndarray,
    rot_world: np.ndarray,
    half_extents: np.ndarray,
    color_rgb: tuple[int, int, int],
    label: str = "",
) -> None:
    """Project and draw an oriented 3D bounding box wireframe on an `(H, W, 3)` RGB image."""
    center = np.asarray(center_world, dtype=float)
    local_corners = _BOX_CORNER_SIGNS * np.asarray(half_extents, dtype=float)
    world_corners = center + local_corners @ np.asarray(rot_world, dtype=float).T
    pts = np.vstack([world_corners, center.reshape(1, 3)])
    pixels, valid = proj.project_world(pts)
    for i, j in _BOX_EDGES:
        if valid[i] and valid[j]:
            _draw_clipped_segment(image_rgb, pixels[i], pixels[j], color_rgb, thickness=2)
    if label and valid[8]:
        _put_outlined_text(image_rgb, pixels[8], label, color_rgb)


def _draw_pinch_marker(
    image_rgb: np.ndarray,
    proj: CameraProjection,
    point_world: np.ndarray,
    label: str,
    color_rgb: tuple[int, int, int],
) -> None:
    """Draw a tilted-crosshair marker and label for a 3D pinch point on an RGB image."""
    pixels, valid = proj.project_world(np.asarray(point_world, dtype=float).reshape(1, 3))
    if not valid[0]:
        return
    pt = _pixel_in_bounds(image_rgb, pixels[0])
    if pt is None:
        return
    cv2.drawMarker(image_rgb, pt, (0, 0, 0), cv2.MARKER_TILTED_CROSS, _PINCH_MARKER_SIZE_PX, 4)
    cv2.drawMarker(image_rgb, pt, color_rgb, cv2.MARKER_TILTED_CROSS, _PINCH_MARKER_SIZE_PX, 2)
    _put_outlined_text(image_rgb, pixels[0], label, color_rgb, offset_px=_PINCH_LABEL_OFFSET_PX)


def draw_frame_axes(
    image_rgb: np.ndarray,
    proj: CameraProjection,
    origin_world: np.ndarray,
    rot_world: np.ndarray,
    length_m: float = 0.03,
) -> None:
    """Draw RGB coordinate-frame triad (`+X` red, `+Y` green, `+Z` blue) onto an `(H, W, 3)` RGB image."""
    origin = np.asarray(origin_world, dtype=float)
    rot = np.asarray(rot_world, dtype=float)
    tips = np.vstack([origin, origin + rot[:, 0] * length_m, origin + rot[:, 1] * length_m, origin + rot[:, 2] * length_m])
    pixels, valid = proj.project_world(tips)
    if not valid[0]:
        return
    for axis_idx, (label, color_rgb) in enumerate(AXIS_COLORS_RGB):
        tip_idx = axis_idx + 1
        if valid[tip_idx] and _draw_clipped_segment(image_rgb, pixels[0], pixels[tip_idx], color_rgb, thickness=2):
            _put_outlined_text(image_rgb, pixels[tip_idx], label, color_rgb)


def _draw_obstacle_box(image_rgb: np.ndarray, proj: CameraProjection, box: ObstacleBox) -> None:
    """Render one active `ObstacleBox` as an orange 3D wireframe on an RGB image."""
    rot_z = Pose.euler_z(box.yaw_rad, np.zeros(3, dtype=float)).matrix[:3, :3]
    _draw_obb_wireframe(
        image_rgb,
        proj,
        box.center_world_m,
        rot_z,
        box.half_extents_m,
        OBSTACLE_COLOR_RGB,
        label=box.object_id,
    )


def draw_collision_scene(
    image_rgb: np.ndarray,
    proj: CameraProjection,
    scene: CollisionScene,
    *,
    held_pose_world: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """Project and draw active `ObstacleBox`es (orange) and optional `HeldObjectSpec` (magenta) on RGB."""
    for box in scene.active_obstacles():
        _draw_obstacle_box(image_rgb, proj, box)
    if scene.held_object is not None and held_pose_world is not None:
        held_center, held_rot = held_pose_world
        _draw_obb_wireframe(
            image_rgb,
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
    """Render a non-mutating 3D sanity overlay on an `(H, W, 3)` RGB image.

    When `scene` includes a `held_object` and `held_pinch_world` is given, the held box OBB is
    drawn centered at `held_pinch_world` with orientation `tcp_rot_world` (matching `SafetyMonitor`).
    """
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
