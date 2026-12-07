"""Display-only RGB overlays; no pixels or estimates are returned to perception/control."""

import cv2
import numpy as np

from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import SceneEstimate
from rbe_501_so101.legacy.perception.workspace import WorkspaceConfig

TAG_COLOR = (0, 255, 0)
WORKSPACE_COLOR = (0, 210, 255)
CUBE_CENTER_COLOR = (255, 235, 0)
TEXT_COLOR = (245, 245, 245)
PANEL_COLOR = (15, 20, 25)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text_panel(image: np.ndarray, lines: list[str], origin: tuple[int, int],
               color: tuple[int, int, int] = TEXT_COLOR, scale: float = .60) -> None:
    """Draw readable outlined text on a dark panel, clamped within the image."""
    widths = [cv2.getTextSize(line, FONT, scale, 1)[0][0] for line in lines]
    scale *= min(1., (image.shape[1] - 20) / max(1, max(widths)))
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
    """Project points using the supplied measured pose and actual frame calibration."""
    return cv2.projectPoints(np.asarray(points, dtype=float),
        cv2.Rodrigues(camera_from_frame.matrix[:3, :3])[0], camera_from_frame.position,
        frame.intrinsic, frame.distortion)[0].reshape(-1, 2)


def draw_tag(image: np.ndarray, frame: CameraFrame, detection: Detection, size_m: float) -> None:
    """Retain detected green boundaries; separate ID and residual into a readable label."""
    points = detection.corners.astype(np.int32)
    cv2.polylines(image, [points], True, TAG_COLOR, 2)
    pose = detection.camera_from_tag
    cv2.drawFrameAxes(image, frame.intrinsic, frame.distortion,
                      cv2.Rodrigues(pose.matrix[:3, :3])[0], pose.position, size_m / 2)
    edge = np.linalg.norm(np.roll(detection.corners, -1, axis=0) - detection.corners, axis=1).mean()
    x, y = points.min(axis=0)
    text_panel(image, [f"Tag {detection.tag_id}", f"Reproj: {detection.reprojection_px:.2f} px | edge: {edge:.1f} px"],
               (int(x), int(y) - 58), TAG_COLOR, .52)


def draw_cube_center(image: np.ndarray, frame: CameraFrame, estimate: SceneEstimate) -> None:
    """Mark the estimated physical cube center, not the top-tag center or true position."""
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
    text_panel(image, ["Cube center (estimated)"], (x + 42, y - 24), CUBE_CENTER_COLOR, .52)


def estimate_text(estimate: SceneEstimate, world_from_base: Pose, truth: Pose | None) -> list[str]:
    """Format coordinate units and validation errors consistently in a dedicated HUD."""
    cube = world_from_base @ estimate.base_from_cube
    target = world_from_base @ estimate.base_from_destination
    lines = [f"Cube WORLD (m): X={cube.position[0]:+.4f}  Y={cube.position[1]:+.4f}  Z={cube.position[2]:+.4f}",
             f"Cube yaw: {np.rad2deg(cube.yaw):+.2f} deg | Yellow cross: estimated cube center",
             f"Destination WORLD (m): X={target.position[0]:+.4f}  Y={target.position[1]:+.4f}  Z={target.position[2]:+.4f}"]
    if truth is not None:
        error = 1000 * (cube.position - truth.position)
        lines.append(f"VALIDATION ONLY: XY={np.linalg.norm(error[:2]):.2f} mm  Z={error[2]:+.2f} mm  XYZ={np.linalg.norm(error):.2f} mm")
    return lines


def annotate(frame: CameraFrame, detections: list[Detection], estimate: SceneEstimate | None,
             sizes: dict[int, float], world_from_base: Pose, elapsed_s: float,
             truth: Pose | None = None, failure: str = "", show_workspace: bool = False,
             table_z_m: float | None = None, workspace: WorkspaceConfig | None = None) -> np.ndarray:
    """Return display pixels only; the workspace overlay is independent of sampling mode."""
    image = frame.image.copy()
    if estimate is not None and show_workspace:
        if table_z_m is None:
            raise ValueError("Workspace overlay requires configured table_z_m")
        draw_workspace(image, frame, estimate, world_from_base, table_z_m=table_z_m, workspace=workspace)
    for detection in detections:
        draw_tag(image, frame, detection, sizes[detection.tag_id])
    lines = [f"Tags: {len(detections)} | Processing: {elapsed_s * 1000:.1f} ms ({1 / max(elapsed_s, 1e-9):.1f} Hz) | Green: detected tags"]
    if estimate is not None:
        draw_cube_center(image, frame, estimate)
        lines += estimate_text(estimate, world_from_base, truth)
    if failure:
        lines.append("LOCALIZATION FAILED: " + failure)
    text_panel(image, lines, (12, 12))
    return image


def draw_workspace(image: np.ndarray, frame: CameraFrame, estimate: SceneEstimate, world_from_base: Pose,
                   *, table_z_m: float, workspace: WorkspaceConfig | None = None) -> None:
    """Draw the configured XY region on the configured table plane, regardless of cube height."""
    cfg = workspace or WorkspaceConfig()
    angles = np.linspace(*cfg.bearing_deg, 32)
    points = [cfg.point(cfg.radius_m[0], angle) for angle in angles]
    points += [cfg.point(cfg.radius_m[1], angle) for angle in angles[::-1]]
    points = np.array(points)
    points[:, 2] = table_z_m
    camera_from_world = estimate.base_from_camera.inverse() @ world_from_base.inverse()
    projected = project(points, camera_from_world, frame)
    cv2.polylines(image, [projected.astype(np.int32)], True, WORKSPACE_COLOR, 2)
    x, y = projected.max(axis=0).astype(int)
    text_panel(image, ["WORKSPACE (table plane) - not a tag"], (x + 12, y + 65), WORKSPACE_COLOR, .52)
