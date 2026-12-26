"""3D visible-face blue-cube CV localizer for stationary on-table captures."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import cv2
import numpy as np

from rbe_501_so101.config import SIM_PAN_AXIS_XY, CubeCvConfig, PhysicalEnvironmentConfig
from rbe_501_so101.core.types import RoiTransform
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.cube_localizer import CubeLocalizationContext, CubePoseEstimate
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationError
from rbe_501_so101.perception.planar import intersect_plane

_HALF_PI = math.pi / 2.0
_AA_SUBPIXEL_SHIFT = 4
_AA_SUBPIXEL_SCALE = float(1 << _AA_SUBPIXEL_SHIFT)
_VERTICAL_FACES: tuple[tuple[tuple[int, int, int, int], np.ndarray], ...] = (
    ((1, 2, 6, 5), np.array([1.0, 0.0, 0.0], dtype=float)),
    ((3, 0, 4, 7), np.array([-1.0, 0.0, 0.0], dtype=float)),
    ((2, 3, 7, 6), np.array([0.0, 1.0, 0.0], dtype=float)),
    ((0, 1, 5, 4), np.array([0.0, -1.0, 0.0], dtype=float)),
)
_TOP_FACE: tuple[tuple[int, int, int, int], np.ndarray] = (
    (4, 5, 6, 7),
    np.array([0.0, 0.0, 1.0], dtype=float),
)


@dataclass(frozen=True)
class _CameraProjection:
    """Precomputed camera extrinsics and calibration for repeated 3D projections."""

    rvec: np.ndarray
    tvec: np.ndarray
    camera_pos_base: np.ndarray
    intrinsic: np.ndarray
    distortion: np.ndarray

    @classmethod
    def from_frame(cls, frame: CameraFrame, base_from_camera: Pose) -> _CameraProjection:
        """Invert `base_from_camera` once and cache OpenCV Rodrigues vector."""
        cam_from_base = base_from_camera.inverse()
        rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]
        return cls(
            rvec=rvec,
            tvec=cam_from_base.position.copy(),
            camera_pos_base=base_from_camera.position.copy(),
            intrinsic=frame.intrinsic,
            distortion=frame.distortion,
        )

    def project(self, points_base: np.ndarray) -> np.ndarray:
        """Project `(N, 3)` base-frame points into distorted image pixel coordinates."""
        pts, _ = cv2.projectPoints(points_base, self.rvec, self.tvec, self.intrinsic, self.distortion)
        return pts.reshape(-1, 2)


def _sector_boundary_xy(
    cv_cfg: CubeCvConfig,
    env_cfg: PhysicalEnvironmentConfig,
    *,
    pan_base_xy: np.ndarray | None = None,
) -> np.ndarray:
    """Build closed `(2*N, 2)` polar sector boundary centered on `shoulder_pan` in base XY."""
    pan_xy = (
        np.asarray(SIM_PAN_AXIS_XY, dtype=float) - np.asarray(env_cfg.robot_mount_pos_m[:2], dtype=float)
        if pan_base_xy is None
        else np.asarray(pan_base_xy, dtype=float)
    )
    r_inner = max(0.0, cv_cfg.workspace_r_min_m - cv_cfg.workspace_margin_m)
    r_outer = cv_cfg.workspace_r_max_m + cv_cfg.workspace_margin_m
    angles = np.deg2rad(np.linspace(-cv_cfg.workspace_az_limit_deg, cv_cfg.workspace_az_limit_deg, cv_cfg.workspace_arc_samples))
    unit = np.column_stack([np.cos(angles), np.sin(angles)])
    inner = pan_xy + r_inner * unit
    outer = pan_xy + r_outer * unit[::-1]
    return np.vstack([inner, outer])


def project_workspace_mask(
    frame: CameraFrame,
    base_from_camera: Pose,
    table_z_base_m: float,
    cube_side_m: float,
    cv_cfg: CubeCvConfig,
    env_cfg: PhysicalEnvironmentConfig,
    *,
    pan_base_xy: np.ndarray | None = None,
    pan_xy: np.ndarray | None = None,
    max_stack_height: int = 1,
) -> np.ndarray:
    """Project the height-aware 3D pan-centered workspace sector to a uint8 mask."""
    h, w = frame.image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    proj = _CameraProjection.from_frame(frame, base_from_camera)
    resolved_pan = pan_xy if pan_xy is not None else pan_base_xy
    xy = _sector_boundary_xy(cv_cfg, env_cfg, pan_base_xy=resolved_pan)
    height_mult = 1.0 if max_stack_height <= 1 else (float(max_stack_height) + 0.5)
    top_z = table_z_base_m + height_mult * cube_side_m
    bot_px = np.round(proj.project(np.column_stack([xy, np.full(len(xy), table_z_base_m)]))).astype(np.int32)
    top_px = np.round(proj.project(np.column_stack([xy, np.full(len(xy), top_z)]))).astype(np.int32)
    cv2.fillPoly(mask, [bot_px], 255)
    cv2.fillPoly(mask, [top_px], 255)
    n = len(xy)
    for i in range(n):
        j = (i + 1) % n
        quad = np.array([bot_px[i], bot_px[j], top_px[j], top_px[i]], dtype=np.int32)
        cv2.fillConvexPoly(mask, quad, 255)
    return mask


def workspace_roi_transform(workspace_mask: np.ndarray, *, pad_px: int = 0) -> RoiTransform:
    """Build a typed `RoiTransform` tightly bounding `workspace_mask` plus optional padding."""
    img_h, img_w = workspace_mask.shape[:2]
    x, y, w, h = cv2.boundingRect(workspace_mask)
    if w <= 0 or h <= 0:
        return RoiTransform(x0=0, y0=0, width=img_w, height=img_h, full_width=img_w, full_height=img_h)
    x0 = max(0, x - pad_px)
    y0 = max(0, y - pad_px)
    x1 = min(img_w, x + w + pad_px)
    y1 = min(img_h, y + h + pad_px)
    return RoiTransform(x0=x0, y0=y0, width=x1 - x0, height=y1 - y0, full_width=img_w, full_height=img_h)


def _normalize_workspace_white_balance(
    image_rgb: np.ndarray,
    workspace_mask: np.ndarray,
    cv_cfg: CubeCvConfig,
) -> np.ndarray:
    """Shift CIE Lab `b*` so workspace desk median aligns with `white_balance_ref_lab_b`."""
    if cv_cfg.white_balance_ref_lab_b is None or cv_cfg.white_balance_max_shift <= 0.0:
        return image_rgb
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    ws_b_vals = lab[workspace_mask > 0, 2]
    if ws_b_vals.size == 0:
        return image_rgb
    delta_b = float(
        np.clip(
            cv_cfg.white_balance_ref_lab_b - float(np.median(ws_b_vals)),
            -cv_cfg.white_balance_max_shift,
            cv_cfg.white_balance_max_shift,
        )
    )
    if abs(delta_b) < 1e-3:
        return image_rgb
    shifted = lab.astype(np.float32)
    shifted[:, :, 2] = np.clip(shifted[:, :, 2] + delta_b, 0.0, 255.0)
    return cv2.cvtColor(shifted.astype(np.uint8), cv2.COLOR_LAB2RGB)


def segment_blue_cube_mask(
    image_rgb: np.ndarray,
    workspace_mask: np.ndarray,
    cv_cfg: CubeCvConfig,
) -> np.ndarray | None:
    """Segment the blue cube inside `workspace_mask`, normalizing illuminant shift and healing holes."""
    balanced = _normalize_workspace_white_balance(image_rgb, workspace_mask, cv_cfg)
    hsv = cv2.cvtColor(balanced, cv2.COLOR_RGB2HSV)
    raw = cv2.inRange(hsv, np.asarray(cv_cfg.hsv_lower, dtype=np.uint8), np.asarray(cv_cfg.hsv_upper, dtype=np.uint8))
    masked = cv2.bitwise_and(raw, workspace_mask)
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cv_cfg.morph_open_px, cv_cfg.morph_open_px))
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cv_cfg.morph_close_px, cv_cfg.morph_close_px))
    cleaned = cv2.morphologyEx(cv2.morphologyEx(masked, cv2.MORPH_OPEN, open_k), cv2.MORPH_CLOSE, close_k)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv_cfg.min_blob_area_px <= cv2.contourArea(c) <= cv_cfg.max_blob_area_px]
    if not valid:
        return None
    best = max(valid, key=cv2.contourArea)
    filled = np.zeros_like(workspace_mask)
    cv2.drawContours(filled, [best], -1, 255, thickness=cv2.FILLED)
    return filled


def initial_cube_xy_from_mask(
    mask: np.ndarray,
    frame: CameraFrame,
    base_from_camera: Pose,
    table_z_base_m: float,
    cube_side_m: float,
    offset_fraction: float,
    height_fraction: float = 0.45,
) -> np.ndarray:
    """Intersect undistorted mask centroid ray with mid-cube plane and offset away from camera."""
    moments = cv2.moments(mask, binaryImage=True)
    if moments["m00"] <= 0.0:
        raise LocalizationError("Empty blue cube mask")
    centroid = np.array([[[moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]]]], dtype=float)
    norm_xy = cv2.undistortPoints(centroid, frame.intrinsic, frame.distortion).reshape(1, 2)
    ray = np.column_stack([norm_xy, np.ones(1)]) @ base_from_camera.matrix[:3, :3].T
    hit = intersect_plane(base_from_camera.position, ray, table_z_base_m + height_fraction * cube_side_m)[0]
    away = hit[:2] - base_from_camera.position[:2]
    norm = float(np.linalg.norm(away))
    if norm > 1e-9:
        return hit[:2] + (away / norm) * (offset_fraction * cube_side_m)
    return hit[:2].copy()


def _cube_local_corners(cube_side_m: float) -> np.ndarray:
    """Return `(8, 3)` local cube corners with base at `z=0` and top at `z=cube_side_m`."""
    h = cube_side_m / 2.0
    return np.array(
        [
            [-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0],
            [-h, -h, cube_side_m], [h, -h, cube_side_m], [h, h, cube_side_m], [-h, h, cube_side_m],
        ],
        dtype=float,
    )


def _draw_visible_faces_into(
    buf: np.ndarray,
    local_corners: np.ndarray,
    cx: float,
    cy: float,
    table_z_base_m: float,
    yaw: float,
    proj: _CameraProjection,
    roi_origin_xy: tuple[int, int],
    *,
    include_top_face: bool,
) -> None:
    """Render front-facing cube faces into preallocated uint8 ROI buffer `buf`."""
    buf.fill(0)
    c, s = math.cos(yaw), math.sin(yaw)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    pts_base = local_corners @ rot_z.T + np.array([cx, cy, table_z_base_m])
    pts_roi = np.round(proj.project(pts_base) - np.asarray(roi_origin_xy, dtype=float)).astype(np.int32)
    faces = (*_VERTICAL_FACES, _TOP_FACE) if include_top_face else _VERTICAL_FACES
    for idx, normal in faces:
        face_center = pts_base[list(idx)].mean(axis=0)
        if float(np.dot(rot_z @ normal, proj.camera_pos_base - face_center)) > 0.0:
            cv2.fillConvexPoly(buf, pts_roi[list(idx)], 255)


def render_visible_cube_mask(
    cx: float,
    cy: float,
    table_z_base_m: float,
    cube_side_m: float,
    yaw: float,
    frame: CameraFrame,
    base_from_camera: Pose,
    roi_origin_xy: tuple[int, int],
    roi_shape_hw: tuple[int, int],
    *,
    include_top_face: bool = False,
) -> np.ndarray:
    """Project a resting 3D cube and render its perspective-visible faces inside the requested ROI."""
    buf = np.zeros(roi_shape_hw, dtype=np.uint8)
    proj = _CameraProjection.from_frame(frame, base_from_camera)
    _draw_visible_faces_into(
        buf,
        _cube_local_corners(cube_side_m),
        cx,
        cy,
        table_z_base_m,
        yaw,
        proj,
        roi_origin_xy,
        include_top_face=include_top_face,
    )
    return buf


def _extract_padded_roi(mask: np.ndarray, pad_px: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop `mask` around its non-zero bounding box padded by `pad_px` within image bounds."""
    x, y, w, h = cv2.boundingRect(mask)
    img_h, img_w = mask.shape[:2]
    x0 = max(0, x - pad_px)
    y0 = max(0, y - pad_px)
    x1 = min(img_w, x + w + pad_px)
    y1 = min(img_h, y + h + pad_px)
    return mask[y0:y1, x0:x1].copy(), (x0, y0)


def _score_binary_candidate(
    obs_roi: np.ndarray,
    obs_area: int,
    cand_buf: np.ndarray,
    inter_buf: np.ndarray,
    local_corners: np.ndarray,
    cx: float,
    cy: float,
    table_z_base_m: float,
    yaw_w: float,
    proj: _CameraProjection,
    roi_origin_xy: tuple[int, int],
    *,
    include_top_face: bool,
) -> float:
    """Render one binary silhouette candidate and return its IoU against `obs_roi`."""
    _draw_visible_faces_into(
        cand_buf, local_corners, cx, cy, table_z_base_m,
        yaw_w, proj, roi_origin_xy, include_top_face=include_top_face,
    )
    cand_area = cv2.countNonZero(cand_buf)
    if cand_area == 0:
        return -1.0
    cv2.bitwise_and(obs_roi, cand_buf, dst=inter_buf)
    inter = cv2.countNonZero(inter_buf)
    return inter / float(obs_area + cand_area - inter)


def _search_stage(
    obs_roi: np.ndarray,
    obs_area: int,
    local_corners: np.ndarray,
    table_z_base_m: float,
    proj: _CameraProjection,
    roi_origin_xy: tuple[int, int],
    xs: np.ndarray,
    ys: np.ndarray,
    yaws: np.ndarray,
    *,
    include_top_face: bool,
) -> tuple[float, float, float, float]:
    """Evaluate all `(x, y, yaw)` grid candidates and return the highest-IoU tuple."""
    cand_buf = np.empty_like(obs_roi)
    inter_buf = np.empty_like(obs_roi)
    best = (float(xs[0]), float(ys[0]), float(yaws[0]), -1.0)
    for yaw, cx, cy in itertools.product(yaws, xs, ys):
        yaw_w = float(yaw % _HALF_PI)
        iou = _score_binary_candidate(
            obs_roi, obs_area, cand_buf, inter_buf, local_corners,
            float(cx), float(cy), table_z_base_m, yaw_w, proj, roi_origin_xy,
            include_top_face=include_top_face,
        )
        if iou > best[3]:
            best = (float(cx), float(cy), yaw_w, iou)
    return best


def _symmetric_grid(center: float, radius: float, step: float) -> np.ndarray:
    """Generate evenly spaced grid values in `[center - radius, center + radius]`."""
    steps = max(1, int(round(radius / step)))
    return center + np.arange(-steps, steps + 1, dtype=float) * step


def _draw_visible_faces_aa_into(
    buf: np.ndarray,
    local_corners: np.ndarray,
    cx: float,
    cy: float,
    table_z_base_m: float,
    yaw: float,
    proj: _CameraProjection,
    roi_origin_xy: tuple[int, int],
    *,
    include_top_face: bool,
) -> None:
    """Render front-facing cube faces with 1/16-px anti-aliased subpixel coverage into `buf`."""
    buf.fill(0)
    c, s = math.cos(yaw), math.sin(yaw)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    pts_base = local_corners @ rot_z.T + np.array([cx, cy, table_z_base_m])
    pts_roi = np.round((proj.project(pts_base) - np.asarray(roi_origin_xy, dtype=float)) * _AA_SUBPIXEL_SCALE).astype(
        np.int32
    )
    faces = (*_VERTICAL_FACES, _TOP_FACE) if include_top_face else _VERTICAL_FACES
    for idx, normal in faces:
        face_center = pts_base[list(idx)].mean(axis=0)
        if float(np.dot(rot_z @ normal, proj.camera_pos_base - face_center)) > 0.0:
            cv2.fillConvexPoly(buf, pts_roi[list(idx)], 255, lineType=cv2.LINE_AA, shift=_AA_SUBPIXEL_SHIFT)


def _weighted_mod90_peak(
    scores: list[tuple[float, float, float, float]],
    band: float,
    temp: float,
) -> tuple[float, float, float, float]:
    """Compute softmax-weighted `(x, y, mod-90 yaw, peak_iou)` across top-band polish candidates."""
    best_iou = max(t[0] for t in scores)
    top = [t for t in scores if t[0] >= best_iou - band]
    weights = np.array([math.exp((t[0] - best_iou) / temp) for t in top], dtype=float)
    weights /= float(weights.sum())
    wx = float(sum(w * t[1] for w, t in zip(weights, top, strict=True)))
    wy = float(sum(w * t[2] for w, t in zip(weights, top, strict=True)))
    sin4 = sum(w * math.sin(4.0 * t[3]) for w, t in zip(weights, top, strict=True))
    cos4 = sum(w * math.cos(4.0 * t[3]) for w, t in zip(weights, top, strict=True))
    wyaw = float((math.atan2(sin4, cos4) / 4.0) % _HALF_PI)
    return wx, wy, wyaw, best_iou


def _score_soft_candidate(
    obs_soft: np.ndarray,
    obs_sum: float,
    cand_buf: np.ndarray,
    local_corners: np.ndarray,
    x_val: float,
    y_val: float,
    table_z_base_m: float,
    yaw_w: float,
    proj: _CameraProjection,
    roi_origin_xy: tuple[int, int],
    *,
    include_top_face: bool,
) -> float | None:
    """Render one anti-aliased silhouette candidate and return soft IoU or None if empty."""
    _draw_visible_faces_aa_into(
        cand_buf, local_corners, x_val, y_val, table_z_base_m,
        yaw_w, proj, roi_origin_xy, include_top_face=include_top_face,
    )
    cand_f = cand_buf.astype(np.float32) / 255.0
    cand_sum = float(cand_f.sum())
    if cand_sum <= 0.0:
        return None
    inter = float(np.minimum(obs_soft, cand_f).sum())
    return inter / (obs_sum + cand_sum - inter)


def _polish_stage_soft(
    obs_roi: np.ndarray,
    local_corners: np.ndarray,
    table_z_base_m: float,
    proj: _CameraProjection,
    roi_origin_xy: tuple[int, int],
    cx: float,
    cy: float,
    yaw: float,
    cv_cfg: CubeCvConfig,
) -> tuple[float, float, float, float]:
    """Refine `(x, y, yaw)` using anti-aliased soft IoU and top-band circular peak centroiding."""
    k = cv_cfg.polish_blur_ksize
    obs_soft = cv2.GaussianBlur(obs_roi, (k, k), cv_cfg.polish_blur_sigma).astype(np.float32) / 255.0
    obs_sum = float(obs_soft.sum())
    cand_buf = np.empty_like(obs_roi)
    xs = _symmetric_grid(cx, cv_cfg.polish_xy_radius_m, cv_cfg.polish_xy_step_m)
    ys = _symmetric_grid(cy, cv_cfg.polish_xy_radius_m, cv_cfg.polish_xy_step_m)
    yaws = (yaw + np.deg2rad(_symmetric_grid(0.0, cv_cfg.polish_yaw_radius_deg, cv_cfg.polish_yaw_step_deg))) % _HALF_PI
    scores: list[tuple[float, float, float, float]] = []
    for yaw_w, x_val, y_val in itertools.product(yaws, xs, ys):
        soft_iou = _score_soft_candidate(
            obs_soft, obs_sum, cand_buf, local_corners,
            float(x_val), float(y_val), table_z_base_m, float(yaw_w), proj, roi_origin_xy,
            include_top_face=cv_cfg.include_top_face,
        )
        if soft_iou is not None:
            scores.append((soft_iou, float(x_val), float(y_val), float(yaw_w)))
    if not scores:
        return cx, cy, yaw, 0.0
    return _weighted_mod90_peak(scores, cv_cfg.polish_soft_band, cv_cfg.polish_soft_temp)


def fit_cube_pose_iou(
    mask: np.ndarray,
    init_xy: np.ndarray,
    frame: CameraFrame,
    base_from_camera: Pose,
    table_z_base_m: float,
    cube_side_m: float,
    cv_cfg: CubeCvConfig,
) -> tuple[float, float, float, float] | None:
    """Run 3-stage coarse -> fine -> anti-aliased soft-polish IoU maximization over `(x, y, yaw mod 90 deg)`."""
    obs_roi, roi_origin = _extract_padded_roi(mask, cv_cfg.roi_pad_px)
    obs_area = cv2.countNonZero(obs_roi)
    if obs_area == 0:
        return None
    proj = _CameraProjection.from_frame(frame, base_from_camera)
    local_corners = _cube_local_corners(cube_side_m)
    coarse_yaws = np.deg2rad(np.arange(0.0, 90.0, cv_cfg.coarse_yaw_step_deg, dtype=float))
    cx, cy, yaw, _ = _search_stage(
        obs_roi, obs_area, local_corners, table_z_base_m, proj, roi_origin,
        _symmetric_grid(float(init_xy[0]), cv_cfg.coarse_xy_radius_m, cv_cfg.coarse_xy_step_m),
        _symmetric_grid(float(init_xy[1]), cv_cfg.coarse_xy_radius_m, cv_cfg.coarse_xy_step_m),
        coarse_yaws, include_top_face=cv_cfg.include_top_face,
    )
    fine_yaws = (yaw + np.deg2rad(_symmetric_grid(0.0, cv_cfg.fine_yaw_radius_deg, cv_cfg.fine_yaw_step_deg))) % _HALF_PI
    cx, cy, yaw, _ = _search_stage(
        obs_roi, obs_area, local_corners, table_z_base_m, proj, roi_origin,
        _symmetric_grid(cx, cv_cfg.fine_xy_radius_m, cv_cfg.fine_xy_step_m),
        _symmetric_grid(cy, cv_cfg.fine_xy_radius_m, cv_cfg.fine_xy_step_m),
        fine_yaws, include_top_face=cv_cfg.include_top_face,
    )
    cx, cy, yaw, best_iou = _polish_stage_soft(
        obs_roi, local_corners, table_z_base_m, proj, roi_origin, cx, cy, yaw, cv_cfg
    )
    return (cx, cy, yaw, best_iou) if best_iou >= cv_cfg.min_iou else None


class BlueCubeLocalizer:
    """Localize a resting blue cube via 3D visible-face silhouette IoU maximization."""

    name: str = "cv_cube_3d"

    def __init__(
        self,
        cv_cfg: CubeCvConfig = CubeCvConfig(),
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        *,
        pan_base_xy: np.ndarray | None = None,
    ) -> None:
        """Store validated CV parameters and physical environment geometry."""
        self._cv_cfg = cv_cfg
        self._env_cfg = env_cfg
        self._pan_base_xy = None if pan_base_xy is None else np.asarray(pan_base_xy, dtype=float).copy()

    def localize(self, ctx: CubeLocalizationContext) -> CubePoseEstimate | None:
        """Segment the blue cube inside the desk workspace and fit its 3D silhouette pose."""
        ws_mask = project_workspace_mask(
            ctx.frame,
            ctx.base_from_camera,
            ctx.table_z_base_m,
            ctx.cube_side_m,
            self._cv_cfg,
            self._env_cfg,
            pan_base_xy=self._pan_base_xy,
        )
        cube_mask = segment_blue_cube_mask(ctx.frame.image, ws_mask, self._cv_cfg)
        if cube_mask is None:
            return None
        try:
            init_xy = initial_cube_xy_from_mask(
                cube_mask, ctx.frame, ctx.base_from_camera, ctx.table_z_base_m, ctx.cube_side_m,
                self._cv_cfg.initial_ray_offset_fraction, self._cv_cfg.initial_ray_height_fraction,
            )
        except LocalizationError:
            return None
        fitted = fit_cube_pose_iou(
            cube_mask, init_xy, ctx.frame, ctx.base_from_camera, ctx.table_z_base_m, ctx.cube_side_m, self._cv_cfg
        )
        if fitted is None:
            return None
        cx, cy, yaw, best_iou = fitted
        pose = Pose.euler_z(yaw, [cx, cy, ctx.table_z_base_m + ctx.cube_side_m / 2.0])
        return CubePoseEstimate(
            base_from_cube=pose,
            source=self.name,
            confidence=best_iou,
            tag_ids=(),
            yaw_mod90=True,
        )
