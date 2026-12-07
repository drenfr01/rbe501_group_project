"""TDD tests for CubeDetectorMode, CubeCvConfig, CubeLocalizer protocol, and BlueCubeLocalizer."""

from __future__ import annotations

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rbe_501_so101.config import (
    CubeCvConfig,
    CubeDetectorMode,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
)
from rbe_501_so101.perception.camera import CameraFrame, intrinsics
from rbe_501_so101.perception.cube_localizer import (
    AprilTagCubeLocalizer,
    CubeLocalizationContext,
    CubeLocalizer,
    CubePoseEstimate,
    FallbackCubeLocalizer,
    build_cube_localizer,
)
from rbe_501_so101.perception.detection import Detection, square_corners
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.planar import PlaneConfig


class _StubLocalizer:
    """Minimal `CubeLocalizer` stub recording invocation order and returning a preset estimate."""

    def __init__(self, name: str, result: CubePoseEstimate | None, log: list[str]) -> None:
        self.name = name
        self._result = result
        self._log = log

    def localize(self, ctx: CubeLocalizationContext) -> CubePoseEstimate | None:
        self._log.append(self.name)
        return self._result


def _make_tag1_context(
    cube_center: tuple[float, float, float] = (0.20, -0.05, 0.01761),
    yaw_rad: float = 0.35,
    table_z_base_m: float = 0.00491,
    cube_side_m: float = 0.0254,
    include_tag1: bool = True,
    corrupt_corners: bool = False,
) -> tuple[CubeLocalizationContext, Pose]:
    """Build a calibrated `CubeLocalizationContext` with an optional synthetic Tag ID 1 detection."""
    camera = Pose.of(np.diag([1.0, -1.0, -1.0]), [0.20, -0.05, 0.60])
    frame = CameraFrame(
        image=np.zeros((1080, 1920, 3), dtype=np.uint8),
        timestamp_s=1.0,
        intrinsic=intrinsics(1920, 1080, 45.0),
        distortion=np.zeros(5, dtype=float),
    )
    cube_pose = Pose.euler_z(yaw_rad, list(cube_center))
    detections: dict[int, Detection] = {}
    if include_tag1:
        top_pose = Pose.euler_z(yaw_rad, [cube_center[0], cube_center[1], table_z_base_m + cube_side_m])
        cam_from_top = camera.inverse() @ top_pose
        corners = cv2.projectPoints(
            square_corners(0.020),
            cv2.Rodrigues(cam_from_top.matrix[:3, :3])[0],
            cam_from_top.position,
            frame.intrinsic,
            frame.distortion,
        )[0].reshape(4, 2)
        if corrupt_corners:
            corners = corners.copy()
            corners[0] += np.array([45.0, -30.0])
        detections[1] = Detection(1, corners, cam_from_top, 0.1, 1.0, 5.0)
    ctx = CubeLocalizationContext(
        frame=frame,
        base_from_camera=camera,
        detections=detections,
        table_z_base_m=table_z_base_m,
        cube_side_m=cube_side_m,
    )
    return ctx, cube_pose


def test_cube_detector_mode_values_and_pick_place_defaults() -> None:
    """`CubeDetectorMode` exposes the three CLI strings and defaults to `hybrid` on pick-place config."""
    assert CubeDetectorMode.HYBRID == "hybrid"
    assert CubeDetectorMode.CV_ONLY == "cv_only"
    assert CubeDetectorMode.APRILTAG_ONLY == "apriltag_only"
    pp_cfg = PhysicalPickPlaceConfig()
    assert pp_cfg.cube_detector_mode is CubeDetectorMode.HYBRID
    assert isinstance(pp_cfg.cube_cv, CubeCvConfig)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hsv_lower": (130, 90, 60), "hsv_upper": (95, 255, 255)},
        {"hsv_lower": (-1, 90, 60)},
        {"hsv_upper": (180, 255, 255)},
        {"workspace_r_min_m": 0.35, "workspace_r_max_m": 0.30},
        {"workspace_az_limit_deg": 0.0},
        {"min_blob_area_px": 0},
        {"min_blob_area_px": 5000, "max_blob_area_px": 1000},
        {"morph_open_px": 0},
        {"min_iou": 0.0},
        {"min_iou": 1.2},
        {"roi_pad_px": -1},
        {"coarse_xy_step_m": 0.0},
        {"fine_yaw_step_deg": -1.0},
        {"polish_xy_radius_m": 0.0},
        {"white_balance_max_shift": -1.0},
        {"fine_yaw_radius_deg": 0.0},
        {"polish_yaw_radius_deg": 0.0},
        {"polish_blur_ksize": 4},
        {"polish_soft_temp": 0.0},
    ],
)
def test_cube_cv_config_rejects_invalid_parameters(kwargs: dict[str, object]) -> None:
    """`CubeCvConfig` fails closed on invalid HSV bounds, workspace geometry, IoU, or step sizes."""
    with pytest.raises(ValueError):
        CubeCvConfig(**kwargs)  # type: ignore[arg-type]


def test_apriltag_cube_localizer_recovers_center_and_returns_none_on_miss_or_bad_geometry() -> None:
    """`AprilTagCubeLocalizer` matches planar ray-plane cube center and returns `None` cleanly on failure."""
    plane = PlaneConfig(table_z_base_m=0.00491, tag_black_m=0.020)
    localizer = AprilTagCubeLocalizer(plane)
    assert isinstance(localizer, CubeLocalizer)

    ctx_ok, expected_pose = _make_tag1_context(yaw_rad=0.35)
    est = localizer.localize(ctx_ok)
    assert est is not None
    assert est.source == "apriltag_planar"
    assert est.confidence == pytest.approx(1.0)
    assert est.tag_ids == (1,)
    assert est.yaw_mod90 is False
    np.testing.assert_allclose(est.base_from_cube.position, expected_pose.position, atol=1e-9)
    assert est.base_from_cube.yaw == pytest.approx(0.35, abs=1e-9)

    ctx_missing, _ = _make_tag1_context(include_tag1=False)
    assert localizer.localize(ctx_missing) is None

    ctx_corrupt, _ = _make_tag1_context(include_tag1=True, corrupt_corners=True)
    assert localizer.localize(ctx_corrupt) is None


def test_fallback_cube_localizer_order_short_circuit_and_validation() -> None:
    """`FallbackCubeLocalizer` executes stages in order, short-circuits on hit, and rejects empty stages."""
    with pytest.raises(ValueError):
        FallbackCubeLocalizer(())

    ctx, expected_pose = _make_tag1_context(include_tag1=False)
    est_a = CubePoseEstimate(expected_pose, "stage_a", 1.0, (1,), yaw_mod90=False)
    est_b = CubePoseEstimate(expected_pose, "stage_b", 0.88, (), yaw_mod90=True)

    # First stage succeeds -> second stage is not invoked.
    log1: list[str] = []
    fb1 = FallbackCubeLocalizer((_StubLocalizer("a", est_a, log1), _StubLocalizer("b", est_b, log1)))
    assert isinstance(fb1, CubeLocalizer)
    assert fb1.localize(ctx) == est_a
    assert log1 == ["a"]

    # First stage returns None -> falls back to second stage.
    log2: list[str] = []
    fb2 = FallbackCubeLocalizer((_StubLocalizer("a", None, log2), _StubLocalizer("b", est_b, log2)))
    assert fb2.localize(ctx) == est_b
    assert log2 == ["a", "b"]

    # All stages return None -> returns None.
    log3: list[str] = []
    fb3 = FallbackCubeLocalizer((_StubLocalizer("a", None, log3), _StubLocalizer("b", None, log3)))
    assert fb3.localize(ctx) is None
    assert log3 == ["a", "b"]


def test_build_cube_localizer_constructs_all_three_modes() -> None:
    """Factory wires `apriltag_only`, `cv_only`, and `hybrid` into the expected `CubeLocalizer` graph."""
    plane = PlaneConfig()
    cv_cfg = CubeCvConfig()
    env_cfg = PhysicalEnvironmentConfig()

    at_only = build_cube_localizer(CubeDetectorMode.APRILTAG_ONLY, plane, cv_cfg, env_cfg)
    assert isinstance(at_only, AprilTagCubeLocalizer)

    cv_only = build_cube_localizer(CubeDetectorMode.CV_ONLY, plane, cv_cfg, env_cfg)
    assert isinstance(cv_only, CubeLocalizer)
    assert cv_only.name == "cv_cube_3d"

    hybrid = build_cube_localizer(CubeDetectorMode.HYBRID, plane, cv_cfg, env_cfg)
    assert isinstance(hybrid, FallbackCubeLocalizer)
    assert [stage.name for stage in hybrid.stages] == ["apriltag_planar", "cv_cube_3d"]


# ---------------------------------------------------------------------------
# TDD Slice 2: 3D Visible-Face Blue-Cube CV Localizer
# ---------------------------------------------------------------------------


def _make_oblique_camera() -> tuple[Pose, np.ndarray, np.ndarray]:
    """Build a realistic overhead-oblique camera pose, intrinsics, and radial distortion."""
    cam_pos = np.array([0.34, -0.415, 0.345], dtype=float)
    target = np.array([0.20, 0.0, 0.017], dtype=float)
    z_axis = target - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    x_axis = np.cross(z_axis, world_up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    camera = Pose.of(rot, cam_pos)
    intrinsic = intrinsics(1920, 1080, 43.0)
    distortion = np.array([0.08, -0.15, 0.001, -0.001, 0.0], dtype=float)
    return camera, intrinsic, distortion


def _render_synthetic_blue_cube_frame(
    cx: float,
    cy: float,
    yaw_rad: float,
    *,
    table_z_base_m: float = 0.00491,
    cube_side_m: float = 0.0254,
    sharpie_hole: bool = False,
    decoy_xy: tuple[float, float] | None = None,
) -> tuple[CubeLocalizationContext, Pose]:
    """Render a realistic 3D blue cube (with white top sticker) on a beige desk."""
    camera, intrinsic, distortion = _make_oblique_camera()
    image = np.full((1080, 1920, 3), (195, 185, 165), dtype=np.uint8)
    cam_from_base = camera.inverse()
    rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]
    tvec = cam_from_base.position

    def _draw_cube(x: float, y: float, yaw: float, blue_rgb: tuple[int, int, int], white_top: bool) -> list[np.ndarray]:
        h = cube_side_m / 2.0
        local = np.array(
            [
                [-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0],
                [-h, -h, cube_side_m], [h, -h, cube_side_m], [h, h, cube_side_m], [-h, h, cube_side_m],
            ],
            dtype=float,
        )
        c, s = math.cos(yaw), math.sin(yaw)
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        pts_base = local @ rot_z.T + np.array([x, y, table_z_base_m])
        proj = cv2.projectPoints(pts_base, rvec, tvec, intrinsic, distortion)[0].reshape(8, 2)
        faces = [
            ((1, 2, 6, 5), np.array([1.0, 0.0, 0.0])),
            ((3, 0, 4, 7), np.array([-1.0, 0.0, 0.0])),
            ((2, 3, 7, 6), np.array([0.0, 1.0, 0.0])),
            ((0, 1, 5, 4), np.array([0.0, -1.0, 0.0])),
        ]
        drawn: list[np.ndarray] = []
        for idx, normal in faces:
            face_center = pts_base[list(idx)].mean(axis=0)
            if float(np.dot(rot_z @ normal, camera.position - face_center)) > 0.0:
                poly = np.round(proj[list(idx)]).astype(np.int32)
                cv2.fillConvexPoly(image, poly, blue_rgb)
                drawn.append(poly)
        if white_top:
            top_poly = np.round(proj[[4, 5, 6, 7]]).astype(np.int32)
            cv2.fillConvexPoly(image, top_poly, (235, 235, 235))
        return drawn

    visible_polys = _draw_cube(cx, cy, yaw_rad, (65, 130, 225), white_top=True)
    if sharpie_hole and visible_polys:
        # Paint a dark interior "15" mark inside the largest visible blue vertical face.
        biggest = max(visible_polys, key=cv2.contourArea)
        center = tuple(np.round(biggest.mean(axis=0)).astype(int))
        cv2.circle(image, center, 6, (25, 25, 25), thickness=-1)
    if decoy_xy is not None:
        _draw_cube(decoy_xy[0], decoy_xy[1], 0.2, (55, 125, 230), white_top=False)

    frame = CameraFrame(image=image, timestamp_s=1.0, intrinsic=intrinsic, distortion=distortion)
    ctx = CubeLocalizationContext(
        frame=frame,
        base_from_camera=camera,
        detections={},
        table_z_base_m=table_z_base_m,
        cube_side_m=cube_side_m,
    )
    truth = Pose.euler_z(yaw_rad, [cx, cy, table_z_base_m + cube_side_m / 2.0])
    return ctx, truth


def _yaw_error_mod90_deg(est_rad: float, truth_rad: float) -> float:
    """Smallest angular difference in degrees modulo 90 degrees."""
    half_pi = math.pi / 2.0
    diff = (est_rad - truth_rad + half_pi / 2.0) % half_pi - half_pi / 2.0
    return abs(math.degrees(diff))


@pytest.mark.parametrize("yaw_deg", [0.0, 0.5, 30.0, 45.0, 70.0, 89.5, -18.0])
def test_blue_cube_localizer_recovers_pose_across_yaws_and_wraparound(yaw_deg: float) -> None:
    """3D visible-face IoU fit recovers cube center within 1.0 mm XY and 1.5 deg mod-90 yaw."""
    from rbe_501_so101.perception.cube_cv import BlueCubeLocalizer

    localizer = BlueCubeLocalizer(CubeCvConfig(), PhysicalEnvironmentConfig())
    ctx, truth = _render_synthetic_blue_cube_frame(0.22, -0.05, math.radians(yaw_deg))
    est = localizer.localize(ctx)

    assert est is not None
    assert est.source == "cv_cube_3d"
    assert est.tag_ids == ()
    assert est.yaw_mod90 is True
    assert est.confidence >= 0.85
    xy_err_mm = float(np.linalg.norm(est.base_from_cube.position[:2] - truth.position[:2])) * 1000.0
    assert xy_err_mm < 1.0, f"XY error {xy_err_mm:.2f} mm at yaw={yaw_deg} deg"
    assert est.base_from_cube.position[2] == pytest.approx(truth.position[2], abs=1e-9)
    yaw_err_deg = _yaw_error_mod90_deg(est.base_from_cube.yaw, truth.yaw)
    assert yaw_err_deg < 1.5, f"Mod-90 yaw error {yaw_err_deg:.2f} deg at yaw={yaw_deg} deg"


def test_blue_cube_localizer_does_not_clip_outer_pan_boundary_cube() -> None:
    """3D swept pan-centered workspace mask keeps outer-reach cubes (`r=0.295 m`, `x_base~0.334 m`) intact."""
    from rbe_501_so101.config import SIM_PAN_AXIS_XY
    from rbe_501_so101.perception.cube_cv import BlueCubeLocalizer

    env_cfg = PhysicalEnvironmentConfig()
    pan_base_x = SIM_PAN_AXIS_XY[0] - env_cfg.robot_mount_pos_m[0]
    cx, cy = pan_base_x + 0.295, 0.02
    localizer = BlueCubeLocalizer(CubeCvConfig(), env_cfg)
    ctx, truth = _render_synthetic_blue_cube_frame(cx, cy, math.radians(25.0))
    est = localizer.localize(ctx)

    assert est is not None
    xy_err_mm = float(np.linalg.norm(est.base_from_cube.position[:2] - truth.position[:2])) * 1000.0
    assert xy_err_mm < 1.0


def test_blue_cube_localizer_heals_interior_sharpie_hole_on_blue_face() -> None:
    """`RETR_EXTERNAL` filled contour heals dark interior Sharpie markings without degrading accuracy."""
    from rbe_501_so101.perception.cube_cv import BlueCubeLocalizer

    localizer = BlueCubeLocalizer(CubeCvConfig(), PhysicalEnvironmentConfig())
    ctx, truth = _render_synthetic_blue_cube_frame(0.21, -0.02, math.radians(35.0), sharpie_hole=True)
    est = localizer.localize(ctx)

    assert est is not None
    xy_err_mm = float(np.linalg.norm(est.base_from_cube.position[:2] - truth.position[:2])) * 1000.0
    assert xy_err_mm < 1.0
    assert _yaw_error_mod90_deg(est.base_from_cube.yaw, truth.yaw) < 1.5


def test_blue_cube_localizer_handles_specular_desaturated_side_face() -> None:
    """Default HSV saturation floor (`S >= 50`) retains specularly washed-out blue side faces."""
    from rbe_501_so101.perception.cube_cv import BlueCubeLocalizer

    # Render one face with real-world specular glare (RGB ~ 110, 125, 144 -> HSV S ~ 60).
    camera, intrinsic, distortion = _make_oblique_camera()
    image = np.full((1080, 1920, 3), (195, 185, 165), dtype=np.uint8)
    cam_from_base = camera.inverse()
    rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]
    tvec = cam_from_base.position
    cx, cy, table_z, side, yaw = 0.20, 0.06, 0.00491, 0.0254, math.radians(78.0)
    h = side / 2.0
    local = np.array(
        [[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0],
         [-h, -h, side], [h, -h, side], [h, h, side], [-h, h, side]],
        dtype=float,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    pts_base = local @ rot_z.T + np.array([cx, cy, table_z])
    proj = cv2.projectPoints(pts_base, rvec, tvec, intrinsic, distortion)[0].reshape(8, 2)
    face_colors = [(40, 115, 170), (108, 125, 145), (40, 115, 170), (108, 125, 145)]
    faces = [
        ((1, 2, 6, 5), np.array([1.0, 0.0, 0.0])),
        ((3, 0, 4, 7), np.array([-1.0, 0.0, 0.0])),
        ((2, 3, 7, 6), np.array([0.0, 1.0, 0.0])),
        ((0, 1, 5, 4), np.array([0.0, -1.0, 0.0])),
    ]
    for (idx, normal), rgb in zip(faces, face_colors, strict=True):
        if float(np.dot(rot_z @ normal, camera.position - pts_base[list(idx)].mean(axis=0))) > 0.0:
            cv2.fillConvexPoly(image, np.round(proj[list(idx)]).astype(np.int32), rgb)
    cv2.fillConvexPoly(image, np.round(proj[[4, 5, 6, 7]]).astype(np.int32), (235, 235, 235))

    ctx = CubeLocalizationContext(
        frame=CameraFrame(image, 1.0, intrinsic, distortion),
        base_from_camera=camera,
        detections={},
        table_z_base_m=table_z,
        cube_side_m=side,
    )
    est = BlueCubeLocalizer(CubeCvConfig(), PhysicalEnvironmentConfig()).localize(ctx)
    assert est is not None
    assert float(np.linalg.norm(est.base_from_cube.position[:2] - np.array([cx, cy]))) * 1000.0 < 1.0
    assert _yaw_error_mod90_deg(est.base_from_cube.yaw, yaw) < 1.5


def test_blue_cube_localizer_ignores_out_of_workspace_decoy_and_rejects_malformed_blob() -> None:
    """Out-of-workspace blue decoys are masked away, and non-cubic low-IoU blobs return `None`."""
    from rbe_501_so101.perception.cube_cv import BlueCubeLocalizer

    localizer = BlueCubeLocalizer(CubeCvConfig(), PhysicalEnvironmentConfig())

    # Decoy far outside workspace (x=0.48, y=0.25) while true cube sits inside workspace.
    ctx_decoy, truth = _render_synthetic_blue_cube_frame(0.21, -0.04, math.radians(20.0), decoy_xy=(0.48, 0.25))
    est = localizer.localize(ctx_decoy)
    assert est is not None
    assert float(np.linalg.norm(est.base_from_cube.position[:2] - truth.position[:2])) * 1000.0 < 1.0

    # Malformed huge thin blue stripe inside workspace -> IoU far below min_iou -> None.
    camera, intrinsic, distortion = _make_oblique_camera()
    image = np.full((1080, 1920, 3), (195, 185, 165), dtype=np.uint8)
    cam_from_base = camera.inverse()
    rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]
    tvec = cam_from_base.position
    stripe_3d = np.array([[0.15, -0.08, 0.005], [0.27, -0.08, 0.005], [0.27, -0.07, 0.005], [0.15, -0.07, 0.005]])
    stripe_px = np.round(cv2.projectPoints(stripe_3d, rvec, tvec, intrinsic, distortion)[0].reshape(4, 2)).astype(np.int32)
    cv2.fillConvexPoly(image, stripe_px, (60, 130, 230))
    bad_ctx = CubeLocalizationContext(
        frame=CameraFrame(image, 1.0, intrinsic, distortion),
        base_from_camera=camera,
        detections={},
        table_z_base_m=0.00491,
        cube_side_m=0.0254,
    )
    assert localizer.localize(bad_ctx) is None


def test_blue_cube_localizer_recovers_pose_under_warm_tungsten_lighting() -> None:
    """Workspace Lab b* white-balance recovers blue cube shifted to cyan-green under warm evening light."""
    from rbe_501_so101.perception.cube_cv import BlueCubeLocalizer

    # Simulate warm tungsten evening shift (+15 Lab b*): warm wood desk and dim H~91 blue cube.
    camera, intrinsic, distortion = _make_oblique_camera()
    image = np.full((1080, 1920, 3), (180, 152, 92), dtype=np.uint8)
    cam_from_base = camera.inverse()
    rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]
    tvec = cam_from_base.position
    cx, cy, table_z, side, yaw = 0.20, 0.07, 0.00491, 0.0254, math.radians(53.8)
    h = side / 2.0
    local = np.array(
        [[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0],
         [-h, -h, side], [h, -h, side], [h, h, side], [-h, h, side]],
        dtype=float,
    )
    c, s = math.cos(yaw), math.sin(yaw)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    pts_base = local @ rot_z.T + np.array([cx, cy, table_z])
    proj = cv2.projectPoints(pts_base, rvec, tvec, intrinsic, distortion)[0].reshape(8, 2)
    # Observed real evening cube RGBs (brighter side ~ [35, 78, 80], shaded side ~ [26, 62, 66]).
    face_colors = [(35, 78, 80), (26, 62, 66), (35, 78, 80), (26, 62, 66)]
    faces = [
        ((1, 2, 6, 5), np.array([1.0, 0.0, 0.0])),
        ((3, 0, 4, 7), np.array([-1.0, 0.0, 0.0])),
        ((2, 3, 7, 6), np.array([0.0, 1.0, 0.0])),
        ((0, 1, 5, 4), np.array([0.0, -1.0, 0.0])),
    ]
    for (idx, normal), rgb in zip(faces, face_colors, strict=True):
        if float(np.dot(rot_z @ normal, camera.position - pts_base[list(idx)].mean(axis=0))) > 0.0:
            cv2.fillConvexPoly(image, np.round(proj[list(idx)]).astype(np.int32), rgb)
    cv2.fillConvexPoly(image, np.round(proj[[4, 5, 6, 7]]).astype(np.int32), (220, 200, 145))

    ctx = CubeLocalizationContext(
        frame=CameraFrame(image, 1.0, intrinsic, distortion),
        base_from_camera=camera,
        detections={},
        table_z_base_m=table_z,
        cube_side_m=side,
    )
    est = BlueCubeLocalizer(CubeCvConfig(), PhysicalEnvironmentConfig()).localize(ctx)
    assert est is not None
    assert est.confidence >= 0.85
    assert float(np.linalg.norm(est.base_from_cube.position[:2] - np.array([cx, cy]))) * 1000.0 < 1.0
    assert _yaw_error_mod90_deg(est.base_from_cube.yaw, yaw) < 1.5


