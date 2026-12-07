"""Stationary known-plane contracts before enabling any vision control."""

from dataclasses import replace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rbe_501_so101.perception.camera import CameraFrame, intrinsics
from rbe_501_so101.perception.detection import Detection, square_corners
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationConfig, LocalizationError
from rbe_501_so101.perception.planar import PlanarLocalizer, PlaneConfig, intersect_plane
from rbe_501_so101.legacy.perception.workspace import WorkspaceConfig, sample_transfer


def test_ray_plane_intersection_and_rejection():
    """Reject parallel or behind-camera intersections rather than fabricate coordinates."""
    points = intersect_plane(np.array([0., 0., 1.]), np.array([[.1, .2, -1.]]), 0.)
    np.testing.assert_allclose(points, [[.1, .2, 0.]])
    for ray in ([1, 0, 0], [0, 0, 1]):
        with pytest.raises(LocalizationError):
            intersect_plane(np.array([0., 0., 1.]), np.array([ray]), 0.)


def test_planar_cube_and_destination_ignore_small_tag_pnp_depth():
    """Use measured rays and known geometry, even when the small-tag 3D pose is wrong."""
    camera = Pose.of(np.diag([1., -1., -1.]), [0., 0., .65])
    cfg = LocalizationConfig(base_from_anchor={0: Pose.euler_z(0, [-.1, -.1, 0])},
                             destination_offset_m=(0., .1, .0125))
    frame = CameraFrame(np.zeros((1080, 1920, 3), np.uint8), 1., intrinsics(1920, 1080, 45), np.zeros(5))
    cube = Pose.euler_z(.4, [.04, -.06, .025])
    target = Pose.euler_z(-.1, [.06, -.12, 0.])
    detections = []
    for tag_id, pose, size in ((0, cfg.base_from_anchor[0], .05), (1, cube, .02), (7, target, .05)):
        measured = camera.inverse() @ pose
        pixels = cv2.projectPoints(square_corners(size), cv2.Rodrigues(measured.matrix[:3,:3])[0],
                                   measured.position, frame.intrinsic, frame.distortion)[0].reshape(4, 2)
        pnp = measured if tag_id == 0 else Pose.euler_z(0, [1, 1, 1])
        detections.append(Detection(tag_id, pixels, pnp, 0., 1., 1.))
    result = PlanarLocalizer(cfg, PlaneConfig(table_z_base_m=0.)).estimate_frame(frame, detections)
    np.testing.assert_allclose(result.base_from_cube.position, [.04, -.06, .0125], atol=1e-10)
    assert result.base_from_cube.yaw == pytest.approx(.4)
    expected = target @ Pose.euler_z(0, [0, .1, .0125])
    np.testing.assert_allclose(result.base_from_destination.matrix, expected.matrix, atol=1e-10)


def test_workspace_sampling_is_reproducible_nearby_and_inside():
    """Both endpoints remain inside the perception-only region and original reach limits."""
    cfg = WorkspaceConfig()
    a = sample_transfer(np.random.default_rng(12), cfg, "random_both")
    b = sample_transfer(np.random.default_rng(12), cfg, "random_both")
    np.testing.assert_array_equal(a.pickup, b.pickup)
    np.testing.assert_array_equal(a.destination, b.destination)
    assert cfg.contains(a.pickup) and cfg.contains(a.destination)
    assert .03 <= np.linalg.norm(a.pickup[:2] - a.destination[:2]) <= .05


@pytest.mark.parametrize("stage", ["fixed", "random_pickup", "random_both", "expanded"])
def test_workspace_sampling_stays_reachable(stage):
    """Many samples retain the original radial/azimuth band and short-transfer scale."""
    cfg = WorkspaceConfig()
    for seed in range(100):
        sample = sample_transfer(np.random.default_rng(seed), cfg, stage)
        for point in (sample.pickup, sample.destination):
            offset = point[:2] - cfg.axis_xy
            assert .14 <= np.linalg.norm(offset) <= .22
            assert abs(np.rad2deg(np.arctan2(offset[1], offset[0]))) <= 40.
        assert .03 <= np.linalg.norm(sample.pickup[:2] - sample.destination[:2]) <= .05


@pytest.mark.parametrize("missing", [0, 1, 7])
def test_planar_missing_essentials_rejected(missing):
    """No perfect camera or cube pose is substituted when essential measurements disappear."""
    cfg = LocalizationConfig()
    frame = CameraFrame(np.zeros((1080, 1920, 3), np.uint8), 1., intrinsics(1920, 1080, 45), np.zeros(5))
    detections = [Detection(i, np.zeros((4, 2)), Pose.euler_z(0., [0, 0, .6]), 0., 1., 1.) for i in (0, 1, 7) if i != missing]
    with pytest.raises(LocalizationError):
        PlanarLocalizer(cfg).estimate_frame(frame, detections)


def test_lifted_tracking_is_not_a_planar_mode():
    """Caller must explicitly leave stationary mode rather than treating a lifted cube as on-table."""
    frame = CameraFrame(np.zeros((10, 10, 3), np.uint8), 0., np.eye(3), np.zeros(5))
    with pytest.raises(LocalizationError, match="stationary"):
        PlanarLocalizer(LocalizationConfig()).estimate_frame(frame, [], stationary_on_table=False)


def test_joint_anchor_fit_and_distortion_correction():
    """Two surveyed anchors recover the camera from distorted image corners, without camera truth input."""
    from rbe_501_so101.perception.anchors import anchor_camera
    cfg = LocalizationConfig(base_from_anchor={0: Pose.euler_z(0, [-.1, -.1, 0]), 6: Pose.euler_z(.2, [.1, .1, 0])})
    camera = Pose.of(np.diag([1., -1., -1.]), [.02, -.04, .65])
    frame = CameraFrame(np.zeros((1080, 1920, 3), np.uint8), 1., intrinsics(1920, 1080, 45),
                        np.array([.1, -.02, .001, -.002, 0.]))
    measured = {}
    for tag_id, pose in cfg.base_from_anchor.items():
        relative = camera.inverse() @ pose
        corners = cv2.projectPoints(square_corners(.05), cv2.Rodrigues(relative.matrix[:3,:3])[0],
                    relative.position, frame.intrinsic, frame.distortion)[0].reshape(4, 2)
        measured[tag_id] = Detection(tag_id, corners, relative, 0., 1., 1.)
    fitted, ids = anchor_camera(frame, measured, cfg, "joint")
    np.testing.assert_allclose(fitted.matrix, camera.matrix, atol=1e-8)
    assert ids == (0, 6)


def test_inconsistent_anchors_cannot_be_averaged_into_success():
    """A joint fit does not bypass the original per-anchor agreement guard."""
    from rbe_501_so101.perception.anchors import anchor_camera
    cfg = LocalizationConfig(base_from_anchor={0: Pose.euler_z(0, [0, 0, 0]), 6: Pose.euler_z(0, [.1, 0, 0])})
    measurements = {i: Detection(i, np.zeros((4, 2)), Pose.euler_z(0, [.3 * i, 0, .6]), 0., 1., 1.) for i in (0, 6)}
    frame = CameraFrame(np.zeros((10, 10, 3), np.uint8), 1., np.eye(3), np.zeros(5))
    with pytest.raises(LocalizationError, match="Inconsistent anchor"):
        anchor_camera(frame, measurements, cfg, "joint")


def test_planar_localizer_delegates_to_injected_cube_localizer() -> None:
    """`PlanarLocalizer` delegates cube localization to an injected `CubeLocalizer` and propagates provenance."""
    from rbe_501_so101.perception.cube_localizer import CubeLocalizationContext, CubePoseEstimate

    camera = Pose.of(np.diag([1.0, -1.0, -1.0]), [0.0, 0.0, 0.65])
    cfg = LocalizationConfig(
        base_from_anchor={0: Pose.euler_z(0.0, [-0.1, -0.1, 0.0])},
        destination_offset_m=(0.0, 0.1, 0.0125),
    )
    frame = CameraFrame(np.zeros((1080, 1920, 3), np.uint8), 1.0, intrinsics(1920, 1080, 45), np.zeros(5))
    target = Pose.euler_z(-0.1, [0.06, -0.12, 0.0])
    # Notice Tag 1 is intentionally omitted from detections!
    detections = []
    for tag_id, pose, size in ((0, cfg.base_from_anchor[0], 0.05), (7, target, 0.05)):
        measured = camera.inverse() @ pose
        pixels = cv2.projectPoints(
            square_corners(size), cv2.Rodrigues(measured.matrix[:3, :3])[0],
            measured.position, frame.intrinsic, frame.distortion,
        )[0].reshape(4, 2)
        detections.append(Detection(tag_id, pixels, measured, 0.0, 1.0, 1.0))

    cv_pose = Pose.euler_z(0.42, [0.05, -0.04, 0.0125])

    class _FakeCvLocalizer:
        name = "cv_cube_3d"

        def localize(self, ctx: CubeLocalizationContext) -> CubePoseEstimate | None:
            assert 1 not in ctx.detections
            return CubePoseEstimate(cv_pose, source="cv_cube_3d", confidence=0.91, tag_ids=(), yaw_mod90=True)

    est = PlanarLocalizer(cfg, PlaneConfig(table_z_base_m=0.0), cube_localizer=_FakeCvLocalizer()).estimate_frame(
        frame, detections
    )
    np.testing.assert_allclose(est.base_from_cube.matrix, cv_pose.matrix, atol=1e-10)
    assert est.cube_source == "cv_cube_3d"
    assert est.cube_confidence == pytest.approx(0.91)
    assert est.cube_yaw_mod90 is True
    assert est.cube_tag_ids == ()

