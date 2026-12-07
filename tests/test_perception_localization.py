"""Synthetic transforms and failure contracts independent of renderer ground truth."""

from dataclasses import replace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rbe_501_so101.perception.camera import CameraFrame, intrinsics
from rbe_501_so101.perception.detection import Detection, TagDetector, square_corners
from rbe_501_so101.perception.geometry import Pose, cube_tags
from rbe_501_so101.perception.localization import LocalizationConfig, LocalizationError, Localizer


def measurement(tag_id: int, pose: Pose) -> Detection:
    """Perfect synthetic camera observation used only to test composition algebra."""
    return Detection(tag_id, np.zeros((4, 2)), pose, 0., 1., 10.)


@pytest.mark.parametrize("face", range(5))
def test_all_faces_localize_same_center(face):
    """Tag-specific orientation and translation are both required for correct centers."""
    cfg = LocalizationConfig()
    base_from_camera = Pose.euler_z(.2, [.1, -.2, 1.])
    cube = Pose.euler_z(-.3, [.25, .03, .77])
    anchor = measurement(0, base_from_camera.inverse() @ cfg.base_from_anchor[0])
    tag = cube_tags()[face]
    observed = measurement(tag.tag_id, base_from_camera.inverse() @ cube @ tag.parent_from_tag)
    destination = measurement(7, base_from_camera.inverse() @ Pose.euler_z(0., [.2, -.04, .75]))
    result = Localizer(cfg).estimate([anchor, observed, destination], 1.)
    np.testing.assert_allclose(result.base_from_cube.matrix, cube.matrix, atol=1e-12)
    assert result.cube_tag_ids == (tag.tag_id,)


@pytest.mark.parametrize("failure", ["cube", "destination", "stale", "duplicate", "inconsistent", "ambiguous"])
def test_measurement_failures_are_explicit(failure):
    """Missing/stale/conflicting data cannot silently become a valid initial pose."""
    cfg = LocalizationConfig(base_from_anchor={0: Pose.euler_z(0., [0, 0, 0]), 6: Pose.euler_z(0., [.1, 0, 0])})
    detections = [measurement(0, cfg.base_from_anchor[0]),
                  measurement(1, Pose.euler_z(0., [.1, .1, .1])), measurement(7, Pose.euler_z(0., [.2, 0, 0]))]
    if failure == "cube":
        detections.pop(1)
    elif failure == "destination":
        detections.pop()
    elif failure == "stale":
        detections[0] = replace(detections[0], timestamp_s=0.)
    elif failure == "duplicate":
        detections.append(detections[0])
    elif failure == "inconsistent":
        detections.append(measurement(6, Pose.euler_z(0., [.3, 0, 0])))
    else:
        detections[1] = replace(detections[1], ambiguity_gap_px=0.)
    with pytest.raises(LocalizationError):
        Localizer(cfg).estimate(detections, 1.)


def test_secondary_anchor_is_explicit_fallback():
    """B can replace absent A only when its surveyed pose is configured."""
    cfg = LocalizationConfig(base_from_anchor={0: Pose.euler_z(0, [0, 0, 0]), 6: Pose.euler_z(0, [.1, 0, 0])})
    detections = [measurement(6, cfg.base_from_anchor[6]), measurement(1, Pose.euler_z(0, [.2, 0, .1])),
                  measurement(7, Pose.euler_z(0, [.1, .1, 0]))]
    assert Localizer(cfg).estimate(detections, 1.).anchor_ids == (6,)


def test_known_projected_pose_ippe():
    """PnP recovers meters/rotation from ideal projected corners in prescribed order."""
    matrix = intrinsics(1920, 1080, 45)
    frame = CameraFrame(np.zeros((1080, 1920, 3), np.uint8), 1., matrix, np.zeros(5))
    rvec, tvec = np.array([2.5, .1, .3]), np.array([.02, -.01, .6])
    corners = cv2.projectPoints(square_corners(.02), rvec, tvec, matrix, np.zeros(5))[0].reshape(4, 2)
    detected = TagDetector().estimate(1, corners, frame, .02)
    assert detected is not None
    np.testing.assert_allclose(detected.camera_from_tag.position, tvec, atol=1e-9)
    np.testing.assert_allclose(detected.camera_from_tag.matrix[:3, :3], cv2.Rodrigues(rvec)[0], atol=1e-9)


def test_localizer_has_no_simulator_dependency():
    """Truth is restricted to external validation utilities, not estimator implementation."""
    import ast
    import inspect

    import rbe_501_so101.perception.localization as module
    tree = ast.parse(inspect.getsource(module))
    imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert not any(name and name.startswith("mujoco") for name in imports)
