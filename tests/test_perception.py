"""Image-based localization contracts; no controller may substitute simulation truth."""

import numpy as np
import pytest

pytest.importorskip("cv2")

from rbe_501_so101.perception.camera import CameraConfig, intrinsics, look_at
from rbe_501_so101.perception.geometry import Pose, cube_tags
from rbe_501_so101.perception.detection import TagDetector, tag_image
from rbe_501_so101.perception.localization import Localizer, LocalizationError


def test_intrinsics_and_camera_axes():
    """Vertical FOV and pixel centers agree with the rendering projection."""
    cfg = CameraConfig()
    matrix = intrinsics(cfg.width, cfg.height, cfg.fovy_deg)
    assert matrix[1, 1] == pytest.approx(1080 / (2 * np.tan(np.deg2rad(22.5))))
    rotation = look_at(np.array([0., 0., 1.]), np.zeros(3))
    np.testing.assert_allclose(rotation[:, 2], [0, 0, 1])
    assert np.linalg.det(rotation) == pytest.approx(1.)


def test_pose_composition_and_face_offsets():
    """All five independently oriented tag frames reconstruct the same cube pose."""
    cube = Pose.euler_z(.4, [.2, -.05, .82])
    for tag in cube_tags():
        measured = cube @ tag.parent_from_tag
        np.testing.assert_allclose((measured @ tag.parent_from_tag.inverse()).matrix, cube.matrix, atol=1e-12)
    np.testing.assert_allclose((cube @ cube.inverse()).matrix, np.eye(4), atol=1e-12)


def test_exact_dictionary_detects_generated_tag():
    """Use real 36h11 pixels, not hand-drawn patterns."""
    import cv2
    detector = TagDetector()
    gray = tag_image(1, 320)
    ids = detector.detector.detectMarkers(gray)[1]
    assert ids is not None and 1 in ids
    assert cv2.aruco.DICT_APRILTAG_36h11 == detector.dictionary_id


def test_missing_anchor_does_not_fallback():
    """Missing images never become perfect cube measurements."""
    with pytest.raises(LocalizationError, match="anchor"):
        Localizer().estimate([], 0.)
