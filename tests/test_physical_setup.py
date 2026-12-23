"""Measured setup parsing and camera-only UI without hardware or simulated truth fallback."""

import json
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rbe_501_so101.perception.calibration import Calibration, CalibrationRepository
from rbe_501_so101.perception.camera import CameraFrame, intrinsics
from rbe_501_so101.perception.detection import Detection, TagDetector, square_corners, tag_image
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationConfig
from rbe_501_so101.perception.physical_setup import MEASURED_STATUS, PhysicalSetup
from rbe_501_so101.perception.planar import PlanarLocalizer, PlaneConfig
from scripts.perception.usb_camera import cli_parser, overlay_rgb, save_capture


def setup_file(folder):
    """Synthetic unit-test survey only; these values are never published as hardware measurements."""
    calibration = Calibration(640, 480, np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1.]]), np.zeros(5), "SYNTHETIC_TEST", .1)
    CalibrationRepository(folder / "intrinsics.json").save(calibration, {"synthetic": True})
    record = json.loads(Path("configs/vision/physical_setup.template.json").read_text())
    record.update(status=MEASURED_STATUS, calibration_file="intrinsics.json", measurements_verified=True,
                  printed_tag_sheet_verified_against_opencv=True, resolution_width_height=[640, 480], table_z_base_m=0.,
                  base_from_anchor_a_4x4=np.eye(4).tolist(), destination_tag_from_cube_center_4x4=Pose.euler_z(0, [0, .1, .0125]).matrix.tolist())
    path = folder / "setup.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path, record


def test_measured_setup_loads_without_simulated_mount_defaults(tmp_path):
    """Only values in the synthetic survey enter the physical plane/localization configuration."""
    path, _ = setup_file(tmp_path)
    setup = PhysicalSetup.load(path)
    assert setup.plane.table_z_base_m == 0.
    assert setup.sizes[1] == .020
    np.testing.assert_array_equal(setup.localization.base_from_anchor[0].matrix, np.eye(4))


@pytest.mark.parametrize("field,value", [("table_z_base_m", None), ("base_from_anchor_a_4x4", None),
                                         ("resolution_width_height", [1920, 1080]), ("measurements_verified", False),
                                         ("measurements_verified", "yes"), ("fps", None)])
def test_invalid_survey_refused(tmp_path, field, value):
    """Missing geometry, resolution mismatch and unverified inputs are not silently accepted."""
    path, record = setup_file(tmp_path)
    record[field] = value
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        PhysicalSetup.load(path)


def test_joint_setup_requires_secondary_survey(tmp_path):
    """A secondary marker cannot count as a surveyed anchor merely because it is detected."""
    path, _ = setup_file(tmp_path)
    with pytest.raises(ValueError, match="secondary"):
        PhysicalSetup.load(path, "joint")


def test_uncalibrated_tag_preview_has_no_metric_pose():
    """The plug-in check decodes real dictionary pixels but cannot invent distance."""
    gray = tag_image(1, 160)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    original = image.copy()
    _, result = overlay_rgb(image, 1., None, None, {1: .02}, TagDetector())
    assert 1 in result["tag_ids"] and not result["localized"]
    assert "tag_poses_camera_m" not in result
    np.testing.assert_array_equal(image, original)


def test_saved_calibration_png_is_raw_rgb(tmp_path):
    """Captured board pixels are lossless and not contaminated with debug labels."""
    image = np.zeros((20, 30, 3), np.uint8)
    image[2, 3] = [9, 20, 31]
    path = save_capture(tmp_path, image)
    decoded = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(decoded, image)


def test_calibrated_preview_reports_translation_and_rotation():
    """Recorded-image path exposes full camera-frame pose for independent physical diagnostics."""
    calibration = Calibration(640, 480, np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1.]]), np.zeros(5), "SYNTHETIC", .1)
    corners = cv2.projectPoints(square_corners(.025), np.array([2.4, .2, .1]), np.array([.01, 0, .1]),
                               calibration.intrinsic, calibration.distortion)[0].reshape(4, 2)
    warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [199, 0], [199, 199], [0, 199]]), corners.astype(np.float32))
    gray = cv2.warpPerspective(tag_image(1, 160), warp, (640, 480), borderValue=255)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    _, result = overlay_rgb(image, 1., calibration, None, {1: .02}, TagDetector())
    pose = result["tag_poses_camera_m"]["1"]
    assert np.asarray(pose["rotation_matrix"]).shape == (3, 3)
    assert pose["translation_m"][2] > 0 and not result["localized"]


def test_measured_marker_sizes_reach_joint_and_planar_fits():
    """Unequal measured anchors/destination do not use hidden nominal 50 mm values."""
    cfg = LocalizationConfig(base_from_anchor={0: Pose.euler_z(0, [-.1, -.1, 0]), 6: Pose.euler_z(0, [.1, .1, 0])},
                             anchor_black_sizes_m={0: .045, 6: .055})
    camera = Pose.of(np.diag([1., -1., -1.]), [.01, -.02, .65])
    frame = CameraFrame(np.zeros((1080, 1920, 3), np.uint8), 1., intrinsics(1920, 1080, 45), np.zeros(5))
    mounts = {**cfg.base_from_anchor, 1: Pose.euler_z(.3, [.02, -.04, .025]), 7: Pose.euler_z(0, [.06, -.12, 0])}
    sizes = {0: .045, 6: .055, 1: .020, 7: .040}
    detections = []
    for tag_id, mount in mounts.items():
        relative = camera.inverse() @ mount
        pixels = cv2.projectPoints(square_corners(sizes[tag_id]), cv2.Rodrigues(relative.matrix[:3,:3])[0],
                                   relative.position, frame.intrinsic, frame.distortion)[0].reshape(4, 2)
        detections.append(Detection(tag_id, pixels, relative, 0., 1., 1.))
    estimate = PlanarLocalizer(cfg, PlaneConfig(table_z_base_m=0., anchor_mode="joint", destination_black_m=.040)).estimate_frame(frame, detections)
    np.testing.assert_allclose(estimate.base_from_camera.matrix, camera.matrix, atol=1e-8)
    np.testing.assert_allclose(estimate.base_from_cube.position, [.02, -.04, .0125], atol=1e-8)


def test_missing_tags_rejected_in_physical_preview(tmp_path):
    """A black calibrated image does not silently become a physical cube pose."""
    path, _ = setup_file(tmp_path)
    setup = PhysicalSetup.load(path)
    image = np.zeros((480, 640, 3), np.uint8)
    _, result = overlay_rgb(image, 1., setup.calibration, setup, setup.sizes, TagDetector())
    assert not result["localized"] and "Missing essential" in result["rejection"]


def test_camera_only_cli_can_show_help_without_opening_device():
    """Argument inspection never imports or constructs a robot backend."""
    assert cli_parser().parse_args(["--device", "2"]).device == 2


def test_anchor_consistency_m_defaults_and_overrides(tmp_path):
    """`anchor_consistency_m` falls back to 8 mm when omitted and propagates when configured."""
    path, record = setup_file(tmp_path)
    record.pop("anchor_consistency_m", None)
    path.write_text(json.dumps(record), encoding="utf-8")
    assert PhysicalSetup.load(path).localization.consistency_m == pytest.approx(0.008)

    record["anchor_consistency_m"] = 0.015
    path.write_text(json.dumps(record), encoding="utf-8")
    assert PhysicalSetup.load(path).localization.consistency_m == pytest.approx(0.015)


@pytest.mark.parametrize("bad_value", [0.0, -0.005, True, "0.015"])
def test_invalid_anchor_consistency_m_refused(tmp_path, bad_value):
    """Non-positive or non-numeric `anchor_consistency_m` values are rejected."""
    path, record = setup_file(tmp_path)
    record["anchor_consistency_m"] = bad_value
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="anchor_consistency_m"):
        PhysicalSetup.load(path)


def test_checked_in_physical_setup_uses_configured_anchor_consistency():
    """The checked-in physical setup config exposes its configured anchor consistency gate."""
    setup = PhysicalSetup.load(Path("configs/vision/physical_setup.json"), "joint")
    assert setup.localization.consistency_m == pytest.approx(0.015)

