"""Physical preparation works offline and refuses mismatched calibration inputs."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rbe_501_so101.perception.calibration import BoardConfig, Calibration, CalibrationRepository, calibrate_images


def test_charuco_preview_detects_declared_id_map():
    """The proposed board has an explicit layout, not an assumed match to the print."""
    board = BoardConfig().board()
    image = board.generateImage((1400, 1000), marginSize=40)
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(image)
    assert len(ids) == 24  # (7-1)*(5-1) chessboard intersections.
    assert len(corners) == len(ids)
    np.testing.assert_array_equal(board.getIds().ravel(), np.arange(17))


def test_calibration_repository_roundtrip_and_no_overwrite(tmp_path):
    """Physical calibration is reusable, validated and never silently replaced."""
    calibration = Calibration(640, 480, np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]]),
                              np.zeros(5), "test-camera", .2)
    repository = CalibrationRepository(tmp_path / "calibration.json")
    repository.save(calibration, {"note": "synthetic unit test"})
    np.testing.assert_array_equal(repository.load().intrinsic, calibration.intrinsic)
    with pytest.raises(FileExistsError):
        repository.save(calibration, {})


def test_insufficient_physical_images_refused():
    """No fabricated calibration is created when physical views are unavailable."""
    with pytest.raises(ValueError, match="20 accepted"):
        calibrate_images([], BoardConfig(), "unknown")
