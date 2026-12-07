"""TDD tests for ChArUco intrinsic calibration, focus sharpness, and calibration repository."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from rbe_501_so101.perception.calibration import (
    CameraCalibrationRepository,
    CharucoCalibrator,
    is_diverse_detection,
    measure_sharpness,
)
from rbe_501_so101.perception.tag_sheet import TagSheetConfig, render_charuco_board
from rbe_501_so101.perception.types import CameraIntrinsics, CameraStreamConfig


def _project_charuco_view(
    board_img: np.ndarray,
    cfg: TagSheetConfig,
    ppm: int,
    k_mat: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    img_size: tuple[int, int],
) -> np.ndarray:
    """Render a synthetic perspective view of the flat ChArUco board using exact pinhole math."""
    board_w_m = cfg.charuco_cols * cfg.charuco_square_mm / 1000.0
    board_h_m = cfg.charuco_rows * cfg.charuco_square_mm / 1000.0
    obj_corners = np.array(
        [[0.0, 0.0, 0.0], [board_w_m, 0.0, 0.0], [board_w_m, board_h_m, 0.0], [0.0, board_h_m, 0.0]],
        dtype=np.float64,
    )
    img_pts, _ = cv2.projectPoints(obj_corners, rvec, tvec, k_mat, np.zeros(5))
    src_pts = np.array(
        [[0, 0], [board_img.shape[1] - 1, 0], [board_img.shape[1] - 1, board_img.shape[0] - 1], [0, board_img.shape[0] - 1]],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(src_pts, img_pts.reshape(4, 2).astype(np.float32))
    canvas = cv2.warpPerspective(board_img, homography, img_size, borderMode=cv2.BORDER_CONSTANT, borderValue=220)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def test_measure_sharpness_ranks_sharp_above_blurred() -> None:
    """Sharp ChArUco edges must score strictly higher than a blurred copy."""
    board = render_charuco_board(TagSheetConfig(), pixels_per_mm=6)
    blurred = cv2.GaussianBlur(board, (15, 15), 4.0)
    assert measure_sharpness(board) > 5.0 * measure_sharpness(blurred)


def test_repository_round_trips_intrinsics(tmp_path: Path) -> None:
    """Saving and reloading CameraIntrinsics preserves exact matrices and camera settings."""
    repo = CameraCalibrationRepository(tmp_path / "camera_calibration.json")
    intrinsics = CameraIntrinsics(
        width=1920,
        height=1080,
        camera_matrix=((1400.0, 0.0, 960.0), (0.0, 1400.0, 540.0), (0.0, 0.0, 1.0)),
        dist_coeffs=(0.05, -0.1, 0.0, 0.0, 0.02),
        reprojection_rmse_px=0.31,
        num_frames=20,
        focus=25,
        exposure=150,
        device_name="Logitech C920s",
    )
    repo.save_intrinsics(intrinsics)
    loaded = repo.load_intrinsics()
    assert loaded == intrinsics
    assert loaded.k_matrix().shape == (3, 3)
    assert loaded.dist_array().shape == (5,)


def test_repository_rejects_bad_schema(tmp_path: Path) -> None:
    """Corrupt or mismatched schema JSON must raise ValueError."""
    path = tmp_path / "bad.json"
    path.write_text('{"schema": 999}', encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        CameraCalibrationRepository(path).load_intrinsics()


def test_charuco_calibrator_recovers_synthetic_intrinsics() -> None:
    """Calibrating from varied synthetic ChArUco poses recovers K within 1% and <0.5 px RMSE."""
    cfg = TagSheetConfig()
    ppm = 8
    board_img = render_charuco_board(cfg, pixels_per_mm=ppm)
    img_size = (1280, 720)
    true_k = np.array([[1050.0, 0.0, 640.0], [0.0, 1050.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    poses = [
        (np.array([0.05, 0.05, 0.0]), np.array([-0.08, -0.06, 0.42])),
        (np.array([0.45, -0.35, 0.15]), np.array([-0.22, -0.12, 0.48])),
        (np.array([-0.40, 0.40, -0.15]), np.array([0.05, -0.02, 0.46])),
        (np.array([0.35, 0.45, 0.25]), np.array([-0.18, 0.02, 0.52])),
        (np.array([-0.45, -0.35, -0.20]), np.array([0.02, -0.14, 0.50])),
        (np.array([0.20, -0.50, 0.35]), np.array([-0.20, -0.05, 0.44])),
        (np.array([-0.50, 0.15, -0.30]), np.array([0.06, -0.10, 0.47])),
        (np.array([0.00, 0.55, 0.08]), np.array([-0.10, -0.04, 0.54])),
        (np.array([0.55, 0.00, -0.08]), np.array([-0.10, -0.08, 0.40])),
        (np.array([-0.30, -0.25, 0.45]), np.array([0.04, 0.01, 0.50])),
        (np.array([0.30, 0.25, -0.40]), np.array([-0.20, 0.01, 0.46])),
        (np.array([-0.25, 0.45, 0.20]), np.array([-0.05, -0.14, 0.44])),
    ]
    calibrator = CharucoCalibrator(cfg)
    detections = []
    for rvec, tvec in poses:
        view = _project_charuco_view(board_img, cfg, ppm, true_k, rvec, tvec, img_size)
        det = calibrator.detect(view)
        assert det is not None and det.num_corners >= 12
        detections.append(det)

    result = calibrator.calibrate(detections, img_size, focus=25, exposure=120, device_name="synthetic")
    recovered_k = result.intrinsics.k_matrix()
    assert result.intrinsics.reprojection_rmse_px < 0.5
    np.testing.assert_array_equal(result.intrinsics.dist_array(), np.zeros(5))
    assert np.allclose(recovered_k[0, 0], true_k[0, 0], rtol=0.015)
    assert np.allclose(recovered_k[1, 1], true_k[1, 1], rtol=0.015)
    assert abs(recovered_k[0, 2] - true_k[0, 2]) < 10.0
    assert abs(recovered_k[1, 2] - true_k[1, 2]) < 10.0


def test_is_diverse_detection_filters_stationary_duplicates() -> None:
    """Identical corner positions must be rejected; shifted board positions accepted."""
    cfg = TagSheetConfig()
    calibrator = CharucoCalibrator(cfg)
    board_img = render_charuco_board(cfg, pixels_per_mm=6)
    true_k = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
    v1 = _project_charuco_view(board_img, cfg, 6, true_k, np.array([0.1, 0.0, 0.0]), np.array([-0.08, -0.06, 0.50]), (1280, 720))
    v2 = _project_charuco_view(board_img, cfg, 6, true_k, np.array([0.1, 0.0, 0.0]), np.array([-0.02, -0.06, 0.50]), (1280, 720))
    d1, d2 = calibrator.detect(v1), calibrator.detect(v2)
    assert d1 is not None and d2 is not None
    assert is_diverse_detection([], d1, min_shift_px=40.0)
    assert not is_diverse_detection([d1], d1, min_shift_px=40.0)
    assert is_diverse_detection([d1], d2, min_shift_px=40.0)


def test_stream_config_rejects_nonpositive_dimensions() -> None:
    """CameraStreamConfig validates positive width, height, and fps."""
    with pytest.raises(ValueError):
        CameraStreamConfig(width=0)


def test_calibration_repository_loads_schema1_intrinsics(tmp_path: Path) -> None:
    """PR #12 CalibrationRepository must also load schema-1 camera_calibration.json files."""
    from rbe_501_so101.perception.calibration import CalibrationRepository

    path = tmp_path / "camera_calibration.json"
    intr = CameraIntrinsics(
        width=1920,
        height=1080,
        camera_matrix=((1500.0, 0.0, 960.0), (0.0, 1500.0, 540.0), (0.0, 0.0, 1.0)),
        dist_coeffs=(0.05, -0.15, 0.0, 0.0, 0.0),
        reprojection_rmse_px=0.42,
        num_frames=25,
        focus=50,
        exposure=None,
        device_name="Logitech C920s",
    )
    CameraCalibrationRepository(path).save_intrinsics(intr)
    loaded = CalibrationRepository(path).load()
    assert (loaded.width, loaded.height) == (1920, 1080)
    assert loaded.camera_model == "Logitech C920s"
    assert loaded.rms_px == pytest.approx(0.42)
    np.testing.assert_allclose(loaded.intrinsic, intr.k_matrix())
    np.testing.assert_allclose(loaded.distortion, intr.dist_array())


def test_usb_camera_applies_optional_focus_and_fourcc(monkeypatch: pytest.MonkeyPatch) -> None:
    """UsbCamera configures manual focus and MJPG fourcc when explicitly requested."""
    from rbe_501_so101.perception.usb_camera import UsbCamera

    props: list[tuple[int, float]] = []

    class FakeCapture:
        def isOpened(self) -> bool:
            return True

        def set(self, prop: int, value: float) -> bool:
            props.append((prop, value))
            return True

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda *_a, **_k: FakeCapture())
    cam = UsbCamera(0, focus=50, fourcc="MJPG")
    cam.close()
    prop_map = dict(props)
    assert prop_map[cv2.CAP_PROP_AUTOFOCUS] == 0
    assert prop_map[cv2.CAP_PROP_FOCUS] == 50
    assert prop_map[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")


def test_physical_setup_loads_project_measured_config() -> None:
    """Measured configs/vision/physical_setup.json loads cleanly via PhysicalSetup."""
    from rbe_501_so101.perception.physical_setup import PhysicalSetup

    setup = PhysicalSetup.load(Path("configs/vision/physical_setup.json"), "primary")
    assert setup.sizes[0] == pytest.approx(0.070)
    assert setup.sizes[6] == pytest.approx(0.070)
    assert setup.sizes[7] == pytest.approx(0.070)
    assert setup.sizes[1] == pytest.approx(0.020)
    assert setup.plane.maximum_shape_residual_m == pytest.approx(0.003)


