"""TDD tests for printable 1:1 AprilTag 36h11 and ChArUco calibration sheets."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from rbe_501_so101.perception.tag_sheet import (
    TagSheetConfig,
    generate_tag_sheet_pdf,
    render_charuco_board,
    render_marker,
)


def _with_white_margin(img: np.ndarray, pad_px: int = 40) -> np.ndarray:
    """Surround a tag image with a white quiet zone for detection."""
    return cv2.copyMakeBorder(img, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=255)


def test_config_rejects_invalid_dimensions() -> None:
    """Tag dimensions must fit inside cut guides and ChArUco squares, with unique IDs."""
    with pytest.raises(ValueError, match="cube_tag_mm"):
        TagSheetConfig(cube_tag_mm=25.0, cube_cut_mm=25.0)
    with pytest.raises(ValueError, match="charuco_marker_mm"):
        TagSheetConfig(charuco_square_mm=20.0, charuco_marker_mm=20.0)
    with pytest.raises(ValueError, match="unique"):
        TagSheetConfig(anchor_ids=(0, 1))
    with pytest.raises(ValueError, match="unique"):
        TagSheetConfig(destination_tag_id=0)


def test_default_table_tags_are_upsized_with_full_quiet_zone() -> None:
    """Table anchor and destination tags default to 70 mm with >= 1 module quiet zone."""
    cfg = TagSheetConfig()
    assert cfg.anchor_tag_mm == 70.0
    assert cfg.anchor_cut_mm == 90.0
    assert cfg.destination_tag_id == 7
    min_quiet_zone_mm = cfg.anchor_tag_mm / 8.0
    assert (cfg.anchor_cut_mm - cfg.anchor_tag_mm) / 2.0 >= min_quiet_zone_mm


@pytest.mark.parametrize("tag_id", [0, 6, 7, 1, 2, 3, 4, 5, 10])
def test_rendered_markers_decode_to_exact_36h11_ids(tag_id: int) -> None:
    """Every generated tag must decode cleanly to its exact DICT_APRILTAG_36h11 ID."""
    cfg = TagSheetConfig()
    assert cfg.anchor_ids == (0, 6)
    assert cfg.destination_tag_id == 7
    img = _with_white_margin(render_marker(tag_id, side_px=240, dictionary_id=cfg.dictionary_id))
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.dictionary_id)
    detector = cv2.aruco.ArucoDetector(dictionary)
    corners, ids, _ = detector.detectMarkers(img)
    assert ids is not None
    assert ids.ravel().tolist() == [tag_id]
    assert len(corners) == 1


def test_rendered_charuco_board_detects_all_corners() -> None:
    """The generated ChArUco board must be cleanly detected by OpenCV CharucoDetector."""
    cfg = TagSheetConfig()
    board_img = _with_white_margin(render_charuco_board(cfg, pixels_per_mm=8), pad_px=80)
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (cfg.charuco_cols, cfg.charuco_rows),
        cfg.charuco_square_mm / 1000.0,
        cfg.charuco_marker_mm / 1000.0,
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board)
    charuco_corners, charuco_ids, _, marker_ids = detector.detectBoard(board_img)
    expected_corners = (cfg.charuco_cols - 1) * (cfg.charuco_rows - 1)
    assert marker_ids is not None and len(marker_ids) == 17
    assert charuco_corners is not None and charuco_ids is not None
    assert len(charuco_ids) == expected_corners


def test_generate_tag_sheet_pdf_creates_two_page_letter_pdf(tmp_path: Path) -> None:
    """Output PDF must exist, start with PDF header, and contain two Letter-size pages."""
    out_pdf = tmp_path / "apriltags.pdf"
    result = generate_tag_sheet_pdf(out_pdf, TagSheetConfig())
    assert result == out_pdf
    raw = out_pdf.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert raw.count(b"/Type /Page ") == 2
    assert raw.count(b"/MediaBox [ 0 0 612 792 ]") == 2
