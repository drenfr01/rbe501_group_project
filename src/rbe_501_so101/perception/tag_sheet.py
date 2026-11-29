"""Generate exact 1:1 physical-scale AprilTag 36h11 and ChArUco PDF sheets."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

MM_PER_INCH = 25.4
LETTER_WIDTH_MM = 8.5 * MM_PER_INCH
LETTER_HEIGHT_MM = 11.0 * MM_PER_INCH


@dataclass(frozen=True)
class TagSheetConfig:
    """Physical dimensions (mm) and tag IDs for printable calibration sheets."""

    dictionary_id: int = cv2.aruco.DICT_APRILTAG_36h11
    page_width_mm: float = LETTER_WIDTH_MM
    page_height_mm: float = LETTER_HEIGHT_MM
    anchor_id: int = 0
    anchor_tag_mm: float = 50.0
    anchor_cut_mm: float = 64.0
    cube_tag_ids: tuple[int, ...] = (1, 2, 3, 4, 5)
    gripper_tag_id: int = 10
    cube_tag_mm: float = 20.0
    cube_cut_mm: float = 25.0
    scale_bar_mm: float = 100.0
    charuco_cols: int = 7
    charuco_rows: int = 5
    charuco_square_mm: float = 25.0
    charuco_marker_mm: float = 18.0
    marker_render_px: int = 320
    charuco_pixels_per_mm: int = 12
    pdf_dpi: int = 300

    def __post_init__(self) -> None:
        """Validate that tags leave a positive white quiet zone inside guides/squares."""
        if self.anchor_tag_mm <= 0 or self.anchor_tag_mm >= self.anchor_cut_mm:
            raise ValueError("anchor_tag_mm must be positive and smaller than anchor_cut_mm")
        if self.cube_tag_mm <= 0 or self.cube_tag_mm >= self.cube_cut_mm:
            raise ValueError("cube_tag_mm must be positive and smaller than cube_cut_mm")
        if self.charuco_marker_mm <= 0 or self.charuco_marker_mm >= self.charuco_square_mm:
            raise ValueError("charuco_marker_mm must be positive and smaller than charuco_square_mm")


def render_marker(tag_id: int, side_px: int, dictionary_id: int = cv2.aruco.DICT_APRILTAG_36h11) -> np.ndarray:
    """Render one binary AprilTag image whose outer edges are the black tag border."""
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    return cv2.aruco.generateImageMarker(dictionary, tag_id, side_px)


def render_charuco_board(cfg: TagSheetConfig, pixels_per_mm: int | None = None) -> np.ndarray:
    """Render the exact ChArUco calibration board at integer pixels per millimeter."""
    ppm = cfg.charuco_pixels_per_mm if pixels_per_mm is None else pixels_per_mm
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.dictionary_id)
    board = cv2.aruco.CharucoBoard(
        (cfg.charuco_cols, cfg.charuco_rows),
        cfg.charuco_square_mm / 1000.0,
        cfg.charuco_marker_mm / 1000.0,
        dictionary,
    )
    width_px = int(round(cfg.charuco_cols * cfg.charuco_square_mm * ppm))
    height_px = int(round(cfg.charuco_rows * cfg.charuco_square_mm * ppm))
    return board.generateImage((width_px, height_px), marginSize=0, borderBits=1)


def _new_mm_page(cfg: TagSheetConfig) -> tuple[Figure, Axes]:
    """Create a full-bleed figure whose axes coordinates are exact physical millimeters."""
    fig = plt.figure(figsize=(cfg.page_width_mm / MM_PER_INCH, cfg.page_height_mm / MM_PER_INCH), dpi=cfg.pdf_dpi)
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, cfg.page_width_mm)
    ax.set_ylim(0.0, cfg.page_height_mm)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _draw_scale_bar(ax: Axes, x_mm: float, y_mm: float, length_mm: float) -> None:
    """Draw a 100 mm ruler verification bar with 10 mm tick marks."""
    ax.plot([x_mm, x_mm + length_mm], [y_mm, y_mm], color="black", linewidth=1.2)
    for tick in range(0, int(round(length_mm)) + 1, 10):
        height = 4.0 if tick % 50 == 0 else 2.2
        ax.plot([x_mm + tick, x_mm + tick], [y_mm, y_mm + height], color="black", linewidth=0.9)
    ax.text(x_mm, y_mm - 4.0, "0 mm", fontsize=8, ha="left", va="top")
    ax.text(x_mm + length_mm / 2, y_mm - 4.0, f"{length_mm / 2:.0f} mm", fontsize=8, ha="center", va="top")
    ax.text(x_mm + length_mm, y_mm - 4.0, f"{length_mm:.0f} mm (verify with ruler)", fontsize=8, ha="right", va="top")


def _draw_tag_tile(
    ax: Axes,
    tag_id: int,
    x_cut_mm: float,
    y_cut_mm: float,
    tag_mm: float,
    cut_mm: float,
    label: str,
    cfg: TagSheetConfig,
) -> None:
    """Place one AprilTag centered inside a dashed cut guide with a label below."""
    margin_mm = (cut_mm - tag_mm) / 2.0
    x0, y0 = x_cut_mm + margin_mm, y_cut_mm + margin_mm
    marker = render_marker(tag_id, cfg.marker_render_px, cfg.dictionary_id)
    ax.imshow(marker, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=(x0, x0 + tag_mm, y0, y0 + tag_mm))
    guide = Rectangle((x_cut_mm, y_cut_mm), cut_mm, cut_mm, fill=False, edgecolor="#888888", linestyle="--", linewidth=0.6)
    ax.add_patch(guide)
    ax.text(x_cut_mm + cut_mm / 2, y_cut_mm - 2.5, label, fontsize=7.5, ha="center", va="top")


def _build_tags_page(cfg: TagSheetConfig) -> Figure:
    """Build Page 1: table anchor tags, cube/gripper tags, and ruler check bar."""
    fig, ax = _new_mm_page(cfg)
    ax.text(18.0, 265.0, "SO-101 AprilTag Sheet (DICT_APRILTAG_36h11)", fontsize=13, fontweight="bold")
    ax.text(18.0, 257.5, "PRINT AT 100% / ACTUAL SIZE (disable Fit-to-Page). Measure BLACK square outer edges.", fontsize=8.5)
    _draw_scale_bar(ax, 18.0, 240.0, cfg.scale_bar_mm)

    ax.text(18.0, 220.0, f"Table Anchor Tags — {cfg.anchor_tag_mm:.0f} mm black square (primary + spare)", fontsize=9.5, fontweight="bold")
    _draw_tag_tile(ax, cfg.anchor_id, 20.0, 150.0, cfg.anchor_tag_mm, cfg.anchor_cut_mm, "ID 0 — Table Anchor (50 mm)", cfg)
    _draw_tag_tile(ax, cfg.anchor_id, 108.0, 150.0, cfg.anchor_tag_mm, cfg.anchor_cut_mm, "ID 0 — Spare Anchor (50 mm)", cfg)

    ax.text(18.0, 130.0, f"Cube & Gripper Tags — {cfg.cube_tag_mm:.0f} mm black square, {cfg.cube_cut_mm:.0f} mm cut line (2 sets)", fontsize=9.5, fontweight="bold")
    small_specs = [(tid, f"ID {tid} (top)" if tid == cfg.cube_tag_ids[0] else f"ID {tid}") for tid in cfg.cube_tag_ids]
    small_specs.append((cfg.gripper_tag_id, f"ID {cfg.gripper_tag_id} (grip)"))
    pitch_mm = cfg.cube_cut_mm + 5.0
    for row_idx, y_cut in enumerate((96.0, 52.0)):
        for col_idx, (tid, name) in enumerate(small_specs):
            label = name if row_idx == 0 else f"{name} (spare)"
            _draw_tag_tile(ax, tid, 18.0 + col_idx * pitch_mm, y_cut, cfg.cube_tag_mm, cfg.cube_cut_mm, label, cfg)

    note = "Tip: Use matte paper. Keep the white border intact (cut on dashed line). Avoid shiny tape over black squares."
    ax.text(18.0, 26.0, note, fontsize=8, color="#333333")
    return fig


def _build_charuco_page(cfg: TagSheetConfig) -> Figure:
    """Build Page 2: ChArUco intrinsic calibration board and ruler check bar."""
    fig, ax = _new_mm_page(cfg)
    board_w = cfg.charuco_cols * cfg.charuco_square_mm
    board_h = cfg.charuco_rows * cfg.charuco_square_mm
    x0 = (cfg.page_width_mm - board_w) / 2.0
    y0 = 96.0
    ax.text(x0, 265.0, "SO-101 Camera Calibration Board (ChArUco)", fontsize=13, fontweight="bold")
    subtitle = (
        f"{cfg.charuco_cols}x{cfg.charuco_rows} squares ({cfg.charuco_square_mm:.0f} mm), "
        f"{cfg.charuco_marker_mm:.0f} mm DICT_APRILTAG_36h11 markers — Print at 100% / Actual Size"
    )
    ax.text(x0, 257.5, subtitle, fontsize=8.5)

    board_img = render_charuco_board(cfg)
    ax.imshow(board_img, cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=(x0, x0 + board_w, y0, y0 + board_h))
    border = Rectangle((x0 - 6.0, y0 - 6.0), board_w + 12.0, board_h + 12.0, fill=False, edgecolor="#888888", linestyle="--", linewidth=0.6)
    ax.add_patch(border)

    _draw_scale_bar(ax, x0, 62.0, cfg.scale_bar_mm)
    ax.text(x0, 34.0, "Mount completely flat on stiff cardboard or foamboard before taking 20-30 calibration images.", fontsize=8.5)
    return fig


def generate_tag_sheet_pdf(out_pdf: Path, cfg: TagSheetConfig = TagSheetConfig()) -> Path:
    """Write the 2-page 1:1 US-Letter PDF containing AprilTags and ChArUco board."""
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    tags_fig = _build_tags_page(cfg)
    charuco_fig = _build_charuco_page(cfg)
    try:
        with PdfPages(out_pdf) as pdf:
            pdf.savefig(tags_fig, dpi=cfg.pdf_dpi)
            pdf.savefig(charuco_fig, dpi=cfg.pdf_dpi)
    finally:
        plt.close(tags_fig)
        plt.close(charuco_fig)
    return out_pdf
