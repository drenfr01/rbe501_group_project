"""Generate a printable 1:1 US-Letter PDF with AprilTag 36h11 markers and a ChArUco board."""

import argparse
from pathlib import Path

from rbe_501_so101.perception.tag_sheet import TagSheetConfig, generate_tag_sheet_pdf

DEFAULT_OUT = Path("data/calibration/apriltag_36h11_letter.pdf")


def parse_args() -> argparse.Namespace:
    """Parse output PDF path for the printable tag sheet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Destination PDF path")
    return parser.parse_args()


def main() -> None:
    """Generate the printable 2-page PDF and print verification guidance."""
    args = parse_args()
    cfg = TagSheetConfig()
    out_pdf = generate_tag_sheet_pdf(args.out, cfg)
    print(f"Wrote 2-page 1:1 US-Letter PDF to {out_pdf}")
    print(
        f"Verify with a ruler after printing at 100% scale: "
        f"scale bar = {cfg.scale_bar_mm:.0f} mm, "
        f"table anchor IDs {list(cfg.anchor_ids)} + destination ID {cfg.destination_tag_id} black square = {cfg.anchor_tag_mm:.0f} mm, "
        f"cube IDs {list(cfg.cube_tag_ids)} + gripper ID {cfg.gripper_tag_id} black square = {cfg.cube_tag_mm:.0f} mm, "
        f"ChArUco square = {cfg.charuco_square_mm:.0f} mm."
    )


if __name__ == "__main__":
    main()
