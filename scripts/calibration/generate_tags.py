"""Consolidated printable 1:1 US-Letter AprilTag 36h11 + ChArUco PDF generator CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from rbe_501_so101.perception.tag_sheet import TagSheetConfig, generate_tag_sheet_pdf

DEFAULT_OUT = Path("data/calibration/apriltag_36h11_letter.pdf")


def build_parser() -> argparse.ArgumentParser:
    """Parse output PDF destination path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Destination PDF path")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for tag sheet PDF generation."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Generate the printable 2-page calibration sheet PDF."""
    args = parse_args(argv)
    cfg = TagSheetConfig()
    out_pdf = generate_tag_sheet_pdf(args.out, cfg)
    print(f"Wrote 2-page 1:1 US-Letter PDF to {out_pdf}")


if __name__ == "__main__":
    main()
