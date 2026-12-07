"""Consolidated camera focus lock and ChArUco intrinsic calibration CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from rbe_501_so101.core.config import DEFAULT_CAMERA_CALIBRATION_FILE, resolve_project_path


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for live focus sweep, live ChArUco capture, or offline image calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/video0", help="V4L2 video device path")
    parser.add_argument("--sweep-focus", action="store_true", help="Sweep manual focus 0..80 and report sharpest value")
    parser.add_argument("--intrinsics", action="store_true", help="Run live ChArUco intrinsic calibration")
    parser.add_argument("--images", type=Path, default=None, help="Offline folder of saved ChArUco images to calibrate")
    parser.add_argument("--focus", type=int, default=None, help="Manual focus value (disables autofocus)")
    parser.add_argument("--exposure", type=int, default=None, help="Optional manual exposure value")
    parser.add_argument("--target-frames", type=int, default=25, help="Number of diverse ChArUco views to capture")
    parser.add_argument(
        "--out",
        type=Path,
        default=resolve_project_path(DEFAULT_CAMERA_CALIBRATION_FILE),
        help="Output camera calibration JSON path",
    )
    parser.add_argument("--device-name", default="Logitech C920s", help="Camera label stored in calibration JSON")
    parser.add_argument("--headless", action="store_true", help="Run auto-capture in terminal without GUI window")
    parser.add_argument("--no-auto", action="store_true", help="Disable auto-capture; use SPACE manually")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for camera calibration."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Dispatch focus sweep, live ChArUco calibration, or offline image calibration."""
    args = parse_args(argv)
    if args.images is not None:
        from rbe_501_so101.perception.calibration import BoardConfig, CalibrationRepository, calibrate_images

        paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        calibration, metadata = calibrate_images(paths, BoardConfig(), args.device_name)
        CalibrationRepository(args.out).save(calibration, metadata)
        print(f"Accepted {len(metadata['accepted_images'])} views; RMS reprojection {calibration.rms_px:.3f}px")
        return

    from scripts.sim2real.collect import calibrate_camera as legacy_cam

    if args.sweep_focus:
        legacy_cam.run_focus_sweep(args.device)
    if args.intrinsics:
        legacy_cam.run_intrinsics(args)
    if not args.sweep_focus and not args.intrinsics:
        raise SystemExit("Specify --sweep-focus, --intrinsics, or --images <dir>")


if __name__ == "__main__":
    main()
