"""Preview and verify the proposed board, then calibrate from saved physical images."""

import argparse
import json
from pathlib import Path

import cv2

from rbe_501_so101.perception.calibration import BoardConfig, CalibrationRepository, calibrate_images


def run(args) -> None:
    """Require explicit printed-board confirmation before producing physical intrinsics."""
    if not 0 < args.marker_m < args.square_m:
        raise ValueError("Measured board dimensions must satisfy 0 < marker length < square length")
    cfg = BoardConfig(square_m=args.square_m, marker_m=args.marker_m,
                      legacy_pattern=args.legacy, marker_ids=tuple(args.ids))
    board = cfg.board()
    if args.preview:
        if args.preview.exists():
            raise FileExistsError(args.preview)
        cv2.imwrite(str(args.preview), board.generateImage((1400, 1000), marginSize=40))
        print("Compare this ID map, pattern orientation and measured sizes against the physical print.")
        print(json.dumps({"ids": board.getIds().tolist(), "legacy": args.legacy, "squares": [7, 5]}))
        return
    if not args.confirm_board_match or args.images is None or args.out is None:
        raise ValueError("Provide --images, --out and --confirm-board-match after inspecting the actual board")
    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    calibration, metadata = calibrate_images(paths, cfg, args.camera_model)
    CalibrationRepository(args.out).save(calibration, metadata)
    print(f"Accepted {len(metadata['accepted_images'])} views; RMS reprojection {calibration.rms_px:.3f}px")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview", type=Path)
    cli.add_argument("--images", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--camera-model", default="UNRECORDED")
    cli.add_argument("--legacy", action="store_true")
    cli.add_argument("--square-m", type=float, default=.025, help="Actual measured square length in meters")
    cli.add_argument("--marker-m", type=float, default=.018, help="Actual measured black marker length in meters")
    cli.add_argument("--ids", nargs=17, type=int, default=list(range(17)))
    cli.add_argument("--confirm-board-match", action="store_true")
    try:
        run(cli.parse_args())
    except (OSError, ValueError, cv2.error) as error:
        cli.exit(2, f"Calibration error: {error}\n")
