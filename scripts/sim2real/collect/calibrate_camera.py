"""Lock C920s manual focus and run interactive ChArUco intrinsic camera calibration."""

import argparse
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

from rbe_501_so101.perception.calibration import (
    DEFAULT_CALIBRATION_PATH,
    CameraCalibrationRepository,
    CharucoCalibrator,
    OpenCVFrameSource,
    is_diverse_detection,
    measure_sharpness,
)
from rbe_501_so101.perception.tag_sheet import TagSheetConfig
from rbe_501_so101.perception.types import CameraStreamConfig, CharucoDetection

FOCUS_SWEEP_VALUES = tuple(range(0, 85, 5))
PREVIEW_WIDTH = 960
PREVIEW_HEIGHT = 540
MIN_AUTO_CORNERS = 16
MIN_SHIFT_PX = 55.0
AUTO_COOLDOWN_S = 1.2


@dataclass
class CaptureState:
    """Mutable session state shared between the live preview loop and key handlers."""

    detections: list[CharucoDetection]
    target_frames: int
    auto_capture: bool = True
    last_capture_t: float = 0.0
    flash_until_t: float = 0.0
    done: bool = False
    aborted: bool = False
    manual_request: bool = False


def parse_args() -> argparse.Namespace:
    """Parse CLI options for focus sweep or ChArUco intrinsic calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="/dev/video0", help="V4L2 video device path")
    parser.add_argument("--sweep-focus", action="store_true", help="Sweep manual focus 0..80 and report sharpest value")
    parser.add_argument("--intrinsics", action="store_true", help="Run ChArUco intrinsic calibration")
    parser.add_argument("--focus", type=int, default=None, help="Manual focus value (disables autofocus)")
    parser.add_argument("--exposure", type=int, default=None, help="Optional manual exposure value")
    parser.add_argument("--target-frames", type=int, default=25, help="Number of diverse ChArUco views to capture")
    parser.add_argument("--out", type=Path, default=DEFAULT_CALIBRATION_PATH, help="Output calibration JSON path")
    parser.add_argument("--device-name", default="Logitech C920s", help="Camera label stored in calibration JSON")
    parser.add_argument("--headless", action="store_true", help="Run auto-capture in terminal without GUI window")
    parser.add_argument("--no-auto", action="store_true", help="Disable auto-capture; use SPACE manually")
    return parser.parse_args()


def run_focus_sweep(device: str) -> int:
    """Sweep manual focus steps on the camera, print sharpness scores, and save best snapshot."""
    cfg = CameraStreamConfig(device=device)
    best_focus, best_score, best_frame = 0, -1.0, None
    with OpenCVFrameSource(cfg) as cam:
        for focus in FOCUS_SWEEP_VALUES:
            cam.set_focus(focus, settle_frames=10)
            frame = cam.read()
            h, w = frame.shape[:2]
            roi = frame[int(h * 0.2):int(h * 0.9), int(w * 0.15):int(w * 0.85)]
            score = measure_sharpness(roi)
            print(f"focus={focus:3d}  sharpness={score:7.1f}", flush=True)
            if score > best_score:
                best_focus, best_score, best_frame = focus, score, frame
    if best_frame is not None:
        cv2.imwrite("/tmp/best_focus.jpg", best_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"\nRecommended locked focus: --focus {best_focus} (sharpness={best_score:.1f}, saved /tmp/best_focus.jpg)")
    return best_focus


def _annotate_frame(frame: np.ndarray, det: CharucoDetection | None, state: CaptureState, now: float) -> np.ndarray:
    """Draw detected ChArUco corners, progress banner, and capture flash onto a preview frame."""
    vis = frame.copy()
    if det is not None:
        cv2.aruco.drawDetectedCornersCharuco(vis, det.corners, det.ids, (0, 255, 0))
    corners_n = 0 if det is None else det.num_corners
    mode = "AUTO" if state.auto_capture else "MANUAL"
    banner = f"Captured: {len(state.detections)}/{state.target_frames} | Corners: {corners_n} | Mode: {mode} | [SPACE] snap [A] auto [C] solve [Q] quit"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 56), (20, 20, 20), -1)
    cv2.putText(vis, banner, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    if now < state.flash_until_t:
        cv2.rectangle(vis, (8, 8), (vis.shape[1] - 8, vis.shape[0] - 8), (0, 255, 0), 12)
    return cv2.resize(vis, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA)


def _maybe_accept(det: CharucoDetection | None, state: CaptureState, now: float) -> bool:
    """Record a ChArUco detection on manual trigger or when diverse auto-capture triggers."""
    if det is None:
        state.manual_request = False
        return False
    if state.manual_request:
        state.manual_request = False
        return _record(det, state, now)
    ready_auto = (
        state.auto_capture
        and det.num_corners >= MIN_AUTO_CORNERS
        and (now - state.last_capture_t) >= AUTO_COOLDOWN_S
        and is_diverse_detection(state.detections, det, min_shift_px=MIN_SHIFT_PX)
    )
    return _record(det, state, now) if ready_auto else False


def _record(det: CharucoDetection, state: CaptureState, now: float) -> bool:
    """Append an accepted view and finish automatically once target_frames is reached."""
    state.detections.append(det)
    state.last_capture_t = now
    state.flash_until_t = now + 0.25
    print(f"Captured view {len(state.detections)}/{state.target_frames} ({det.num_corners} corners)", flush=True)
    if len(state.detections) >= state.target_frames:
        state.done = True
    return True


def _collect_gui(cam: OpenCVFrameSource, calibrator: CharucoCalibrator, state: CaptureState) -> None:
    """Run live Tkinter preview with green ChArUco corner overlay and keyboard controls."""
    root = tk.Tk()
    root.title("SO-101 ChArUco Camera Calibration")
    panel = tk.Label(root)
    panel.pack()

    def on_key(event: tk.Event) -> None:
        key = (event.keysym or "").lower()
        if key == "space":
            state.manual_request = True
        elif key == "a":
            state.auto_capture = not state.auto_capture
        elif key == "c":
            state.done = True
        elif key in ("q", "escape"):
            state.aborted = True
            state.done = True

    def tick() -> None:
        if state.done:
            root.destroy()
            return
        frame = cam.read()
        det = calibrator.detect(frame)
        now = time.monotonic()
        _maybe_accept(det, state, now)
        preview_rgb = cv2.cvtColor(_annotate_frame(frame, det, state, now), cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(preview_rgb))
        panel.configure(image=photo)
        panel.image = photo  # type: ignore[attr-defined]
        root.after(15, tick)

    root.bind("<Key>", on_key)
    root.protocol("WM_DELETE_WINDOW", lambda: (setattr(state, "aborted", True), setattr(state, "done", True)))
    root.after(10, tick)
    root.mainloop()


def _collect_headless(cam: OpenCVFrameSource, calibrator: CharucoCalibrator, state: CaptureState) -> None:
    """Auto-capture diverse ChArUco views from the terminal without opening a GUI window."""
    print("Move the ChArUco board smoothly across all corners and tilt angles (Ctrl+C to stop)...", flush=True)
    while not state.done:
        frame = cam.read()
        det = calibrator.detect(frame)
        _maybe_accept(det, state, time.monotonic())


def run_intrinsics(args: argparse.Namespace) -> None:
    """Capture diverse ChArUco views, solve intrinsics, and save camera_calibration.json."""
    if args.focus is None:
        print("Warning: --focus not provided; autofocus will stay enabled. Run --sweep-focus first to lock focus.")
    stream_cfg = CameraStreamConfig(device=args.device, focus=args.focus, exposure=args.exposure)
    calibrator = CharucoCalibrator(TagSheetConfig())
    state = CaptureState(detections=[], target_frames=args.target_frames, auto_capture=not args.no_auto)
    with OpenCVFrameSource(stream_cfg) as cam:
        if args.headless:
            _collect_headless(cam, calibrator, state)
        else:
            _collect_gui(cam, calibrator, state)
    if state.aborted or not state.detections:
        print("Calibration cancelled; nothing saved.")
        return
    result = calibrator.calibrate(
        state.detections,
        (stream_cfg.width, stream_cfg.height),
        focus=args.focus,
        exposure=args.exposure,
        device_name=args.device_name,
    )
    saved = CameraCalibrationRepository(args.out).save_intrinsics(result.intrinsics)
    k = result.intrinsics.k_matrix()
    print(f"\nSaved camera intrinsics to {saved}")
    print(f"Frames: {result.intrinsics.num_frames} | Reprojection RMSE: {result.intrinsics.reprojection_rmse_px:.3f} px (max frame: {max(result.per_frame_rmse_px):.3f} px)")
    print(f"fx={k[0,0]:.2f}, fy={k[1,1]:.2f}, cx={k[0,2]:.2f}, cy={k[1,2]:.2f}")
    print(f"dist={[round(v, 5) for v in result.intrinsics.dist_coeffs]}")


def main() -> None:
    """Dispatch focus sweep or intrinsic calibration."""
    args = parse_args()
    if args.sweep_focus:
        run_focus_sweep(args.device)
    if args.intrinsics:
        run_intrinsics(args)
    if not args.sweep_focus and not args.intrinsics:
        raise SystemExit("Specify --sweep-focus and/or --intrinsics")


if __name__ == "__main__":
    main()
