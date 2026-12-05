"""Camera-only USB discovery, preview, calibration capture and stationary AprilTag localization.

This command never connects to, enables torque on, or commands a physical robot.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2
import numpy as np

from rbe_501_so101.perception.calibration import CalibrationRepository
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import TagDetector
from rbe_501_so101.perception.localization import LocalizationError
from rbe_501_so101.perception.physical_setup import PhysicalSetup
from rbe_501_so101.perception.planar import PlanarLocalizer
from rbe_501_so101.perception.usb_camera import UsbCamera, enumerate_cameras
from rbe_501_so101.perception.visualization import draw_cube_center, draw_tag, text_panel

BACKENDS = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "v4l2": cv2.CAP_V4L2}


def cli_parser() -> argparse.ArgumentParser:
    """Keep uncalibrated preview usable immediately after plugging in a camera."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--list-cameras", action="store_true")
    cli.add_argument("--probe-limit", type=int, default=6)
    cli.add_argument("--device", type=int, default=0)
    cli.add_argument("--backend", choices=BACKENDS, default="auto")
    cli.add_argument("--width", type=int)
    cli.add_argument("--height", type=int)
    cli.add_argument("--fps", type=float, default=30.)
    cli.add_argument("--focus", type=int, help="Optional manual focus (disables autofocus)")
    cli.add_argument("--fourcc", help="Optional V4L2/OpenCV fourcc codec, e.g. MJPG")
    files = cli.add_mutually_exclusive_group()
    files.add_argument("--calibration", type=Path)
    files.add_argument("--setup", type=Path)
    cli.add_argument("--anchor-fit", choices=("primary", "joint"), default="primary")
    cli.add_argument("--anchor-size-m", type=float, default=.050, help="Nominal until measured; used only without --setup")
    cli.add_argument("--cube-tag-size-m", type=float, default=.020)
    cli.add_argument("--destination-size-m", type=float, default=.050)
    cli.add_argument("--capture-dir", type=Path)
    cli.add_argument("--capture-every", type=float, default=0., help="Seconds between raw PNGs; zero means press S")
    cli.add_argument("--max-captures", type=int, default=30)
    cli.add_argument("--headless", action="store_true")
    cli.add_argument("--frames", type=int, default=0, help="Stop after N frames; zero means interactive until Q")
    cli.add_argument("--image", type=Path, help="Offline recorded-image check; no USB device opened")
    return cli


def load_configuration(args):
    """Fail on absent/invalid calibration before opening a camera."""
    setup = PhysicalSetup.load(args.setup, args.anchor_fit) if args.setup else None
    calibration = setup.calibration if setup else CalibrationRepository(args.calibration).load() if args.calibration else None
    if calibration and ((args.width and args.width != calibration.width) or (args.height and args.height != calibration.height)):
        raise ValueError("Requested dimensions differ from intrinsic calibration; use its exact resolution")
    sizes = setup.sizes if setup else {0: args.anchor_size_m, 6: args.anchor_size_m,
                                      1: args.cube_tag_size_m, 7: args.destination_size_m}
    if any(not np.isfinite(v) or v <= 0 for v in sizes.values()):
        raise ValueError("Tag black-square sizes must be positive meters")
    return setup, calibration, sizes


def overlay_rgb(image: np.ndarray, timestamp: float, calibration, setup, sizes: dict[int, float],
                detector: TagDetector) -> tuple[np.ndarray, dict]:
    """Use shared detector/localizer; preview-only mode never fabricates camera intrinsics."""
    output = image.copy()
    corners, ids, _ = detector.detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    tag_ids = [] if ids is None else [int(v) for v in ids.ravel()]
    lines = [f"USB/OFFLINE RGB: {image.shape[1]}x{image.shape[0]} | Tags: {tag_ids}", "CAMERA ONLY - no robot connection or motion"]
    result = {"tag_ids": tag_ids, "localized": False, "mode": "uncalibrated_preview",
              "receipt_timestamp_s": timestamp, "resolution": [image.shape[1], image.shape[0]]}
    if calibration is None:
        for tag_id, points in zip(tag_ids, corners):
            cv2.polylines(output, [points.astype(np.int32)], True, (0, 255, 0), 2)
            x, y = points.reshape(4, 2).min(axis=0).astype(int)
            text_panel(output, [f"Tag {tag_id}"], (x, y - 30), (0, 255, 0))
        lines.append("No intrinsics: metric tag poses and robot-base localization disabled")
    else:
        calibrated_overlay(output, image, timestamp, calibration, setup, sizes, detector, lines, result)
    text_panel(output, lines, (12, 12))
    return output, result


def calibrated_overlay(output, image, timestamp, calibration, setup, sizes, detector, lines, result) -> None:
    """Show camera-frame poses, and base-frame planar poses only with a measured survey."""
    if (image.shape[1], image.shape[0]) != (calibration.width, calibration.height):
        raise ValueError("Image resolution differs from intrinsic calibration")
    frame = CameraFrame(image, timestamp, calibration.intrinsic, calibration.distortion)
    detections = detector.detect(frame, sizes)
    result["mode"] = "camera_frame_tag_poses"
    result["tag_poses_camera_m"] = {str(d.tag_id): {"translation_m": d.camera_from_tag.position.tolist(),
        "rotation_matrix": d.camera_from_tag.matrix[:3, :3].tolist(), "reprojection_px": d.reprojection_px} for d in detections}
    for detection in detections:
        draw_tag(output, frame, detection, sizes[detection.tag_id])
        p = detection.camera_from_tag.position
        lines.append(f"Tag {detection.tag_id} camera XYZ (m): {p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}")
    if setup is None:
        lines.append("No surveyed setup: robot-base localization disabled; verify tag sizes")
        return
    required = {0, 1, 7} | ({6} if setup.plane.anchor_mode == "joint" else set())
    selected = detections if setup.plane.anchor_mode == "joint" else [d for d in detections if d.tag_id != 6]
    try:
        if not required <= {d.tag_id for d in selected}:
            raise LocalizationError(f"Missing essential tags: {sorted(required - {d.tag_id for d in selected})}")
        estimate = PlanarLocalizer(setup.localization, setup.plane).estimate_frame(frame, selected)
        draw_cube_center(output, frame, estimate)
        for label, pose in (("Cube", estimate.base_from_cube), ("Destination", estimate.base_from_destination)):
            result[label.lower() + "_base_m"] = pose.position.tolist()
            lines.append(f"{label} BASE XYZ (m): {pose.position.round(4)} | yaw {np.rad2deg(pose.yaw):+.2f} deg")
        result.update(localized=True, mode="physical_stationary_planar_validation")
        result["base_from_camera_4x4"] = estimate.base_from_camera.matrix.tolist()
        result["cube_yaw_rad"] = estimate.base_from_cube.yaw
        result["anchor_ids_used"] = list(estimate.anchor_ids)
    except LocalizationError as error:
        result["rejection"] = str(error)
        lines.append("LOCALIZATION REJECTED: " + str(error))


def save_capture(folder: Path, image: np.ndarray) -> Path:
    """Save raw RGB as lossless PNG, never annotated pixels and never overwrite."""
    folder.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError("Cannot encode calibration image")
    path = folder / f"frame_{time.time_ns()}.png"
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())
    return path


def offline(args, setup, calibration, sizes, detector) -> None:
    """Exercise the same image pipeline using a recorded frame without opening USB."""
    bgr = cv2.imread(str(args.image))
    if bgr is None:
        raise ValueError(f"Cannot read image {args.image}")
    output, result = overlay_rgb(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), time.monotonic(), calibration, setup, sizes, detector)
    print(json.dumps(result, indent=2))
    if not args.headless:
        cv2.imshow("SO101 physical camera - offline", cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def live(args, setup, calibration, sizes, detector) -> None:
    """Open only a camera; Q/Escape stops, S saves a raw calibration frame."""
    fps = setup.fps if setup else args.fps
    camera = UsbCamera(args.device, calibration, fps, width=args.width or 1920, height=args.height or 1080,
                       backend=BACKENDS[args.backend], focus=args.focus, fourcc=args.fourcc)
    if args.focus is not None:
        for _ in range(12):
            camera.read_rgb()
    count = saved = 0
    previous_receipt = None
    next_save = time.monotonic()
    try:
        while not args.frames or count < args.frames:
            start = time.monotonic()
            frame = camera.capture() if calibration else camera.read_rgb()
            output, result = overlay_rgb(frame.image, frame.timestamp_s, calibration, setup, sizes, detector)
            if previous_receipt is not None:
                interval = frame.timestamp_s - previous_receipt
                delivery = 1 / max(interval, 1e-9)
                result["host_delivery_hz"] = delivery
                text_panel(output, [f"Target: {fps:g} FPS | Host delivery + processing: {delivery:.1f} Hz (not exposure timing)"],
                           (12, output.shape[0] - 42))
            previous_receipt = frame.timestamp_s
            key = -1
            if not args.headless:
                cv2.imshow("SO101 camera ONLY - Q quit / S save raw", cv2.cvtColor(output, cv2.COLOR_RGB2BGR))
                key = cv2.waitKey(1) & 0xff
            if count == 0 or args.headless:
                print(json.dumps(result))
            if key in (ord("q"), 27):
                break
            if args.capture_dir and (key == ord("s") or (args.capture_every > 0 and start >= next_save)):
                print("Saved", save_capture(args.capture_dir, frame.image))
                saved += 1
                next_save = start + args.capture_every
            count += 1
            if saved >= args.max_captures:
                break
            time.sleep(max(0., 1 / fps - (time.monotonic() - start)))
    finally:
        camera.close()
        if not args.headless:
            cv2.destroyAllWindows()


def run(args) -> None:
    """Validate options without connecting a robot, even when setup/calibration is invalid."""
    if args.list_cameras:
        devices = enumerate_cameras(args.probe_limit, BACKENDS[args.backend])
        print(json.dumps([asdict(d) for d in devices], indent=2))
        if not devices:
            print("No working cameras found in probe range; check cable, privacy permission and other camera applications")
        return
    if args.headless and not args.image and args.frames < 1:
        raise ValueError("Headless USB capture requires --frames N to bound the run")
    if args.capture_every < 0 or args.max_captures < 1 or args.frames < 0:
        raise ValueError("Capture interval/frame count must be nonnegative; max captures must be positive")
    setup, calibration, sizes = load_configuration(args)
    detector = TagDetector()
    if args.image:
        offline(args, setup, calibration, sizes, detector)
    else:
        live(args, setup, calibration, sizes, detector)


if __name__ == "__main__":
    cli = cli_parser()
    try:
        run(cli.parse_args())
    except (OSError, ValueError, KeyError, cv2.error) as error:
        cli.exit(2, f"Camera preparation error: {error}\n")
    except KeyboardInterrupt:
        pass
