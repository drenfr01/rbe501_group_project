"""Future physical-camera adapter; importing it never opens hardware."""

import time
from dataclasses import dataclass

import cv2
import numpy as np

from rbe_501_so101.perception.calibration import Calibration
from rbe_501_so101.perception.camera import CameraFrame


@dataclass(frozen=True)
class RawFrame:
    """Uncalibrated RGB pixels; no invented intrinsics or metric pose."""

    image: np.ndarray
    timestamp_s: float


@dataclass(frozen=True)
class CameraDevice:
    """Best-effort working index and reported properties; not a stable USB identity."""

    index: int
    width: int
    height: int
    reported_fps: float


def valid_bgr(image) -> bool:
    """OpenCV color capture must provide a nonempty uint8 three-channel image."""
    return isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3 and image.size > 0


def enumerate_cameras(limit: int = 6, backend: int = cv2.CAP_ANY) -> list[CameraDevice]:
    """Probe a bounded index range explicitly and release each handle, even after failed reads."""
    if not 1 <= limit <= 16:
        raise ValueError("Camera probe limit must be between 1 and 16")
    result = []
    for index in range(limit):
        capture = cv2.VideoCapture(index, backend)
        try:
            if not capture.isOpened():
                continue
            ok, image = capture.read()
            if ok and valid_bgr(image):
                result.append(CameraDevice(index, image.shape[1], image.shape[0], float(capture.get(cv2.CAP_PROP_FPS))))
        finally:
            capture.release()
    return result


class UsbCamera:
    """Explicitly opened OpenCV capture with measured intrinsics and RGB output."""

    def __init__(self, device: int, calibration: Calibration | None = None, fps: float = 30.,
                 *, width: int = 1920, height: int = 1080, backend: int = cv2.CAP_ANY,
                 focus: int | None = None, fourcc: str | None = None,
                 exposure: int | None = None) -> None:
        """Open only on explicit construction, and validate actual frame dimensions later."""
        self.calibration = calibration
        if not np.all(np.isfinite([width, height, fps])) or min(width, height, fps) <= 0:
            raise ValueError("Camera dimensions and frame rate must be positive")
        self.width, self.height = (width, height) if calibration is None else (calibration.width, calibration.height)
        self.capture_device = cv2.VideoCapture(device, backend)
        if not self.capture_device.isOpened():
            self.capture_device.release()
            raise OSError(f"Cannot open camera {device}; try --list-cameras, another --device or --backend, and close other camera apps")
        if fourcc is not None:
            self.capture_device.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.capture_device.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture_device.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capture_device.set(cv2.CAP_PROP_FPS, fps)
        if focus is not None:
            self.capture_device.set(cv2.CAP_PROP_AUTOFOCUS, 0)
            self.capture_device.set(cv2.CAP_PROP_FOCUS, focus)
        if exposure is not None:
            self.capture_device.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            self.capture_device.set(cv2.CAP_PROP_EXPOSURE, exposure)

    def read_camera_settings(self) -> dict[str, float | int | str]:
        """Read back actual V4L2 camera focus, exposure, white-balance, fps, and resolution."""
        dev = self.capture_device
        return {
            "focus": int(round(float(dev.get(cv2.CAP_PROP_FOCUS)))),
            "auto_focus": int(round(float(dev.get(cv2.CAP_PROP_AUTOFOCUS)))),
            "exposure": float(dev.get(cv2.CAP_PROP_EXPOSURE)),
            "auto_exposure": int(round(float(dev.get(cv2.CAP_PROP_AUTO_EXPOSURE)))),
            "wb_temperature": float(dev.get(cv2.CAP_PROP_WB_TEMPERATURE)),
            "fps": float(dev.get(cv2.CAP_PROP_FPS)),
            "width": int(round(float(dev.get(cv2.CAP_PROP_FRAME_WIDTH)))),
            "height": int(round(float(dev.get(cv2.CAP_PROP_FRAME_HEIGHT)))),
        }

    def read_rgb(self) -> RawFrame:
        """Timestamp host receipt, not exposure; inspect actual shape before physical calibration."""
        ok, bgr = self.capture_device.read()
        timestamp = time.monotonic()
        if not ok or not valid_bgr(bgr):
            raise OSError("Invalid camera frame: capture failed or image is empty/not uint8 BGR")
        return RawFrame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), timestamp)

    def capture(self) -> CameraFrame:
        """Require real calibration and its exact resolution before metric estimation."""
        if self.calibration is None:
            raise ValueError("Metric camera capture requires a measured calibration file; raw preview remains available")
        raw = self.read_rgb()
        if (raw.image.shape[1], raw.image.shape[0]) != (self.calibration.width, self.calibration.height):
            raise ValueError("Camera resolution differs from calibrated resolution")
        return CameraFrame(raw.image, raw.timestamp_s,
                           self.calibration.intrinsic.copy(), self.calibration.distortion.copy())

    def close(self) -> None:
        """Release USB capture independently of detector/controller state."""
        self.capture_device.release()
