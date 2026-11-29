"""No hardware required: camera acquisition/configuration must fail explicitly and release devices."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from rbe_501_so101.perception.calibration import Calibration
from rbe_501_so101.perception.usb_camera import UsbCamera, enumerate_cameras
from rbe_501_so101.perception.physical_setup import PhysicalSetup


class FakeCapture:
    """Controllable OpenCV capture with no access to an actual camera."""

    def __init__(self, opened=True, image=None):
        """Store sample pixels and all negotiated camera requests."""
        self.opened, self.image = opened, image
        self.released, self.settings = False, {}

    def isOpened(self):
        """Report the mocked device availability."""
        return self.opened

    def set(self, key, value):
        """Record requested capture properties."""
        self.settings[key] = value
        return True

    def get(self, key):
        """Return an example reported property."""
        return self.settings.get(key, 30.)

    def read(self):
        """Return a controlled BGR frame or a failed read."""
        return self.image is not None, self.image

    def release(self):
        """Record deterministic device cleanup."""
        self.released = True


def calibration():
    """Small valid intrinsic calibration used only in mock tests."""
    return Calibration(4, 3, np.array([[5., 0, 2], [0, 5, 1.5], [0, 0, 1]]), np.zeros(5), "fake", .1)


def test_usb_rgb_conversion_and_camera_settings(monkeypatch):
    """The physical source returns the same calibrated RGB contract as MuJoCo."""
    bgr = np.zeros((3, 4, 3), np.uint8)
    bgr[0, 0] = [3, 5, 7]
    capture = FakeCapture(image=bgr)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: capture)
    camera = UsbCamera(2, calibration(), fps=20.)
    try:
        frame = camera.capture()
        np.testing.assert_array_equal(frame.image[0, 0], [7, 5, 3])
        assert frame.resolution == (4, 3)
        assert capture.settings[cv2.CAP_PROP_FPS] == 20.
    finally:
        camera.close()
    assert capture.released


@pytest.mark.parametrize("image", [None, np.zeros((0, 4, 3), np.uint8), np.zeros((3, 4), np.uint8)])
def test_invalid_frames_fail_clearly(monkeypatch, image):
    """No empty or grayscale image reaches pose estimation."""
    capture = FakeCapture(image=image)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: capture)
    camera = UsbCamera(0, calibration())
    try:
        with pytest.raises(OSError, match="frame"):
            camera.capture()
    finally:
        camera.close()


def test_uncalibrated_feed_never_invents_intrinsics(monkeypatch):
    """Raw capture is usable before calibration, but metric poses are unavailable."""
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: FakeCapture(image=np.zeros((3, 4, 3), np.uint8)))
    camera = UsbCamera(0, width=4, height=3)
    try:
        assert camera.read_rgb().image.shape == (3, 4, 3)
        with pytest.raises(ValueError, match="calibration"):
            camera.capture()
    finally:
        camera.close()


def test_discovery_and_failed_open_release_devices(monkeypatch):
    """Probing is bounded, opt-in and does not leave an index locked."""
    captures = []
    def make(index, *args):
        """Only camera index one exists in this synthetic setup."""
        result = FakeCapture(index == 1, np.zeros((3, 4, 3), np.uint8) if index == 1 else None)
        captures.append(result)
        return result
    monkeypatch.setattr(cv2, "VideoCapture", make)
    assert [d.index for d in enumerate_cameras(3)] == [1]
    assert all(c.released for c in captures)
    with pytest.raises(OSError, match="camera"):
        UsbCamera(0, calibration())
    assert captures[-1].released


def test_physical_template_cannot_be_used_as_measured_setup():
    """No simulator anchor coordinates or placeholder intrinsics become physical calibration."""
    from pathlib import Path
    with pytest.raises(ValueError, match="MEASURED"):
        PhysicalSetup.load(Path("configs/vision/physical_setup.template.json"))
