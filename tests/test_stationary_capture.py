"""TDD tests for multi-frame stationary AprilTag localization aggregation and spread rejection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationError, SceneEstimate
from rbe_501_so101.perception.stationary_capture import (
    EstimateSource,
    StationaryCaptureConfig,
    StationarySceneCapturer,
    circular_mean_rad,
    save_annotated_capture,
)


class _SequenceSource:
    """Deterministic `EstimateSource` yielding pre-canned `SceneEstimate` frames."""

    def __init__(self, estimates: list[SceneEstimate | Exception]) -> None:
        self._items = list(estimates)
        self._idx = 0

    def capture_estimate(self) -> SceneEstimate:
        item = self._items[self._idx]
        self._idx += 1
        if isinstance(item, Exception):
            raise item
        return item


def _make_estimate(
    cube_xy: tuple[float, float],
    cube_yaw: float,
    dest_xy: tuple[float, float] = (0.20, 0.08),
    anchors: tuple[int, ...] = (0, 6),
    timestamp_s: float = 1.0,
) -> SceneEstimate:
    """Create a synthetic `SceneEstimate` in `robot_mount` coordinates."""
    cube = Pose.euler_z(cube_yaw, [cube_xy[0], cube_xy[1], 0.01761])
    dest = Pose.euler_z(0.0, [dest_xy[0], dest_xy[1], 0.01761])
    cam = Pose.euler_z(0.0, [0.34, -0.41, 0.35])
    return SceneEstimate(cube, dest, cam, (1,), anchors, timestamp_s)


def test_circular_mean_handles_pi_wraparound() -> None:
    """Angles straddling +-pi average near pi, never near 0."""
    angles = [math.radians(179.5), math.radians(-179.5), math.radians(179.8)]
    mean = circular_mean_rad(angles)
    assert abs(abs(mean) - math.pi) < math.radians(0.5)


def test_stationary_capturer_aggregates_median_xy_and_circular_yaw() -> None:
    """Median XY and circular mean yaw reject a tiny outlier while passing spread checks."""
    frames = [
        _make_estimate((0.2100, -0.0900), math.radians(179.4), timestamp_s=1.0),
        _make_estimate((0.2102, -0.0901), math.radians(-179.6), timestamp_s=1.1),
        _make_estimate((0.2099, -0.0899), math.radians(179.8), timestamp_s=1.2),
        _make_estimate((0.2101, -0.0900), math.radians(-179.9), timestamp_s=1.3),
        _make_estimate((0.2100, -0.0902), math.radians(180.0), timestamp_s=1.4),
    ]
    source = _SequenceSource(frames)
    assert isinstance(source, EstimateSource)
    capturer = StationarySceneCapturer(source, StationaryCaptureConfig(num_frames=5))
    result = capturer.capture()

    assert result.num_frames == 5
    assert np.allclose(result.estimate.base_from_cube.position[:2], [0.2100, -0.0900], atol=1e-4)
    assert abs(abs(result.estimate.base_from_cube.yaw) - math.pi) < math.radians(0.5)
    assert result.cube_xy_spread_m < 0.0015
    assert result.estimate.anchor_ids == (0, 6)


def test_stationary_capturer_rejects_excessive_xy_spread() -> None:
    """If cube moves or camera bumps (> 1.5 mm spread), capture must raise `LocalizationError`."""
    frames = [
        _make_estimate((0.2100, -0.0900), 0.0),
        _make_estimate((0.2101, -0.0900), 0.0),
        _make_estimate((0.2130, -0.0900), 0.0),  # 3.0 mm jump
    ]
    capturer = StationarySceneCapturer(
        _SequenceSource(frames),
        StationaryCaptureConfig(num_frames=3, max_xy_spread_m=0.0015),
    )
    with pytest.raises(LocalizationError, match="spread"):
        capturer.capture()


def test_stationary_capturer_rejects_missing_required_anchor() -> None:
    """Joint-anchor mode refuses frames that fell back to only anchor 0."""
    frames = [_make_estimate((0.21, -0.09), 0.0, anchors=(0,))] * 3
    capturer = StationarySceneCapturer(
        _SequenceSource(frames),
        StationaryCaptureConfig(num_frames=3, required_anchors=(0, 6)),
    )
    with pytest.raises(LocalizationError, match="anchor"):
        capturer.capture()


def test_stationary_capturer_propagates_localization_error_without_fallback() -> None:
    """A localization failure on any frame aborts immediately rather than dropping the frame."""
    frames: list[SceneEstimate | Exception] = [
        _make_estimate((0.21, -0.09), 0.0),
        LocalizationError("Missing cube top tag"),
        _make_estimate((0.21, -0.09), 0.0),
    ]
    capturer = StationarySceneCapturer(_SequenceSource(frames), StationaryCaptureConfig(num_frames=3))
    with pytest.raises(LocalizationError, match="Missing cube top tag"):
        capturer.capture()


def test_stationary_capturer_flushes_source_before_each_capture_batch() -> None:
    """Each stationary capture flushes stale camera buffers before reading live frames."""
    stale = _make_estimate((0.18, -0.10), 0.0)
    fresh = _make_estimate((0.20, 0.08), 0.0)

    class _BufferedSource:
        def __init__(self) -> None:
            self.flushes = 0
            self._queue: list[SceneEstimate] = [stale, stale, fresh, fresh, fresh]

        def flush(self) -> None:
            self.flushes += 1
            self._queue = [fresh, fresh, fresh]

        def capture_estimate(self) -> SceneEstimate:
            return self._queue.pop(0)

    source = _BufferedSource()
    capturer = StationarySceneCapturer(source, StationaryCaptureConfig(num_frames=3))
    res = capturer.capture()

    assert source.flushes == 1
    assert res.cube_xy_spread_m == pytest.approx(0.0, abs=1e-9)
    assert res.estimate.base_from_cube.position[:2] == pytest.approx([0.20, 0.08])


def test_save_annotated_capture_writes_and_overwrites_jpeg(tmp_path) -> None:
    """Debug park-photo saver creates parent dirs, draws tag overlays, and overwrites cleanly."""
    import cv2
    from rbe_501_so101.perception.detection import Detection

    out_path = tmp_path / "nested" / "latest_park_photo.jpg"
    rgb = np.full((120, 160, 3), 80, dtype=np.uint8)
    det = Detection(
        tag_id=0,
        corners=np.array([[20.0, 20.0], [60.0, 20.0], [60.0, 60.0], [20.0, 60.0]]),
        camera_from_tag=Pose.euler_z(0.0, [0.0, 0.0, 0.0]),
        reprojection_px=0.3,
        timestamp_s=1.0,
        ambiguity_gap_px=5.0,
    )

    save_annotated_capture(rgb, [det], expected_ids=(0, 1, 6, 7), path=out_path)
    assert out_path.exists()
    img1 = cv2.imread(str(out_path))
    assert img1 is not None and img1.shape == (120, 160, 3)

    # Overwrite with an empty-detection frame (simulating a missing-tag failure).
    save_annotated_capture(np.zeros((120, 160, 3), dtype=np.uint8), [], expected_ids=(0, 1, 6, 7), path=out_path)
    img2 = cv2.imread(str(out_path))
    assert img2 is not None and not np.array_equal(img1, img2)
