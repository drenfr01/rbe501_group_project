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


def test_circular_mean_and_diff_mod90_wrap_across_90deg_boundary() -> None:
    """Mod-90 yaw helpers average angles straddling 0 deg / 90 deg cleanly without discontinuity."""
    from rbe_501_so101.perception.stationary_capture import angular_diff_mod90_rad, circular_mean_mod90_rad

    angles = [math.radians(89.6), math.radians(0.4), math.radians(89.8), math.radians(0.2)]
    mean = circular_mean_mod90_rad(angles)
    assert abs(angular_diff_mod90_rad(mean, 0.0)) < math.radians(0.5)
    for a in angles:
        assert abs(angular_diff_mod90_rad(a, mean)) < math.radians(1.0)


def test_stationary_capturer_aggregates_cv_mod90_and_keeps_destination_360() -> None:
    """CV bursts wrapping across 0/90 deg pass mod-90 spread checks while destination yaw stays 360 deg."""
    frames = [
        SceneEstimate(
            base_from_cube=Pose.euler_z(math.radians(yaw_deg), [0.2100, -0.0900, 0.01761]),
            base_from_destination=Pose.euler_z(math.radians(179.5), [0.20, 0.08, 0.01761]),
            base_from_camera=Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
            cube_tag_ids=(),
            anchor_ids=(0, 6),
            timestamp_s=1.0 + i * 0.1,
            cube_source="cv_cube_3d",
            cube_confidence=0.90 + i * 0.01,
            cube_yaw_mod90=True,
        )
        for i, yaw_deg in enumerate([89.5, 0.3, 89.8, 0.1, 89.9])
    ]
    capturer = StationarySceneCapturer(_SequenceSource(frames), StationaryCaptureConfig(num_frames=5))
    res = capturer.capture()

    assert res.estimate.cube_source == "cv_cube_3d"
    assert res.estimate.cube_confidence == pytest.approx(0.92, abs=1e-6)
    assert res.estimate.cube_yaw_mod90 is True
    assert res.estimate.cube_tag_ids == ()
    assert res.cube_yaw_spread_rad < math.radians(1.0)
    # Destination yaw stayed full 360 deg (~179.5 deg), NOT folded into [0, 90).
    assert abs(res.estimate.base_from_destination.yaw - math.radians(179.5)) < math.radians(0.5)


def test_stationary_capturer_selects_dominant_pure_source_on_mixed_burst() -> None:
    """Mixed AprilTag + CV bursts pick one pure source instead of blending biased sensors."""
    # Suppose AprilTag and CV differ by 3 mm (would abort 1.5 mm spread if blended).
    at_frame = SceneEstimate(
        Pose.euler_z(math.radians(135.0), [0.2100, -0.0900, 0.01761]),
        Pose.euler_z(0.0, [0.20, 0.08, 0.01761]),
        Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
        (1,), (0, 6), 1.0, cube_source="apriltag_planar", cube_confidence=1.0, cube_yaw_mod90=False,
    )
    cv_frame = SceneEstimate(
        Pose.euler_z(math.radians(45.0), [0.2130, -0.0900, 0.01761]),
        Pose.euler_z(0.0, [0.20, 0.08, 0.01761]),
        Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
        (), (0, 6), 1.1, cube_source="cv_cube_3d", cube_confidence=0.91, cube_yaw_mod90=True,
    )
    # 3 AprilTag + 2 CV -> selects AprilTag (>= ceil(5/2) = 3), preserving full 360 deg yaw (135 deg).
    res_at = StationarySceneCapturer(
        _SequenceSource([at_frame, cv_frame, at_frame, cv_frame, at_frame]),
        StationaryCaptureConfig(num_frames=5),
    ).capture()
    assert res_at.estimate.cube_source == "apriltag_planar"
    assert res_at.estimate.cube_yaw_mod90 is False
    assert res_at.estimate.base_from_cube.yaw == pytest.approx(math.radians(135.0), abs=1e-6)
    assert res_at.cube_xy_spread_m == pytest.approx(0.0, abs=1e-9)

    # 2 AprilTag + 3 CV -> selects CV (AprilTag < ceil(5/2)), preserving CV pose and mod-90 flag.
    res_cv = StationarySceneCapturer(
        _SequenceSource([cv_frame, at_frame, cv_frame, at_frame, cv_frame]),
        StationaryCaptureConfig(num_frames=5),
    ).capture()
    assert res_cv.estimate.cube_source == "cv_cube_3d"
    assert res_cv.estimate.cube_yaw_mod90 is True
    assert res_cv.estimate.base_from_cube.position[0] == pytest.approx(0.2130, abs=1e-6)
    assert res_cv.cube_xy_spread_m == pytest.approx(0.0, abs=1e-9)


def test_usb_estimate_source_saves_snapshot_on_failure_and_skips_tag1_in_cv_only(tmp_path) -> None:
    """`UsbEstimateSource` always writes snapshot via `try/finally` and omits Tag 1 in `cv_only` mode."""
    from pathlib import Path

    from rbe_501_so101.config import CubeDetectorMode
    from rbe_501_so101.perception.camera import CameraFrame, intrinsics
    from rbe_501_so101.perception.stationary_capture import UsbEstimateSource

    snap_path = tmp_path / "latest_park_photo.jpg"
    src = UsbEstimateSource(
        Path("configs/vision/physical_setup.json"),
        snapshot_path=snap_path,
        cube_detector_mode=CubeDetectorMode.CV_ONLY,
    )

    class _FakeCam:
        def capture(self) -> CameraFrame:
            return CameraFrame(np.zeros((120, 160, 3), dtype=np.uint8), 1.0, intrinsics(160, 120, 45.0), np.zeros(5))

    seen_sizes: list[dict[int, float]] = []

    class _RecordingDetector:
        def detect(self, frame: CameraFrame, sizes: dict[int, float]):
            seen_sizes.append(dict(sizes))
            return []

    src._cam = _FakeCam()  # type: ignore[assignment]
    src._detector = _RecordingDetector()  # type: ignore[assignment]

    with pytest.raises(LocalizationError):
        src.capture_estimate()

    assert snap_path.exists(), "Snapshot must be written even when localization fails"
    assert len(seen_sizes) == 1
    assert 1 not in seen_sizes[0], "Tag 1 must be omitted from TagDetector.detect() in cv_only mode"
    assert {0, 6, 7}.issubset(seen_sizes[0].keys())


def test_stationary_capturer_uses_cv_yaw_spread_gate_only_for_mod90_sources() -> None:
    """CV silhouette bursts use `max_cv_yaw_spread_rad` (5 deg), while AprilTag stays strictly 2 deg."""
    def _burst(source: str, mod90: bool, yaws_deg: list[float]) -> list[SceneEstimate]:
        return [
            SceneEstimate(
                base_from_cube=Pose.euler_z(math.radians(y), [0.21, -0.09, 0.01761]),
                base_from_destination=Pose.euler_z(0.0, [0.20, 0.08, 0.01761]),
                base_from_camera=Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
                cube_tag_ids=() if mod90 else (1,),
                anchor_ids=(0, 6),
                timestamp_s=1.0 + i * 0.1,
                cube_source=source,
                cube_confidence=0.90 if mod90 else 1.0,
                cube_yaw_mod90=mod90,
            )
            for i, y in enumerate(yaws_deg)
        ]

    cfg = StationaryCaptureConfig(
        num_frames=5,
        max_yaw_spread_rad=math.radians(2.0),
        max_cv_yaw_spread_rad=math.radians(5.0),
    )
    # 3.2 deg max spread: passes for CV silhouette, fails for AprilTag.
    yaws_3p2 = [50.0, 50.0, 50.0, 50.0, 54.0]
    res_cv = StationarySceneCapturer(_SequenceSource(_burst("cv_cube_3d", True, yaws_3p2)), cfg).capture()
    assert res_cv.cube_yaw_spread_rad == pytest.approx(math.radians(3.2), abs=1e-3)

    with pytest.raises(LocalizationError, match="yaw spread"):
        StationarySceneCapturer(_SequenceSource(_burst("apriltag_planar", False, yaws_3p2)), cfg).capture()

    # 6.4 deg spread: still rejected even for CV silhouette.
    yaws_6p4 = [50.0, 50.0, 50.0, 50.0, 58.0]
    with pytest.raises(LocalizationError, match="yaw spread"):
        StationarySceneCapturer(_SequenceSource(_burst("cv_cube_3d", True, yaws_6p4)), cfg).capture()


