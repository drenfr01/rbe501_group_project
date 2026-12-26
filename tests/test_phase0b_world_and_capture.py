"""TDD tests for Phase 0B Slice 0B-3: WORLD-everywhere perception, single-writer WorldModel, burst hardening, drift watchdog, and preflight."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from rbe_501_so101.config import (
    DEFAULT_PHYSICAL_SETUP_FILE,
    CubeCvConfig,
    PhysicalEnvironmentConfig,
    resolve_project_path,
)
from rbe_501_so101.core.config import StationaryCaptureConfig
from rbe_501_so101.core.enums import FailureCategory
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose, look_at_camera_pose_world
from rbe_501_so101.core.types import (
    DetectedObject,
    LocalizationError,
    MotorSettings,
    MotorStatus,
    ObjectSpec,
    SceneImage,
    SceneObservation,
    TrackedObject,
    WorldModel,
)
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection, square_corners
from rbe_501_so101.perception.localization import LocalizationConfig
from rbe_501_so101.perception.object_localizer import (
    AprilTagMultiObjectLocalizer,
    MultiObjectLocalizationContext,
    MultiObjectLocalizer,
)
from rbe_501_so101.perception.planar import PlanarLocalizer, PlaneConfig
from rbe_501_so101.perception.sim_observer import SimSceneObserver
from rbe_501_so101.perception.stationary_capture import StationaryObservationCapturer


def _project_square_detection(
    tag_id: int,
    base_from_tag: Pose,
    base_from_camera: Pose,
    intrinsic: np.ndarray,
    size_m: float,
    timestamp_s: float = 1.0,
) -> Detection:
    corners_tag = square_corners(size_m)
    corners_base = corners_tag @ base_from_tag.matrix[:3, :3].T + base_from_tag.position
    cam_from_base = base_from_camera.inverse()
    rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]
    pts, _ = cv2.projectPoints(corners_base, rvec, cam_from_base.position, intrinsic, np.zeros(5))
    return Detection(
        tag_id=tag_id,
        corners=pts.reshape(4, 2),
        camera_from_tag=cam_from_base @ base_from_tag,
        reprojection_px=0.1,
        timestamp_s=timestamp_s,
        ambiguity_gap_px=1.0,
    )


def test_planar_observe_frame_emits_world_and_rejects_mount_prior() -> None:
    """`PlanarLocalizer.observe_frame()` converts once to WORLD; non-WORLD priors fail fast."""
    side = 0.0254
    table_z_base = 0.00491
    mount_pos = (-0.20, 0.0, 0.4775)
    converter = FrameConverter.from_mount_position(mount_pos)
    table_z_world = mount_pos[2] + table_z_base
    intrinsic = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)
    frame = CameraFrame(
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
        intrinsic=intrinsic,
        distortion=np.zeros(5, dtype=float),
        timestamp_s=2.0,
    )
    rot_cam = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
    base_from_cam = Pose.of(rot_cam, [0.22, 0.0, 0.45])
    anchor_a = Pose.euler_z(0.0, [0.15, -0.10, table_z_base])
    anchor_b = Pose.euler_z(0.0, [0.15, 0.10, table_z_base])
    cube0_top = Pose.euler_z(0.1, [0.22, 0.0, table_z_base + side])

    loc_cfg = LocalizationConfig(
        base_from_anchor={0: anchor_a, 6: anchor_b},
        destination_id=7,
        cube_side_m=side,
        anchor_black_sizes_m={0: 0.050, 6: 0.050},
    )
    plane_cfg = PlaneConfig(table_z_base_m=table_z_base, tag_black_m=0.020, anchor_mode="primary")
    detections = [
        _project_square_detection(0, anchor_a, base_from_cam, intrinsic, 0.050, 2.0),
        _project_square_detection(6, anchor_b, base_from_cam, intrinsic, 0.050, 2.0),
        _project_square_detection(1, cube0_top, base_from_cam, intrinsic, 0.020, 2.0),
    ]
    planar = PlanarLocalizer(loc_cfg, plane_cfg, require_destination=False, converter=converter)
    obs = planar.observe_frame(
        frame,
        detections,
        object_specs=(ObjectSpec("cube_0", side_m=side, top_tag_id=1),),
        multi_localizer=MultiObjectLocalizer((AprilTagMultiObjectLocalizer(plane_cfg),)),
    )
    assert obs.base_from_camera.frame is FrameId.WORLD
    assert obs.world_from_camera.frame is FrameId.WORLD
    assert obs.image is not None and isinstance(obs.image, SceneImage)
    det = obs.object("cube_0")
    assert det.pose.frame is FrameId.WORLD
    np.testing.assert_allclose(det.pose.position, [0.02, 0.0, table_z_world + side / 2.0], atol=0.002)

    # Non-WORLD prior must fail fast in MultiObjectLocalizationContext.
    bad_prior = WorldModel(
        objects={
            "cube_0": TrackedObject("cube_0", FramePose(FrameId.ROBOT_MOUNT, Pose.identity()), side_m=side),
        }
    )
    with pytest.raises(ValueError, match="WORLD"):
        MultiObjectLocalizationContext(
            frame=frame,
            world_from_camera=converter.to_world(FramePose(FrameId.ROBOT_MOUNT, base_from_cam)).pose,
            detections={},
            table_z_world_m=table_z_world,
            object_specs=(ObjectSpec("cube_0", side_m=side),),
            prior=bad_prior,
        )


def test_sim_observer_emits_world_with_calibrated_extrinsics_and_height_aware_roi() -> None:
    """`SimSceneObserver` emits WORLD with non-identity oblique camera; ROI covers Level-2 stack."""
    from rbe_501_so101.backends.sim.realistic_scene import RealisticSceneBackend
    from rbe_501_so101.config import RealPickPlaceDynamicsConfig
    from rbe_501_so101.perception.cube_cv import project_workspace_mask, workspace_roi_transform

    env_cfg = PhysicalEnvironmentConfig()
    side = env_cfg.cube_side_m
    specs = (ObjectSpec("cube_0", side_m=side),)
    backend = RealisticSceneBackend(
        env_cfg, RealPickPlaceDynamicsConfig(use_actuator_calibration=False).for_nominal(), object_specs=specs
    )
    try:
        backend.reset(np.random.default_rng(0))
        z0 = backend.rest_z_for("cube_0")
        backend.place_objects({"cube_0": (np.array([0.02, 0.0, z0]), 0.0, 0.015)})
        converter = FrameConverter.from_mount_position(env_cfg.robot_mount_pos_m)
        observer = SimSceneObserver(
            backend,
            converter,
            specs,
            table_z_world_m=env_cfg.table_z_world_m,
            zones_world={"destination": FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.08, env_cfg.table_z_world_m]))},
        )
        obs = observer.capture()
        assert obs.object("cube_0").pose.frame is FrameId.WORLD
        assert obs.zones["destination"].frame is FrameId.WORLD
        assert obs.world_from_camera.frame is FrameId.WORLD
        # Camera rotation must NOT be identity.
        assert not np.allclose(obs.world_from_camera.matrix[:3, :3], np.eye(3))
    finally:
        backend.close()

    # Height-aware workspace mask must contain Level-2 cube top (table_z + 3 * side).
    setup_path = resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE)
    raw = json.loads(setup_path.read_text(encoding="utf-8"))
    mount = np.asarray(env_cfg.robot_mount_pos_m, dtype=float)
    cam_pos = mount + np.asarray(raw["approximate_camera_position_in_robot_base_m"], dtype=float)
    world_from_cam = look_at_camera_pose_world(cam_pos, np.array([0.02, 0.0, env_cfg.table_z_world_m]))
    k_mat = np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]], dtype=float)
    frame = CameraFrame(np.zeros((1080, 1920, 3), dtype=np.uint8), 0.0, k_mat, np.zeros(5))
    ws_mask = project_workspace_mask(
        frame,
        world_from_cam,
        env_cfg.table_z_world_m,
        side,
        CubeCvConfig(),
        env_cfg,
        pan_xy=np.array([-0.1611647, 0.0]),
        max_stack_height=3,
    )
    cam_from_world = world_from_cam.inverse()
    rvec = cv2.Rodrigues(cam_from_world.matrix[:3, :3])[0]
    top_pt = np.array([[0.02, 0.0, env_cfg.table_z_world_m + 3.0 * side]])
    px = cv2.projectPoints(top_pt, rvec, cam_from_world.position, k_mat, np.zeros(5))[0].reshape(2)
    assert ws_mask[int(round(px[1])), int(round(px[0]))] > 0
    roi = workspace_roi_transform(ws_mask, pad_px=10)
    assert roi.width > 0 and roi.height > 0
    assert roi.full_width == 1920 and roi.full_height == 1080


def test_world_model_world_only_visibility_and_occluded_collision_safety() -> None:
    """WorldModel rejects non-WORLD without converter, retains occluded cubes in CollisionScene, and tracks visibility."""
    mount_det = DetectedObject("cube_0", FramePose(FrameId.ROBOT_MOUNT, Pose.identity()), 0.0254, "test", 1.0)
    obs_mount = SceneObservation((mount_det,), {}, FramePose(FrameId.ROBOT_MOUNT, Pose.identity()), (0, 6), 1.0)
    with pytest.raises(ValueError, match="WORLD"):
        WorldModel().with_observation(obs_mount)

    # Explicit converter still works for legacy callers.
    conv = FrameConverter.from_mount_position((-0.20, 0.0, 0.48))
    w1 = WorldModel().with_observation(obs_mount, converter=conv)
    assert w1.objects["cube_0"].pose.frame is FrameId.WORLD
    assert w1.objects["cube_0"].is_visible is True
    assert w1.objects["cube_0"].last_observed_s == 1.0

    # Two objects tracked; second observation omits cube_0 (occluded) -> stays in WorldModel & CollisionScene!
    c0 = DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.50])), 0.0254, "cv", 1.0)
    c1 = DetectedObject("cube_1", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.08, 0.50])), 0.0254, "cv", 1.0)
    obs_both = SceneObservation((c0, c1), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 1.0)
    w_both = WorldModel().with_observation(obs_both)

    # Second observation sees only cube_1 (slightly shifted).
    c1_new = DetectedObject("cube_1", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.021, 0.08, 0.50])), 0.0254, "cv", 1.0)
    obs_occ = SceneObservation((c1_new,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 2.0)
    w_occ = w_both.with_observation(obs_occ)
    assert w_occ.objects["cube_0"].is_visible is False
    assert w_occ.objects["cube_0"].last_observed_s == 1.0
    assert w_occ.objects["cube_1"].is_visible is True
    assert w_occ.objects["cube_1"].last_observed_s == 2.0

    # OCCLUDED / is_visible=False cube MUST stay in CollisionScene with exact half_extents (no double inflation).
    scene = w_occ.to_collision_scene()
    assert {o.object_id for o in scene.static_obstacles} == {"cube_0", "cube_1"}
    box0 = next(o for o in scene.static_obstacles if o.object_id == "cube_0")
    np.testing.assert_allclose(box0.half_extents_m, [0.0127, 0.0127, 0.0127])

    # Single vanished + single unmatched detection (> 45 mm nudge) binds to vanished ID.
    c1_nudged = DetectedObject("anon_99", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.16, 0.50])), 0.0254, "cv", 1.0)
    obs_nudge = SceneObservation((c0, c1_nudged), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 3.0)
    w_nudge = w_both.with_observation(obs_nudge)
    assert set(w_nudge.objects) == {"cube_0", "cube_1"}
    assert w_nudge.objects["cube_1"].pose.position[1] == pytest.approx(0.16)
    assert w_nudge.objects["cube_1"].is_visible is True


def test_burst_capturer_quorum_pure_source_and_swapped_ids() -> None:
    """Burst capturer rejects 1-frame glare ghosts, keeps pure source, matches swapped IDs, and attaches image."""
    img_last = SceneImage(np.full((4, 4, 3), 77, dtype=np.uint8), np.eye(3), np.zeros(5), 5.0)
    c0_a = DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.50])), 0.0254, "cv_cube_3d", 0.9)
    c0_b = DetectedObject("cube_1", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.0205, 0.0, 0.50])), 0.0254, "cv_cube_3d", 0.9)
    c0_at = DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.0202, 0.0, 0.50])), 0.0254, "apriltag_planar", 1.0)
    ghost = DetectedObject("glare", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.15, 0.15, 0.50])), 0.0254, "cv_cube_3d", 0.5)

    frames = [
        SceneObservation((c0_at, ghost), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 1.0),
        SceneObservation((c0_at,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 2.0),
        SceneObservation((c0_at,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 3.0),
        SceneObservation((c0_b,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 4.0),
        SceneObservation((c0_a,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 5.0, image=img_last),
    ]

    class _SeqSrc:
        def __init__(self) -> None:
            self.i = 0
            self.closed = False

        def capture_observation(self, prior: WorldModel | None = None) -> SceneObservation:
            out = frames[self.i]
            self.i += 1
            return out

        def close(self) -> None:
            self.closed = True

    src = _SeqSrc()
    capturer = StationaryObservationCapturer(src, StationaryCaptureConfig(num_frames=5))
    merged = capturer.capture()
    assert len(merged.objects) == 1
    assert merged.objects[0].object_id == "cube_0"
    assert merged.objects[0].source == "apriltag_planar"
    assert merged.image is img_last
    capturer.close()
    assert src.closed is True


def test_usb_observation_source_drift_watchdog_and_replay_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`UsbObservationSource` works without tag 7, saves per-observe replay artifacts, and aborts on camera drift."""
    from rbe_501_so101.perception.stationary_capture import UsbObservationSource

    setup_path = resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE)
    env_cfg = PhysicalEnvironmentConfig()
    obs_ok = SceneObservation(
        objects=(
            DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.50])), 0.0254, "apriltag_planar", 1.0),
        ),
        zones={},
        base_from_camera=FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.14, -0.41, 0.82])),
        anchor_ids=(0, 6),
        timestamp_s=1.0,
    )
    obs_drifted = SceneObservation(
        objects=obs_ok.objects,
        zones={},
        base_from_camera=FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.145, -0.41, 0.82])),  # 5 mm shift!
        anchor_ids=(0, 6),
        timestamp_s=2.0,
    )

    class _FakeSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.closed = False

        def open(self) -> None:
            return None

        def flush(self) -> None:
            return None

        def capture(self) -> CameraFrame:
            return CameraFrame(np.zeros((1080, 1920, 3), dtype=np.uint8), 1.0, np.eye(3), np.zeros(5))

        def read_camera_settings(self) -> dict[str, Any]:
            return {"focus": 50, "auto_focus": 0, "exposure": 100, "auto_exposure": 1}

        def close(self) -> None:
            self.closed = True

    calls = [obs_ok, obs_drifted]
    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture._UsbCameraSession", _FakeSession)
    monkeypatch.setattr(
        PlanarLocalizer,
        "observe_frame",
        lambda self, *args, **kwargs: calls.pop(0),
    )

    src = UsbObservationSource(
        setup_path,
        env_cfg,
        object_specs=(ObjectSpec("cube_0", side_m=0.0254, top_tag_id=1),),
        require_destination=False,
        artifacts_dir=tmp_path,
    )
    monkeypatch.setattr(src._detector, "detect", lambda frame, sizes: [])
    res = src.capture_observation()
    assert res.object("cube_0").pose.frame is FrameId.WORLD
    assert (tmp_path / "obs_000_raw.png").is_file()
    assert (tmp_path / "obs_000_overlay.jpg").is_file()
    assert (tmp_path / "obs_000_obs.json").is_file()
    assert src.read_camera_settings()["focus"] == 50

    with pytest.raises(LocalizationError) as exc_info:
        src.capture_observation()
    assert exc_info.value.category is FailureCategory.CALIBRATION_DRIFT
    src.close()


def test_preflight_health_check_passes_and_fails_closed() -> None:
    """`run_preflight_check()` enforces all 6 servos, voltage band, PID/torque registers, and V4L2 locks."""
    from rbe_501_so101.hardware.preflight import PreflightConfig, PreflightError, run_preflight_check

    joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

    class _FakeBus:
        def __init__(self, status: tuple[MotorStatus, ...], settings: tuple[MotorSettings, ...]) -> None:
            self._status = status
            self._settings = settings

        def read_status(self) -> tuple[MotorStatus, ...]:
            return self._status

        def read_settings(self) -> tuple[MotorSettings, ...]:
            return self._settings

    ok_status = tuple(MotorStatus(j, 32.0, 12.0, 0.1) for j in joints)
    ok_settings = tuple(MotorSettings(j, 24, 0, 32, 254, 254, 1000, 500, 80) for j in joints)
    ok_cam = {"auto_focus": 0, "focus": 50}
    report = run_preflight_check(
        _FakeBus(ok_status, ok_settings),  # type: ignore[arg-type]
        PreflightConfig(expected_joints=joints, expected_p_gain=24, expected_max_torque_limit=1000, expected_focus=50, min_voltage_v=5.0),
        camera_settings=ok_cam,
    )
    assert report.ok is True

    # Low voltage fails closed.
    low_v = tuple(MotorStatus(j, 32.0, 4.2, 0.1) for j in joints)
    with pytest.raises(PreflightError) as exc_v:
        run_preflight_check(
            _FakeBus(low_v, ok_settings),  # type: ignore[arg-type]
            PreflightConfig(expected_joints=joints, min_voltage_v=5.0),
        )
    assert exc_v.value.category is FailureCategory.HARDWARE_PREFLIGHT

    # Wrong P gain fails closed.
    bad_p = tuple(MotorSettings(j, 16, 0, 32, 254, 254, 1000, 500, 80) for j in joints)
    with pytest.raises(PreflightError):
        run_preflight_check(
            _FakeBus(ok_status, bad_p),  # type: ignore[arg-type]
            PreflightConfig(expected_joints=joints, expected_p_gain=24),
        )

    # Unlocked autofocus fails closed.
    with pytest.raises(PreflightError):
        run_preflight_check(
            _FakeBus(ok_status, ok_settings),  # type: ignore[arg-type]
            PreflightConfig(expected_joints=joints, expected_focus=50),
            camera_settings={"auto_focus": 1, "focus": 50},
        )
