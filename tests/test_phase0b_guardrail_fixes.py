"""TDD tests verifying all 7 Section-7 robotics guardrail fixes on Phase 0B."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

from rbe_501_so101.app.wiring import build_task_runner
from rbe_501_so101.config import (
    DEFAULT_PHYSICAL_SETUP_FILE,
    GripperConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    resolve_project_path,
)
from rbe_501_so101.core.config import FeedforwardAndGraspConfig, SkillConfig, StationaryCaptureConfig
from rbe_501_so101.core.enums import FailureCategory, LoweringStatus, ObsSchema
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.matching import Hungarian3DAssociator
from rbe_501_so101.core.types import (
    CollisionScene,
    DetectedObject,
    LoweringDecision,
    MotorSettings,
    MotorStatus,
    ObjectSpec,
    ObjectStatus,
    ObstacleBox,
    RungMode,
    SafetyAbort,
    SafetyAbortSeverity,
    SceneObservation,
    WorldModel,
)
from rbe_501_so101.envs.pick_place_real_env import SO101PickPlaceRealEnv
from rbe_501_so101.hardware.bus import FakeJointBus, LeRobotJointBus
from rbe_501_so101.hardware.joint_mapping import JointMap
from rbe_501_so101.hardware.preflight import PreflightConfig, PreflightError, run_preflight_check
from rbe_501_so101.hardware.real_backend import LeRobotSo101Backend
from rbe_501_so101.kinematics.model_indices import load_sim_model
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.localization import LocalizationConfig
from rbe_501_so101.perception.object_localizer import MultiColorCubeLocalizer, MultiObjectLocalizationContext
from rbe_501_so101.perception.planar import PlanarLocalizer, PlaneConfig
from rbe_501_so101.perception.stationary_capture import StationaryObservationCapturer, UsbObservationSource
from rbe_501_so101.rl.policy_repo import PolicyCompatibilityError
from rbe_501_so101.rl.train import TaskTrainConfig, train_task_sac
from rbe_501_so101.tasks.pick_place.task import PickPlaceTask
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.skills.lowering import GuardedLoweringStrategy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pr6_skills_sil_and_registry import (  # noqa: E402
    _FakeAbortToken,
    _FakeAnomaly,
    _FakeBackend,
    _FakeCollisionPort,
    _FakeGraspGuard,
    _FakePlanner,
    _FakeTracker,
    _SequenceObserver,
)


def _fake_live_bus() -> FakeJointBus:
    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    hw_cfg = env_cfg.hardware_config(manipulation=True)
    model = load_sim_model(sim_cfg)
    joint_map = JointMap.from_model(model, sim_cfg, hw_cfg)
    start = joint_map.to_lerobot(np.deg2rad(sim_cfg.initial_deg))
    return FakeJointBus(
        sim_cfg.joints,
        start_deg={k.removesuffix(".pos"): v for k, v in start.items()},
        limits={**{j: (-120.0, 120.0) for j in sim_cfg.arm_joints}, sim_cfg.gripper_joint: (0.0, 100.0)},
    )


class _TinyObsEnv(gym.Env[np.ndarray, np.ndarray]):
    def __init__(self, obs_dim: int = 139) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        del action
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}


def _world_obs(
    cubes: dict[str, tuple[float, float, int]],
    *,
    t: float = 1.0,
    table_z: float = 0.48241,
    side: float = 0.0254,
) -> SceneObservation:
    return SceneObservation(
        objects=tuple(
            DetectedObject(
                oid,
                FramePose(FrameId.WORLD, Pose.euler_z(0.0, [x, y, table_z + (lvl + 0.5) * side])),
                side,
                "sim",
                1.0,
                stack_level=lvl,
            )
            for oid, (x, y, lvl) in cubes.items()
        ),
        zones={"destination": FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.08, table_z]))},
        base_from_camera=FramePose(FrameId.WORLD, Pose.identity()),
        anchor_ids=(0, 6),
        timestamp_s=t,
    )


# ---------------------------------------------------------------------------
# Fix #1: Pre-flight runs BEFORE backend.reset(), closes bus on failure,
# checks max_torque_limit & missing auto_exposure, and runs camera check in --dry-run.
# ---------------------------------------------------------------------------


def test_live_preflight_runs_before_backend_reset_and_closes_bus_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pre-flight MUST run before `backend.reset()` (no torque before check) and close bus on failure."""
    events: list[str] = []
    fake_bus = _fake_live_bus()
    fake_bus.status = tuple(MotorStatus(j, 32.0, 12.0, 0.1) for j in fake_bus.joints)
    good_settings = tuple(MotorSettings(j, 24, 0, 32, 254, 254, 1000, 500, 80) for j in fake_bus.joints)

    def _read_status() -> tuple[MotorStatus, ...]:
        events.append("preflight_status")
        return fake_bus.status

    def _read_settings() -> tuple[MotorSettings, ...]:
        events.append("preflight_settings")
        return good_settings

    monkeypatch.setattr(fake_bus, "read_status", _read_status)
    monkeypatch.setattr(fake_bus, "read_settings", _read_settings)

    class _FakeObsSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.closed = False

        def read_camera_settings(self) -> dict[str, Any]:
            return {"auto_focus": 0, "focus": 50}

        def close(self) -> None:
            self.closed = True

    def _fake_reset(self: Any, rng: Any) -> None:
        del self, rng
        events.append("backend_reset")

    monkeypatch.setattr(LeRobotJointBus, "connect", classmethod(lambda cls, *a, **kw: fake_bus))
    monkeypatch.setattr("builtins.input", lambda _p: "YES")
    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _FakeObsSource)
    monkeypatch.setattr(LeRobotSo101Backend, "reset", _fake_reset)

    runner = build_task_runner("stacking", mode="live", skip_preflight=False)
    runner.close()
    assert events.index("preflight_status") < events.index("backend_reset")
    assert events.index("preflight_settings") < events.index("backend_reset")

    # On PreflightError: backend.reset() MUST NOT run, and bus MUST be closed.
    bad_bus = _fake_live_bus()
    bad_bus.status = tuple(MotorStatus(j, 32.0, 3.0, 0.1) for j in bad_bus.joints)
    reset_called = False

    def _forbid_reset(self: Any, rng: Any) -> None:
        nonlocal reset_called
        del self, rng
        reset_called = True

    monkeypatch.setattr(LeRobotJointBus, "connect", classmethod(lambda cls, *a, **kw: bad_bus))
    monkeypatch.setattr(LeRobotSo101Backend, "reset", _forbid_reset)
    with pytest.raises(PreflightError, match="voltage"):
        build_task_runner("stacking", mode="live", skip_preflight=False)
    assert reset_called is False
    assert bad_bus.torque_log == []
    assert bad_bus.closed is True


def test_live_preflight_enforces_max_torque_limit_and_missing_auto_exposure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live wiring checks `Max_Torque_Limit`, and `_check_exposure_lock` fails closed on missing `auto_exposure`."""
    # Missing auto_exposure fails closed when expected_exposure is configured.
    with pytest.raises(PreflightError, match="auto_exposure"):
        run_preflight_check(
            None,
            PreflightConfig(expected_joints=(), expected_focus=50, expected_exposure=120.0),
            camera_settings={"auto_focus": 0, "focus": 50, "exposure": 120.0},
        )

    # Wrong Max_Torque_Limit fails live startup before reset.
    bad_torque_bus = _fake_live_bus()
    bad_torque_bus.status = tuple(MotorStatus(j, 32.0, 12.0, 0.1) for j in bad_torque_bus.joints)
    monkeypatch.setattr(
        bad_torque_bus,
        "read_settings",
        lambda: tuple(MotorSettings(j, 24, 0, 32, 254, 254, 500, 500, 80) for j in bad_torque_bus.joints),
    )

    class _OkCamSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def read_camera_settings(self) -> dict[str, Any]:
            return {"auto_focus": 0, "focus": 50}

        def close(self) -> None:
            return None

    monkeypatch.setattr(LeRobotJointBus, "connect", classmethod(lambda cls, *a, **kw: bad_torque_bus))
    monkeypatch.setattr("builtins.input", lambda _p: "YES")
    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _OkCamSource)
    monkeypatch.setattr(LeRobotSo101Backend, "reset", lambda self, rng: None)

    with pytest.raises(PreflightError, match="Max_Torque_Limit"):
        build_task_runner("stacking", mode="live", skip_preflight=False)
    assert bad_torque_bus.closed is True


def test_live_dry_run_runs_camera_preflight_and_records_readback(monkeypatch: pytest.MonkeyPatch) -> None:
    """`--dry-run` still verifies V4L2 camera locks and records `camera_settings_readback`."""
    cam_state = {"auto_focus": 1, "focus": 50}

    class _CamSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.closed = False

        def read_camera_settings(self) -> dict[str, Any]:
            return dict(cam_state)

        def capture_observation(self, prior: Any = None) -> SceneObservation:
            del prior
            return _world_obs({"cube_0": (0.02, 0.0, 0)})

        def flush(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _CamSource)

    with pytest.raises(PreflightError, match="autofocus"):
        build_task_runner("stacking", mode="live", dry_run=True, skip_preflight=False)

    cam_state["auto_focus"] = 0
    runner = build_task_runner("stacking", mode="live", dry_run=True, skip_preflight=False)
    try:
        res = runner.run(rung=RungMode.HOVER)
        assert res.success is True
        assert res.calibration_provenance is not None
        assert res.calibration_provenance["camera_settings_readback"]["focus"] == 50
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# Fix #2: Live `pick_place` uses `UsbObservationSource` (WORLD + --perception)
# and `StationaryObservationCapturer` fails fast on non-WORLD frames.
# ---------------------------------------------------------------------------


def test_live_pick_place_uses_usb_observation_source_world_and_perception_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live `pick_place` routes through `UsbObservationSource` with `require_destination=True` and `--perception`."""
    recorded: list[dict[str, Any]] = []

    class _RecorderSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args
            recorded.append(kwargs)

        def read_camera_settings(self) -> dict[str, Any]:
            return {"auto_focus": 0, "focus": 50}

        def close(self) -> None:
            return None

    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _RecorderSource)

    runner = build_task_runner("pick_place", mode="live", dry_run=True, perception="cv")
    try:
        assert isinstance(runner.ctx.observer, StationaryObservationCapturer)
        assert len(recorded) == 1
        assert recorded[0]["require_destination"] is True
        assert recorded[0]["converter"] is not None
        assert recorded[0]["artifacts_dir"] is not None
        stages = tuple(s.name for s in recorded[0]["multi_localizer"]._stages)
        assert stages == ("cv_cube_3d",)
    finally:
        runner.close()


def test_stationary_observation_capturer_fails_fast_on_non_world_frame() -> None:
    """`StationaryObservationCapturer` rejects any `ROBOT_MOUNT` object, zone, or camera pose."""
    mount_det = DetectedObject("cube_0", FramePose(FrameId.ROBOT_MOUNT, Pose.identity()), 0.0254, "test", 1.0)
    bad_obs = SceneObservation((mount_det,), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 1.0)

    class _BadSrc:
        def capture_observation(self, prior: WorldModel | None = None) -> SceneObservation:
            del prior
            return bad_obs

    capturer = StationaryObservationCapturer(_BadSrc(), StationaryCaptureConfig(num_frames=1))
    with pytest.raises(ValueError, match="WORLD"):
        capturer.capture()


# ---------------------------------------------------------------------------
# Fix #3: Train-deploy parity (`SO101PickPlaceRealEnv`, `control_dt_s`, `rl/train.py` SHA-256).
# ---------------------------------------------------------------------------


def test_pick_place_real_env_forwards_jaw_offset_and_downward_ff() -> None:
    """`SO101PickPlaceRealEnv` matches `SkillConfig` / `SO101StackRealEnv` for jaw offset and downward FF."""
    ff_cfg = FeedforwardAndGraspConfig(downward_gravity_ff_scale=0.35, ff_blend_steps=4, held_jaw_offset_m=0.003)
    pp_cfg = PhysicalPickPlaceConfig(feedforward_grasp=ff_cfg)
    env = SO101PickPlaceRealEnv(pp_cfg=pp_cfg)
    try:
        assert env._geom.gripper.held_jaw_offset_m == pytest.approx(0.003)
        assert env._planner.geometry.gripper.held_jaw_offset_m == pytest.approx(0.003)
        assert env._tracker._downward_ff_scale == pytest.approx(0.35)
        assert env._tracker._ff_blend_steps == 4
    finally:
        env.close()


def test_policy_repo_checks_control_dt_and_train_writes_vec_sha(tmp_path: Path) -> None:
    """`load_policy()` fails closed on `control_dt_s` mismatch, and `train_task_sac()` records real `vecnormalize_sha256`."""
    run_dir = tmp_path / "trained_run"
    repo, _ = train_task_sac(
        task_name="stacking",
        run_dir=run_dir,
        env_factory=lambda _seed: lambda: _TinyObsEnv(139),
        obs_schema=ObsSchema.REAL_PICK_PLACE_V1,
        obs_dim=139,
        history_len=6,
        max_residual_rad=0.08,
        train_cfg=TaskTrainConfig(total_timesteps=2, learning_starts=1, batch_size=2, buffer_size=32, n_envs=1, eval_episodes=1),
        downward_ff_scale=0.45,
        held_jaw_offset_m=0.002,
        max_stack_level=2,
        control_dt_s=1.0 / 30.0,
    )
    meta = repo.load_metadata()
    expected_sha = hashlib.sha256(repo.vec_norm_path("best").read_bytes()).hexdigest()
    assert meta.vecnormalize_sha256 == expected_sha
    assert meta.downward_ff_scale == pytest.approx(0.45)
    assert meta.held_jaw_offset_m == pytest.approx(0.002)
    assert meta.max_stack_level == 2

    # Mismatched control_dt_s fails closed.
    with pytest.raises(PolicyCompatibilityError, match="control_dt"):
        repo.load_policy(
            "best",
            expected_task="stacking",
            expected_control_dt_s=1.0 / 50.0,
            dummy_env_factory=lambda: _TinyObsEnv(139),
        )


# ---------------------------------------------------------------------------
# Fix #4: `CARRY_SLIP` clears `WorldModel.held_object_id`, parks OPEN, and retries;
# soft `SafetyAbort` routes through `RecoveryManager` while hard holds.
# ---------------------------------------------------------------------------


def test_carry_slip_clears_world_held_id_parks_open_and_retries() -> None:
    """Confirmed `CARRY_SLIP` marks the cube dropped, lets `RecoveryManager` park OPEN, and allows retry."""
    obs1 = _world_obs({"cube_0": (0.02, -0.06, 0)}, t=1.0)
    obs_retry = _world_obs({"cube_0": (0.02, -0.06, 0)}, t=2.0)
    obs_done = _world_obs({"cube_0": (0.02, 0.08, 0)}, t=3.0)
    backend = _FakeBackend()

    class _SlipFirstAttemptGuard(_FakeGraspGuard):
        def __init__(self) -> None:
            super().__init__(confirm=True, retained=True)
            self.attempts = 0

        def reset(self) -> None:
            super().reset()
            self.attempts += 1

        def check_retained(self, measured_pct: float) -> bool:
            del measured_pct
            return self.attempts >= 2

        def is_holding(self, measured_pct: float) -> bool:
            del measured_pct
            return self.attempts >= 2

    class _InstantRelease:
        def step(
            self,
            z_cmd_m: float,
            z_actual_m: float,
            max_arm_speed_rad_s: float,
            *,
            z_eff_cmd_m: float | None = None,
        ) -> LoweringDecision:
            del z_cmd_m, max_arm_speed_rad_s, z_eff_cmd_m
            return LoweringDecision(LoweringStatus.READY_TO_RELEASE, z_actual_m, "calibrated_floor")

    cfg = SkillConfig(close_steps=12, open_steps=12, settle_steps=1, hold_steps=1, max_retries=1)
    ctx = SkillContext(
        backend=backend,
        planner=_FakePlanner(np.array([0.02, -0.06, 0.495]), np.array([0.02, 0.08, 0.495])),
        tracker=_FakeTracker(),
        grasp_guard=_SlipFirstAttemptGuard(),
        lowering_factory=lambda _z: _InstantRelease(),
        anomaly=_FakeAnomaly(),
        observer=_SequenceObserver([obs1, obs_retry, obs_done]),
        collision_scene=_FakeCollisionPort(),
        abort=_FakeAbortToken(),
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
        config=cfg,
        lowering_strategy=GuardedLoweringStrategy(),
    )
    res = PickPlaceTask(skills=SkillKit.default()).run(ctx)
    assert res.success is True
    assert res.retries_used == 1
    assert ctx.world.held_object_id is None


def test_soft_safety_abort_routes_through_recovery_while_hard_holds() -> None:
    """`SafetyAbort(SOFT)` invokes `RecoveryManager`; `SafetyAbort(HARD)` holds without ramping."""
    for severity, expect_recovery_ramp in ((SafetyAbortSeverity.SOFT, True), (SafetyAbortSeverity.HARD, False)):
        backend = _FakeBackend()

        class _AbortingObserver:
            def __init__(self, sev: SafetyAbortSeverity) -> None:
                self._sev = sev

            def capture(self, prior: WorldModel | None = None) -> SceneObservation:
                del prior
                raise SafetyAbort("test_abort", severity=self._sev)

        cfg = SkillConfig(close_steps=2, open_steps=2, settle_steps=1, hold_steps=1, max_retries=0)
        ctx = SkillContext(
            backend=backend,
            planner=_FakePlanner(np.array([0.02, -0.06, 0.495]), np.array([0.02, 0.08, 0.495])),
            tracker=_FakeTracker(),
            grasp_guard=_FakeGraspGuard(),
            lowering_factory=lambda _z: None,  # type: ignore[arg-type,return-value]
            anomaly=_FakeAnomaly(),
            observer=_AbortingObserver(severity),
            collision_scene=_FakeCollisionPort(),
            abort=_FakeAbortToken(),
            converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
            config=cfg,
            lowering_strategy=GuardedLoweringStrategy(),
        )
        res = PickPlaceTask(skills=SkillKit.default()).run(ctx)
        assert res.success is False
        assert res.failure_category is FailureCategory.SAFETY_ABORT
        # Park runs once before observe; SOFT abort triggers a second park ramp via RecoveryManager, HARD does not.
        expected_ramps = 2 if expect_recovery_ramp else 1
        assert len(backend.ramp_goals) == expected_ramps


# ---------------------------------------------------------------------------
# Fix #5: Replay artifacts save extrinsics + WorldModel + 3D overlay,
# and each live trial gets its own timestamped directory.
# ---------------------------------------------------------------------------


def test_usb_observation_artifacts_include_extrinsics_world_model_and_3d_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`UsbObservationSource` persists `world_from_camera_4x4`, `world_model`, and renders 3D overlay."""
    setup_path = resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE)
    env_cfg = PhysicalEnvironmentConfig()
    cam_pose = Pose.of(np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]), [0.02, 0.0, 0.90])
    obs_ok = SceneObservation(
        objects=(
            DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.495])), 0.0254, "cv", 1.0),
        ),
        zones={},
        base_from_camera=FramePose(FrameId.WORLD, cam_pose),
        anchor_ids=(0, 6),
        timestamp_s=1.0,
    )
    k_mat = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)

    class _FakeSession:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def open(self) -> None:
            return None

        def flush(self) -> None:
            return None

        def capture(self) -> CameraFrame:
            return CameraFrame(np.zeros((480, 640, 3), dtype=np.uint8), 1.0, k_mat, np.zeros(5))

        def close(self) -> None:
            return None

    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture._UsbCameraSession", _FakeSession)
    monkeypatch.setattr(PlanarLocalizer, "observe_frame", lambda self, *a, **kw: obs_ok)

    scene = CollisionScene(
        static_obstacles=(ObstacleBox("cube_0", np.array([0.02, 0.0, 0.495]), np.full(3, 0.0127), 0.0),)
    )
    prior = WorldModel().with_observation(obs_ok)
    src = UsbObservationSource(
        setup_path,
        env_cfg,
        object_specs=(ObjectSpec("cube_0", side_m=0.0254, top_tag_id=1),),
        require_destination=False,
        converter=FrameConverter.from_mount_position(env_cfg.robot_mount_pos_m),
        artifacts_dir=tmp_path,
        overlay_state_fn=lambda: (
            np.array([0.02, 0.0, 0.55]),
            np.eye(3),
            np.array([0.02, 0.0, 0.53]),
            np.array([0.02, 0.0, 0.53]),
            scene,
        ),
    )
    monkeypatch.setattr(src._detector, "detect", lambda frame, sizes: [])
    src.capture_observation(prior=prior)

    meta = json.loads((tmp_path / "obs_000_obs.json").read_text(encoding="utf-8"))
    assert "world_from_camera_4x4" in meta
    assert np.asarray(meta["world_from_camera_4x4"]).shape == (4, 4)
    assert "world_model" in meta and "cube_0" in meta["world_model"]["objects"]

    import cv2

    overlay_img = cv2.imread(str(tmp_path / "obs_000_overlay.jpg"))
    assert overlay_img is not None
    # Below the 44px status banner, 3D axes + obstacle wireframe must have drawn non-zero pixels.
    assert int(overlay_img[60:, :, :].sum()) > 0


def test_live_wiring_uses_unique_timestamped_artifact_dir_and_forwards_gripper_cfg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Consecutive live runs get distinct `artifacts_dir` paths, and `gripper_cfg` is forwarded live."""
    dirs: list[Path] = []

    class _DirRecorderSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args
            dirs.append(Path(kwargs["artifacts_dir"]))

        def read_camera_settings(self) -> dict[str, Any]:
            return {"auto_focus": 0, "focus": 50}

        def close(self) -> None:
            return None

    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _DirRecorderSource)

    custom_gripper = GripperConfig(pinch_clearance_m=0.006)
    r1 = build_task_runner("stacking", mode="live", dry_run=True, gripper_cfg=custom_gripper)
    r2 = build_task_runner("stacking", mode="live", dry_run=True, gripper_cfg=custom_gripper)
    try:
        assert r1.ctx.planner.geometry.gripper.pinch_clearance_m == pytest.approx(0.006)
        assert len(dirs) == 2
        assert dirs[0] != dirs[1]
    finally:
        r1.close()
        r2.close()


# ---------------------------------------------------------------------------
# Fix #6: Explicit geometry injection & ObjectAssociator owns nudge distance.
# ---------------------------------------------------------------------------


def test_localizers_require_explicit_geometry_and_world_model_obeys_associator() -> None:
    """`PlanarLocalizer.observe_frame` & `MultiColorCubeLocalizer` fail without injected geometry; `WorldModel` obeys associator."""
    frame = CameraFrame(np.zeros((64, 64, 3), dtype=np.uint8), 0.0, np.eye(3), np.zeros(5))
    planar = PlanarLocalizer(LocalizationConfig(), PlaneConfig())
    with pytest.raises(ValueError, match="FrameConverter"):
        planar.observe_frame(frame, [], object_specs=(ObjectSpec("cube_0", side_m=0.0254),))

    with pytest.raises(ValueError, match="pan_world_xy"):
        MultiColorCubeLocalizer().localize_all(
            MultiObjectLocalizationContext(
                frame=frame,
                world_from_camera=Pose.identity(),
                detections={},
                table_z_world_m=0.48,
                object_specs=(ObjectSpec("cube_0", side_m=0.0254, color_hsv=((90, 55, 45), (135, 255, 255))),),
            ),
            frozenset({"cube_0"}),
        )

    # Disabling single-nudge on Hungarian3DAssociator prevents WorldModel from hijacking an occluded cube ID.
    c0 = DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.495])), 0.0254, "cv", 1.0)
    c1 = DetectedObject("cube_1", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.08, 0.495])), 0.0254, "cv", 1.0)
    w0 = WorldModel().with_observation(SceneObservation((c0, c1), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 1.0))

    stray = DetectedObject("cube_new", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.16, 0.495])), 0.0254, "cv", 1.0)
    strict_assoc = Hungarian3DAssociator(max_distance_m=0.045, single_nudge_max_distance_m=None)
    w1 = w0.with_observation(
        SceneObservation((c0, stray), {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 2.0),
        associator=strict_assoc,
    )
    assert w1.get("cube_1").is_visible is False
    assert "cube_new" in w1.objects


# ---------------------------------------------------------------------------
# Fix #7: Real closed-loop `--sim` MuJoCo physics fault-injection tests.
# ---------------------------------------------------------------------------


def test_sim_fault_injection_high_lower_timeout_over_support_cube_recovers_safely() -> None:
    """In real MuJoCo `--sim` stacking, a high lowering timeout over `cube_0` escapes vertically and parks CLOSED."""
    runner = build_task_runner("stacking", mode="sim", seed=0)
    try:
        class _HighTimeoutController:
            def step(
                self,
                z_cmd_m: float,
                z_actual_m: float,
                max_arm_speed_rad_s: float,
                *,
                z_eff_cmd_m: float | None = None,
            ) -> LoweringDecision:
                del z_actual_m, max_arm_speed_rad_s, z_eff_cmd_m
                return LoweringDecision(LoweringStatus.TIMEOUT, z_cmd_m, "lower_timeout")

        runner.ctx.lowering_factory = lambda _z: _HighTimeoutController()
        res = runner.run(rung=RungMode.PICK_LIFT)
        assert res.success is False
        assert res.failure_category is FailureCategory.LOWER_TIMEOUT_HIGH
        assert runner.ctx.world.held_object_id == "cube_1"
        assert runner.ctx.world.get("cube_1").status is ObjectStatus.IN_HAND
        # Recovery must have completed cleanly (parked with jaws closed, no secondary SafetyAbort!).
        assert runner.ctx.is_parked()
        assert runner.ctx.last_state is not None
        assert runner.ctx.last_state.gripper_q_cmd == pytest.approx(runner.ctx.config.grasp_rad, abs=0.05)
    finally:
        runner.close()


def test_sim_fault_injection_grasp_miss_recovers_and_succeeds() -> None:
    """In real MuJoCo `--sim` pick-and-place, rejecting grasp on attempt 1 recovers open-jaw and succeeds on retry."""
    runner = build_task_runner("pick_place", mode="sim", seed=0)
    try:
        real_guard = runner.ctx.grasp_guard
        attempts = {"n": 0}

        class _MissFirstGraspGuard:
            def reset(self) -> None:
                attempts["n"] += 1
                real_guard.reset()

            def update_confirm(self, measured_pct: float, gripper_load: float) -> bool:
                if attempts["n"] == 1:
                    return False
                return real_guard.update_confirm(measured_pct, gripper_load)

            def confirm_grasp(self, samples: Any) -> bool:
                return real_guard.confirm_grasp(samples)

            def check_retained(self, measured_pct: float) -> bool:
                return real_guard.check_retained(measured_pct)

            def is_holding(self, measured_pct: float) -> bool:
                return real_guard.is_holding(measured_pct)

        runner.ctx.grasp_guard = _MissFirstGraspGuard()  # type: ignore[assignment]
        res = runner.run(rung=RungMode.FULL)
        assert res.success is True
        assert res.retries_used == 1
    finally:
        runner.close()


def test_sim_fault_injection_carry_slip_clears_world_and_retries() -> None:
    """In real MuJoCo `--sim` pick-and-place, a carry slip clears `held_object_id`, parks OPEN, and retries."""
    runner = build_task_runner("pick_place", mode="sim", seed=0)
    try:
        real_guard = runner.ctx.grasp_guard
        state = {"attempts": 0, "slipped": False}

        class _SlipOnceGuard:
            def reset(self) -> None:
                state["attempts"] += 1
                real_guard.reset()

            def update_confirm(self, measured_pct: float, gripper_load: float) -> bool:
                return real_guard.update_confirm(measured_pct, gripper_load)

            def confirm_grasp(self, samples: Any) -> bool:
                return real_guard.confirm_grasp(samples)

            def check_retained(self, measured_pct: float) -> bool:
                if state["attempts"] == 1:
                    state["slipped"] = True
                    return False
                return real_guard.check_retained(measured_pct)

            def is_holding(self, measured_pct: float) -> bool:
                if state["attempts"] == 1 and state["slipped"]:
                    return False
                return real_guard.is_holding(measured_pct)

        runner.ctx.grasp_guard = _SlipOnceGuard()  # type: ignore[assignment]
        res = runner.run(rung=RungMode.FULL)
        assert state["slipped"] is True
        assert res.success is True
        assert res.retries_used == 1
        assert runner.ctx.world.held_object_id is None
    finally:
        runner.close()
