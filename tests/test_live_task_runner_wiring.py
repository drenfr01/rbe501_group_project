"""TDD tests for live `--live` task-runner wiring (bus connect + USB observer)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from rbe_501_so101.app.wiring import build_task_runner
from rbe_501_so101.config import HardwareConfig, PhysicalEnvironmentConfig
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.protocols import SceneObserver
from rbe_501_so101.hardware.bus import FakeJointBus, LeRobotJointBus
from rbe_501_so101.hardware.joint_mapping import JointMap
from rbe_501_so101.hardware.real_backend import LeRobotSo101Backend
from rbe_501_so101.kinematics.model_indices import load_sim_model
from rbe_501_so101.perception.localization import SceneEstimate


class _FakeUsbEstimateSource:
    """Stand-in USB estimate source that never opens a camera."""

    last_pan_base_xy: np.ndarray | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args
        type(self).last_pan_base_xy = kwargs.get("pan_base_xy")
        self.closed = False

    def capture_estimate(self) -> SceneEstimate:
        """Return a deterministic cube/destination estimate."""
        return SceneEstimate(
            base_from_cube=Pose.euler_z(0.0, [0.22, -0.08, 0.01761]),
            base_from_destination=Pose.euler_z(0.0, [0.20, 0.08, 0.01761]),
            base_from_camera=Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
            cube_tag_ids=(1,),
            anchor_ids=(0, 6),
            timestamp_s=0.0,
        )

    def flush(self) -> None:
        """No camera buffer to drain."""

    def close(self) -> None:
        """Mark the fake camera closed."""
        self.closed = True


def _fake_live_bus() -> FakeJointBus:
    """Fake follower bus with calibrated-looking limits and a parked start pose."""
    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    hw_cfg = env_cfg.hardware_config(manipulation=True)
    model = load_sim_model(sim_cfg)
    joint_map = JointMap.from_model(model, sim_cfg, hw_cfg)
    start = joint_map.to_lerobot(np.deg2rad(sim_cfg.initial_deg))
    return FakeJointBus(
        sim_cfg.joints,
        start_deg={key.removesuffix(".pos"): value for key, value in start.items()},
        limits={**{joint: (-120.0, 120.0) for joint in sim_cfg.arm_joints}, sim_cfg.gripper_joint: (0.0, 100.0)},
    )


def test_live_runner_connects_lerobot_bus_and_builds_usb_observer(monkeypatch: pytest.MonkeyPatch) -> None:
    """`build_task_runner(..., mode='live')` connects the follower and wires `WORLD` `UsbObservationSource`."""
    from rbe_501_so101.core.geometry import FrameId, FramePose
    from rbe_501_so101.core.types import DetectedObject, SceneObservation

    fake_bus = _fake_live_bus()
    connect_cfgs: list[HardwareConfig] = []
    recorded_kwargs: list[dict[str, Any]] = []

    def _fake_connect(
        cfg: HardwareConfig = HardwareConfig(),
        calibrate: bool = False,
        *,
        stagger_status_reads: bool = False,
    ) -> FakeJointBus:
        del calibrate
        connect_cfgs.append(cfg)
        assert stagger_status_reads is True
        return fake_bus

    class _FakePickPlaceObsSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args
            recorded_kwargs.append(kwargs)
            self.closed = False

        def capture_observation(self, prior: Any = None) -> SceneObservation:
            del prior
            return SceneObservation(
                objects=(
                    DetectedObject(
                        "cube_0",
                        FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, -0.08, 0.495])),
                        0.0254,
                        "apriltag_planar",
                        1.0,
                    ),
                ),
                zones={"destination": FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.08, 0.48241]))},
                base_from_camera=FramePose(FrameId.WORLD, Pose.identity()),
                anchor_ids=(0, 6),
                timestamp_s=1.0,
            )

        def flush(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(LeRobotJointBus, "connect", classmethod(lambda cls, *args, **kwargs: _fake_connect(*args, **kwargs)))
    monkeypatch.setattr("builtins.input", lambda _prompt: "YES")
    monkeypatch.setattr(
        "rbe_501_so101.perception.stationary_capture.UsbObservationSource",
        _FakePickPlaceObsSource,
    )
    monkeypatch.setattr(LeRobotSo101Backend, "reset", lambda self, rng: None)

    runner = build_task_runner("pick_place", mode="live", skip_preflight=True)
    try:
        assert connect_cfgs, "Live wiring must call LeRobotJointBus.connect()"
        assert connect_cfgs[0].port == "/dev/so101_follower"
        assert isinstance(runner.ctx.observer, SceneObserver)
        assert recorded_kwargs[0]["require_destination"] is True
        observation = runner.ctx.observer.capture()
        assert observation.object("cube_0").object_id == "cube_0"
        assert observation.object("cube_0").pose.frame is FrameId.WORLD
        assert "destination" in observation.zones
    finally:
        runner.close()
    assert fake_bus.closed is True


def test_live_stacking_wires_usb_observation_source_and_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    """`build_task_runner('stacking', mode='live')` wires `UsbObservationSource` without tag 7, runs preflight, and closes cleanly."""
    from rbe_501_so101.core.geometry import FrameId, FramePose
    from rbe_501_so101.core.types import DetectedObject, MotorSettings, MotorStatus, SceneObservation
    from rbe_501_so101.perception.stationary_capture import StationaryObservationCapturer

    fake_bus = _fake_live_bus()
    fake_bus.status = tuple(MotorStatus(j, 32.0, 12.0, 0.1) for j in fake_bus.joints)
    monkeypatch.setattr(
        fake_bus,
        "read_settings",
        lambda: tuple(MotorSettings(j, 24, 0, 32, 254, 254, 1000, 500, 80) for j in fake_bus.joints),
    )

    created: list[Any] = []

    class _FakeUsbObsSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args
            self.kwargs = kwargs
            self.closed = False
            created.append(self)

        def read_camera_settings(self) -> dict[str, Any]:
            return {"auto_focus": 0, "focus": 50}

        def capture_observation(self, prior: Any = None) -> SceneObservation:
            del prior
            return SceneObservation(
                objects=(
                    DetectedObject(
                        "cube_0",
                        FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.495])),
                        0.0254,
                        "apriltag_planar",
                        1.0,
                    ),
                ),
                zones={},
                base_from_camera=FramePose(FrameId.WORLD, Pose.identity()),
                anchor_ids=(0, 6),
                timestamp_s=1.0,
            )

        def flush(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(LeRobotJointBus, "connect", classmethod(lambda cls, *args, **kwargs: fake_bus))
    monkeypatch.setattr("builtins.input", lambda _prompt: "YES")
    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _FakeUsbObsSource)
    monkeypatch.setattr(LeRobotSo101Backend, "reset", lambda self, rng: None)

    runner = build_task_runner("stacking", mode="live", perception="hybrid", skip_preflight=False)
    try:
        assert isinstance(runner.ctx.observer, StationaryObservationCapturer)
        assert len(created) == 1
        assert created[0].kwargs["require_destination"] is False
    finally:
        runner.close()
    assert created[0].closed is True
    assert fake_bus.closed is True


def test_live_dry_run_skips_bus_and_confirmation_and_executes_hover(monkeypatch: pytest.MonkeyPatch) -> None:
    """`mode='live', dry_run=True` skips motor bus and confirmation prompt while running live perception + FakeJointBus."""
    from rbe_501_so101.core.geometry import FrameId, FramePose
    from rbe_501_so101.core.types import DetectedObject, RungMode, SceneObservation

    created: list[Any] = []

    class _ShadowObsSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.closed = False
            created.append(self)

        def capture_observation(self, prior: Any = None) -> SceneObservation:
            del prior
            return SceneObservation(
                objects=(
                    DetectedObject(
                        "cube_0",
                        FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.0, 0.495])),
                        0.0254,
                        "apriltag_planar",
                        1.0,
                    ),
                ),
                zones={},
                base_from_camera=FramePose(FrameId.WORLD, Pose.identity()),
                anchor_ids=(0, 6),
                timestamp_s=1.0,
            )

        def flush(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Live motor bus or confirmation prompt must not be called in dry_run mode")

    monkeypatch.setattr(LeRobotJointBus, "connect", classmethod(_forbid))
    monkeypatch.setattr("builtins.input", _forbid)
    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _ShadowObsSource)

    runner = build_task_runner("stacking", mode="live", dry_run=True)
    try:
        res = runner.run(rung=RungMode.HOVER)
        assert res.success is True
        assert res.calibration_provenance is not None
        assert res.calibration_provenance["dry_run"] is True
    finally:
        runner.close()
    assert len(created) == 1 and created[0].closed is True


def test_live_preflight_failure_releases_camera_handles(monkeypatch: pytest.MonkeyPatch) -> None:
    """When live pre-flight fails after opening the observer, camera handles are closed before re-raising."""
    from rbe_501_so101.core.types import MotorStatus
    from rbe_501_so101.hardware.preflight import PreflightError

    fake_bus = _fake_live_bus()
    fake_bus.status = tuple(MotorStatus(j, 30.0, 3.0, 0.1) for j in fake_bus.joints)  # brownout voltage
    created: list[Any] = []

    class _TrackingObsSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.closed = False
            created.append(self)

        def read_camera_settings(self) -> dict[str, Any]:
            return {"auto_focus": 0, "focus": 50}

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(LeRobotJointBus, "connect", classmethod(lambda cls, *args, **kwargs: fake_bus))
    monkeypatch.setattr("builtins.input", lambda _prompt: "YES")
    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _TrackingObsSource)
    monkeypatch.setattr(LeRobotSo101Backend, "reset", lambda self, rng: None)

    with pytest.raises(PreflightError, match="voltage"):
        build_task_runner("stacking", mode="live", skip_preflight=False)
    assert len(created) == 1 and created[0].closed is True


def test_live_confirmation_reject_aborts_before_opening_bus(monkeypatch: pytest.MonkeyPatch) -> None:
    """Typing anything other than 'YES' aborts with `SystemExit` before touching the motor bus."""

    def _forbid_bus(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("LeRobotJointBus.connect must not run when operator rejects confirmation")

    monkeypatch.setattr(LeRobotJointBus, "connect", classmethod(_forbid_bus))
    monkeypatch.setattr("builtins.input", lambda _prompt: "NO")

    with pytest.raises(SystemExit):
        build_task_runner("stacking", mode="live")


@pytest.mark.parametrize(
    ("perception", "expected_stage_names"),
    [
        ("apriltag", ("apriltag_planar",)),
        ("cv", ("cv_cube_3d",)),
        ("hybrid", ("apriltag_planar", "cv_cube_3d")),
    ],
)
def test_live_stacking_perception_modes_wire_expected_stages(
    monkeypatch: pytest.MonkeyPatch,
    perception: str,
    expected_stage_names: tuple[str, ...],
) -> None:
    """Live stacking `--perception` selects the exact expected `MultiObjectLocalizer` stages."""
    captured_stages: list[tuple[str, ...]] = []

    class _StageRecorderSource:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args
            multi = kwargs["multi_localizer"]
            captured_stages.append(tuple(stage.name for stage in multi._stages))

        def close(self) -> None:
            return None

    monkeypatch.setattr("rbe_501_so101.perception.stationary_capture.UsbObservationSource", _StageRecorderSource)
    runner = build_task_runner("stacking", mode="live", dry_run=True, perception=perception)
    runner.close()
    assert captured_stages == [expected_stage_names]
