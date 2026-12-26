"""Protocol conformance and Layer-0 unification tests (PR 8A)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np

from rbe_501_so101.backends.sim.realistic_scene import RealisticSceneBackend
from rbe_501_so101.backends.sim.scene_backend import MujocoSceneBackend
from rbe_501_so101.config import (
    HardwareConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceDynamicsConfig,
    SimConfig,
)
from rbe_501_so101.control.guards import (
    GuardedLoweringController,
    PhysicalGraspGuard,
)
from rbe_501_so101.control.guards import (
    LoweringDecision as GuardsLoweringDecision,
)
from rbe_501_so101.control.guards import (
    LoweringStatus as GuardsLoweringStatus,
)
from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder
from rbe_501_so101.control.residual_tracker import ResidualSegmentTracker
from rbe_501_so101.core.calibration_models import CameraIntrinsicsModel, GripperCalibrationModel
from rbe_501_so101.core.config import AnomalyThresholdsConfig
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.protocols import (
    AnomalyDetector,
    Clock,
    CollisionScenePort,
    GraspGuard,
    JointBus,
    ManipulationTask,
    MotionPlanner,
    ResidualShield,
    SafetyChecker,
    SceneObserver,
    SegmentTracker,
    SimWorldBackend,
)
from rbe_501_so101.core.types import MotorStatus, ObjectSpec, RobotState, SceneObservation, SkillConfig, WorldModel
from rbe_501_so101.hardware.bus import FakeJointBus, LeRobotJointBus
from rbe_501_so101.hardware.bus import JointBus as HardwareJointBus
from rbe_501_so101.hardware.clock import Clock as HardwareClock
from rbe_501_so101.hardware.clock import FakeClock, SystemClock
from rbe_501_so101.hardware.joint_mapping import JointMap
from rbe_501_so101.hardware.sim_bus import SimJointBus
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.perception.sim_observer import SimSceneObserver
from rbe_501_so101.perception.types import CameraIntrinsics
from rbe_501_so101.planning.planner import PhysicalTrajectoryPlanner
from rbe_501_so101.safety.anomalies import RuntimeAnomalyDetector
from rbe_501_so101.safety.config import SafetyConfig
from rbe_501_so101.safety.monitor import SafetyMonitor
from rbe_501_so101.safety.shield import ResidualSafetyShield
from rbe_501_so101.tasks.pick_place.task import PickPlaceTask
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.stacking.task import StackingTask


def _sample_gripper_cal() -> GripperCalibrationModel:
    """Build a minimal valid GripperCalibrationModel for guard tests."""
    return GripperCalibrationModel(
        robot_id="test_follower",
        cube_width_mm=25.4,
        empty_closed_pct=0.2,
        cube_contact_pct=14.2,
        full_open_pct=60.9,
        open_cmd_pct=29.2,
        grasp_cmd_pct=8.2,
        held_cube_measured_pct=13.1,
        empty_at_grasp_cmd_pct=8.9,
        jaw_cube_min_pct=11.1,
        jaw_cube_max_pct=16.2,
        max_hold_load_fraction=0.45,
        passive_samples=(),
        powered_steps=(),
    )


def test_joint_bus_and_clock_protocols_are_unified_in_core() -> None:
    """`hardware.bus.JointBus` and `hardware.clock.Clock` must alias canonical Layer 0 protocols."""
    assert HardwareJointBus is JointBus
    assert HardwareClock is Clock
    assert hasattr(JointBus, "send_positions")
    assert hasattr(JointBus, "set_torque")
    assert hasattr(JointBus, "limits_deg")
    assert not hasattr(JointBus, "write_goals")
    assert hasattr(Clock, "monotonic")
    assert not hasattr(Clock, "now")


def test_camera_intrinsics_is_unified_with_core_model() -> None:
    """`perception.types.CameraIntrinsics` must alias `core.calibration_models.CameraIntrinsicsModel`."""
    assert CameraIntrinsics is CameraIntrinsicsModel
    cam = CameraIntrinsicsModel(
        width=1920,
        height=1080,
        camera_matrix=((1400.0, 0.0, 960.0), (0.0, 1400.0, 540.0), (0.0, 0.0, 1.0)),  # type: ignore[arg-type]
        dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),  # type: ignore[arg-type]
        reprojection_rmse_px=0.25,
        num_frames=12,
    )
    assert cam.k_matrix().shape == (3, 3)
    assert cam.dist_array().shape == (5,)
    assert cam == CameraIntrinsicsModel(
        width=1920,
        height=1080,
        camera_matrix=np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=np.zeros(5),
        reprojection_rmse_px=0.25,
        num_frames=12,
    )


def test_lowering_types_and_protocol_live_in_core() -> None:
    """LoweringStatus, TouchdownTrigger, LoweringDecision, and LoweringController must live in Layer 0."""
    from rbe_501_so101.core.enums import LoweringStatus, TouchdownTrigger
    from rbe_501_so101.core.protocols import LoweringController
    from rbe_501_so101.core.types import LoweringDecision

    assert GuardsLoweringStatus is LoweringStatus
    assert GuardsLoweringDecision is LoweringDecision
    assert TouchdownTrigger.CALIBRATED_FLOOR == "calibrated_floor"
    assert TouchdownTrigger.PROPRIOCEPTIVE_Z_STALL == "proprioceptive_z_stall"
    assert TouchdownTrigger.LOWER_TIMEOUT == "lower_timeout"

    ctrl = GuardedLoweringController(target_rest_z_m=0.495, cfg=SkillConfig())
    assert isinstance(ctrl, LoweringController)


def test_place_skill_uses_lowering_status_enum_directly() -> None:
    """`tasks/skills/lowering.py` imports `LoweringStatus` from `core` and neither file casts `str(decision.status)`."""
    place_src = Path("src/rbe_501_so101/tasks/skills/place.py").read_text(encoding="utf-8")
    assert "str(decision.status)" not in place_src
    src = Path("src/rbe_501_so101/tasks/skills/lowering.py").read_text(encoding="utf-8")
    assert "str(decision.status)" not in src
    tree = ast.parse(src)
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("rbe_501_so101.core")
        for alias in node.names
    }
    assert "LoweringStatus" in imported_names


def test_concrete_adapters_conform_to_layer0_protocols() -> None:
    """Every concrete adapter across hardware, safety, control, planning, sim, perception, and tasks conforms."""
    from rbe_501_so101.core.protocols import LoweringController

    sim_cfg = SimConfig()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    safety = SafetyMonitor(model, ids, sim_cfg, SafetyConfig())
    shield = ResidualSafetyShield(safety)
    anomaly = RuntimeAnomalyDetector(AnomalyThresholdsConfig(), sim_cfg.control_dt)
    planner = PhysicalTrajectoryPlanner(model, ids, safety, PhysicalEnvironmentConfig(), PhysicalPickPlaceConfig())
    tracker = ResidualSegmentTracker(
        pinch_fk=planner.pinch_forward,
        gravity_ff=planner.apply_gravity_ff,
        shield=shield,
        obs_builder=PickPlaceObsBuilder(),
        arm_rate_rad=0.025,
        max_residual_rad=0.10,
    )
    grasp_guard = PhysicalGraspGuard(_sample_gripper_cal(), SkillConfig())
    lowering = GuardedLoweringController(0.495, SkillConfig())

    specs = (ObjectSpec(object_id="cube_0", side_m=0.0254),)
    scene_backend = MujocoSceneBackend(sim_cfg=SimConfig(parked_bodies=()), object_specs=specs)
    realistic_backend = RealisticSceneBackend(
        PhysicalEnvironmentConfig(),
        RealPickPlaceDynamicsConfig(),
        object_specs=specs,
    )
    try:
        jmap = JointMap.from_model(model, sim_cfg, HardwareConfig())
        sim_bus = SimJointBus(scene_backend, jmap, sim_cfg=sim_cfg)
        fake_bus = FakeJointBus(sim_cfg.joints)
        lerobot_bus = LeRobotJointBus(MagicMock(), degrees_per_count=360.0 / 4096.0)
        observer = SimSceneObserver(
            scene_backend,
            FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
            specs,
            table_z_world_m=0.48241,
        )

        assert isinstance(lerobot_bus, JointBus)
        assert isinstance(sim_bus, JointBus)
        assert isinstance(fake_bus, JointBus)

        assert isinstance(SystemClock(), Clock)
        assert isinstance(FakeClock(), Clock)
        assert isinstance(sim_bus, Clock)

        assert isinstance(safety, SafetyChecker)
        assert isinstance(safety, CollisionScenePort)
        assert isinstance(shield, ResidualShield)
        assert isinstance(anomaly, AnomalyDetector)
        assert isinstance(planner, MotionPlanner)
        assert isinstance(tracker, SegmentTracker)
        assert isinstance(grasp_guard, GraspGuard)
        assert isinstance(lowering, LoweringController)
        assert isinstance(scene_backend, SimWorldBackend)
        assert isinstance(realistic_backend, SimWorldBackend)
        assert isinstance(observer, SceneObserver)
        assert isinstance(PickPlaceTask(), ManipulationTask)
        assert isinstance(StackingTask(), ManipulationTask)
    finally:
        scene_backend.close()
        realistic_backend.close()


def test_phase0b_layer0_protocols_and_conformance() -> None:
    """New Phase 0B Layer-0 protocols and updated methods conform on concrete adapters."""
    from rbe_501_so101.core.matching import Hungarian3DAssociator
    from rbe_501_so101.core.protocols import (
        ArtifactStore,
        EmbodiedPlanner,
        HardwareCapabilities,
        LoweringStrategy,
        ObjectAssociator,
        ObjectMaskDetector,
        ObservationBuilder,
    )

    assert hasattr(SafetyChecker, "reset_timing")
    assert hasattr(HardwareCapabilities, "reset_control_clock")
    assert hasattr(GraspGuard, "is_holding")
    assert isinstance(Hungarian3DAssociator(), ObjectAssociator)
    assert all(
        cls is not None
        for cls in (ObjectMaskDetector, EmbodiedPlanner, ArtifactStore, ObservationBuilder, LoweringStrategy)
    )


def test_skill_context_forwards_real_telemetry_to_anomaly_detector() -> None:
    """`SkillContext.step_and_trace()` must forward real jaw, velocity, phase, and empty-jaw telemetry."""
    from rbe_501_so101.core.types import AnomalyStepInput

    thresholds = AnomalyThresholdsConfig(
        jaw_tracking_error_pct=5.0,
        empty_jaw_jam_load_fraction=0.30,
        phase_timeout_warn_fraction=0.80,
    )
    detector = RuntimeAnomalyDetector(thresholds, control_dt_s=1.0 / 30.0)

    # Direct AnomalyStepInput check
    direct_in = AnomalyStepInput(
        q_cmd=np.zeros(6, dtype=float),
        q_pos=np.zeros(6, dtype=float),
        q_vel=np.zeros(6, dtype=float),
        status=(MotorStatus("gripper", 30.0, 12.0, 0.45),),
        loop_dt_s=1.0 / 30.0,
        phase="carry",
        phase_step=8,
        phase_budget=10,
        jaw_pct=10.0,
        jaw_cmd_pct=40.0,
        expect_empty_jaw=True,
    )
    direct_events = detector.record_step(direct_in)
    direct_kinds = {e.kind for e in direct_events}
    assert "jaw_tracking_error" in direct_kinds
    assert "empty_jaw_jam" in direct_kinds
    assert "phase_near_timeout" in direct_kinds

    # SkillContext path check
    detector2 = RuntimeAnomalyDetector(thresholds, control_dt_s=1.0 / 30.0)
    fake_state = RobotState(
        qpos=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.1], dtype=float),
        qvel=np.zeros(6, dtype=float),
        q_cmd=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.8], dtype=float),
        tcp_pos=np.array([0.0, 0.0, 0.55], dtype=float),
    )

    class _StubBackend:
        max_gripper_step_rad = 0.03
        last_loop_dt_s = 1.0 / 30.0

        def step(self) -> RobotState:
            return fake_state

        def latest_status(self) -> tuple[MotorStatus, ...]:
            return (MotorStatus("gripper", 30.0, 12.0, 0.50),)

        def gripper_pct_from_rad(self, angle_rad: float) -> float:
            return float(angle_rad * 100.0)

    class _StubPlanner:
        def pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray:
            del q, held
            return np.array([0.0, 0.0, 0.55], dtype=float)

    class _StubAbort:
        def check(self) -> None:
            return None

    class _StubCollision:
        collision_scene = None

        def set_collision_scene(self, scene: Any) -> None:
            return None

    class _StubObserver:
        def capture(self, prior: WorldModel | None = None) -> SceneObservation:
            return SceneObservation((), {}, FramePose(FrameId.WORLD, Pose.identity()), (), 0.0)

    ctx = SkillContext(
        backend=_StubBackend(),  # type: ignore[arg-type]
        planner=_StubPlanner(),  # type: ignore[arg-type]
        tracker=MagicMock(),
        grasp_guard=MagicMock(),
        lowering_factory=lambda z: GuardedLoweringController(z, SkillConfig()),
        anomaly=detector2,
        observer=_StubObserver(),
        collision_scene=_StubCollision(),  # type: ignore[arg-type]
        abort=_StubAbort(),
        converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)),
    )
    ctx.phase = "hover"
    ctx.step_and_trace(phase_step=9, phase_budget=10, is_grasped=False, expect_empty_jaw=True)

    ctx_kinds = {rec.kind for rec in detector2.records}
    assert "jaw_tracking_error" in ctx_kinds
    assert "empty_jaw_jam" in ctx_kinds
    assert "phase_near_timeout" in ctx_kinds
    assert all(rec.phase == "hover" for rec in detector2.records)
