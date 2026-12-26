"""TDD tests for Phase 0B Slice 0B-1: Layer-0 contracts, failure taxonomy, matching, step helpers, and clock reset."""

from __future__ import annotations

import numpy as np
import pytest

from rbe_501_so101.core.config import (
    FeedforwardAndGraspConfig,
    SkillConfig,
    StationaryCaptureConfig,
)
from rbe_501_so101.core.enums import FailureCategory, LocalizationSource
from rbe_501_so101.core.geometry import FrameId, FramePose, Pose, look_at_camera_pose_world
from rbe_501_so101.core.types import (
    DetectedObject,
    LocalizationError,
    ObjectSpec,
    PlanningError,
    PolicyMetadata,
    RecoverableSkillFailure,
    RungMode,
    SafetyAbort,
    SceneObservation,
    TaskTrialResult,
    TrackedObject,
    WorldModel,
)


def test_localization_source_and_failure_category_enums() -> None:
    """Verify new localization source provenance labels and all 16 FailureCategory values."""
    assert LocalizationSource.YOLO_SEG == "yolo_seg"
    assert LocalizationSource.GEMINI_ER == "gemini_er"

    expected = {
        "NONE",
        "CALIBRATION_DRIFT",
        "HARDWARE_PREFLIGHT",
        "PERCEPTION_MISS",
        "OOD_SILHOUETTE",
        "HEIGHT_MISCLASS",
        "ID_SWAP",
        "IK_UNREACHABLE",
        "GRASP_MISS",
        "CARRY_SLIP",
        "LOWER_TIMEOUT_HIGH",
        "JAW_OPEN_FAILED",
        "TOWER_TOPPLE",
        "SAFETY_ABORT",
        "VLM_INVALID_TOOL",
        "VLM_API_ERROR",
    }
    assert {m.name for m in FailureCategory} == expected

    assert SafetyAbort("x").category is FailureCategory.SAFETY_ABORT
    assert PlanningError("x").category is FailureCategory.IK_UNREACHABLE
    assert LocalizationError("x").category is FailureCategory.PERCEPTION_MISS
    assert RecoverableSkillFailure("x", category=FailureCategory.CARRY_SLIP).category is FailureCategory.CARRY_SLIP
    assert RecoverableSkillFailure("x").category is FailureCategory.NONE


def test_scene_image_roi_transform_and_layer0_dtos() -> None:
    """Verify SceneImage immutability, RoiTransform round-trips, ObjectMask, planner DTOs, and TrackingContext."""
    from rbe_501_so101.core.types import (
        ObjectMask,
        ObsBuildInput,
        PlannerDecision,
        RobotState,
        RoiTransform,
        SceneImage,
        SymbolicToolCall,
        ToolSpec,
        TrackingContext,
    )

    rgb = np.zeros((108, 192, 3), dtype=np.uint8)
    img = SceneImage(rgb=rgb, intrinsic=np.eye(3), distortion=np.zeros(5), timestamp_s=1.25)
    assert not img.rgb.flags.writeable
    assert img.camera_id == "overhead_c920s"
    with pytest.raises(ValueError, match="shape|RGB|3"):
        SceneImage(rgb=np.zeros((10, 10), dtype=np.uint8), intrinsic=np.eye(3), distortion=np.zeros(5), timestamp_s=0.0)

    roi = RoiTransform(x0=100, y0=50, width=400, height=300, full_width=1920, full_height=1080)
    px_full = np.array([250.0, 175.0])
    px_roi = roi.to_roi(px_full)
    np.testing.assert_allclose(px_roi, [150.0, 125.0])
    np.testing.assert_allclose(roi.to_full_frame(px_roi), px_full)
    np.testing.assert_allclose(roi.from_norm_1000([500.0, 250.0]), [480.0, 540.0])
    np.testing.assert_allclose(roi.from_norm_1000([500.0, 250.0], in_roi=True), [200.0, 200.0])
    with pytest.raises(ValueError):
        RoiTransform(x0=-1, y0=0, width=10, height=10, full_width=100, full_height=100)
    with pytest.raises(ValueError):
        RoiTransform(x0=95, y0=0, width=10, height=10, full_width=100, full_height=100)

    mask = ObjectMask(mask=np.ones((8, 8), dtype=bool), score=0.95, label="cube", bbox_xyxy=(0, 0, 8, 8))
    assert not mask.mask.flags.writeable
    assert mask.mask.dtype == bool

    spec = ToolSpec(name="pick", description="Pick object", parameters_schema={"type": "object"})
    call = SymbolicToolCall(name="pick", args={"object_id": "cube_0"}, rationale="grab it", call_id="c1")
    decision = PlannerDecision(tool_call=call, raw_text="{}", latency_ms=12.5, model_id="test")
    assert spec.name == decision.tool_call.name

    ctx = TrackingContext(support_top_z_m=0.50, target_level=1, image=img, task_extras={"k": 1.0})
    state = RobotState(qpos=np.zeros(6), qvel=np.zeros(6), q_cmd=np.zeros(6), tcp_pos=np.zeros(3))
    obs_in = ObsBuildInput(
        state=state,
        q_ref=np.zeros(6),
        g_ff=np.zeros(5),
        cart_err_m=np.zeros(3),
        last_residual_rad=np.zeros(5),
        phase="lower",
        phase_progress=0.5,
        is_grasped=True,
        pinch_z_actual_m=0.52,
        context=ctx,
    )
    assert obs_in.context.target_level == 1

    obs = SceneObservation(
        objects=(),
        zones={},
        base_from_camera=FramePose(FrameId.WORLD, Pose.identity()),
        anchor_ids=(0, 6),
        timestamp_s=1.25,
        image=img,
    )
    assert obs.image is img
    assert obs.world_from_camera == obs.base_from_camera


def test_extents_m_and_policy_metadata_and_trial_result_fields() -> None:
    """Verify extents_m defaults/overrides flow into CollisionScene, PolicyMetadata, and TaskTrialResult."""
    spec_default = ObjectSpec("cube_0", side_m=0.0254)
    assert spec_default.resolved_extents_m == (0.0254, 0.0254, 0.0254)

    rect = (0.04, 0.02, 0.06)
    spec_rect = ObjectSpec("block_0", side_m=0.02, extents_m=rect)
    assert spec_rect.resolved_extents_m == rect

    det = DetectedObject(
        object_id="block_0",
        pose=FramePose(FrameId.WORLD, Pose.identity()),
        side_m=0.02,
        source="test",
        confidence=1.0,
        extents_m=rect,
    )
    assert det.resolved_extents_m == rect

    tracked = TrackedObject(
        object_id="block_0",
        pose=FramePose(FrameId.WORLD, Pose.identity()),
        side_m=0.02,
        extents_m=rect,
    )
    scene = WorldModel(objects={"block_0": tracked}).to_collision_scene()
    np.testing.assert_allclose(scene.static_obstacles[0].half_extents_m, [0.02, 0.01, 0.03])

    meta = PolicyMetadata(
        task="stacking",
        obs_schema="stack_v1",
        obs_dim=141,
        schema=2,
        history_len=6,
        max_residual_rad=0.1,
        max_stack_level=2,
        downward_ff_scale=0.5,
        held_jaw_offset_m=0.002,
        control_dt_s=1.0 / 30.0,
        vecnormalize_sha256="abc123",
    )
    assert meta.max_stack_level == 2
    assert meta.vecnormalize_sha256 == "abc123"

    res = TaskTrialResult(
        task="stacking",
        rung=RungMode.FULL,
        success=False,
        failure_reason="drift",
        retries_used=0,
        final_xy_error_mm=None,
        observations=(),
        transitions=(),
        anomalies=(),
        steps=(),
        failure_category=FailureCategory.CALIBRATION_DRIFT,
    )
    assert res.to_dict()["failure_category"] == "calibration_drift"


def test_feedforward_grasp_and_capture_config_validation() -> None:
    """Validate FeedforwardAndGraspConfig bounds and StationaryCaptureConfig quorum defaults."""
    cfg = FeedforwardAndGraspConfig()
    assert cfg.downward_gravity_ff_scale == 1.0
    assert cfg.ff_blend_steps == 3
    assert cfg.held_jaw_offset_m == 0.0
    assert SkillConfig().feedforward_grasp == cfg

    with pytest.raises(ValueError):
        FeedforwardAndGraspConfig(downward_gravity_ff_scale=1.2)
    with pytest.raises(ValueError):
        FeedforwardAndGraspConfig(downward_gravity_ff_scale=-0.1)
    with pytest.raises(ValueError):
        FeedforwardAndGraspConfig(ff_blend_steps=0)
    with pytest.raises(ValueError):
        FeedforwardAndGraspConfig(held_jaw_offset_m=0.007)
    with pytest.raises(ValueError):
        FeedforwardAndGraspConfig(release_timeout_max_z_err_m=0.0)
    with pytest.raises(ValueError):
        FeedforwardAndGraspConfig(jaw_open_verify_tol_rad=0.0)

    cap = StationaryCaptureConfig(num_frames=5)
    assert cap.resolved_quorum == 3
    assert cap.burst_match_max_dist_m == pytest.approx(0.020)
    with pytest.raises(ValueError):
        StationaryCaptureConfig(num_frames=5, min_frame_quorum=6)
    with pytest.raises(ValueError):
        StationaryCaptureConfig(num_frames=5, min_frame_quorum=0)


def test_match_positions_3d_and_hungarian_associator() -> None:
    """Exact pure-NumPy 3D matching handles permutations, distance gates, M != K, and rejects non-WORLD poses."""
    from rbe_501_so101.core.matching import Hungarian3DAssociator, match_positions_3d

    empty = match_positions_3d(np.zeros((0, 3)), np.zeros((2, 3)), max_distance_m=0.05)
    assert empty.matched == ()
    assert empty.unmatched_det == (0, 1)

    prior = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    dets = np.array([[0.201, 0.0, 0.0], [0.002, 0.0, 0.0], [0.103, 0.0, 0.0]])
    res = match_positions_3d(prior, dets, max_distance_m=0.045)
    assert dict(res.matched) == {0: 1, 1: 2, 2: 0}
    assert res.unmatched_prior == ()
    assert res.unmatched_det == ()

    # Distance gate rejects far detection.
    gated = match_positions_3d(prior[:2], np.array([[0.001, 0.0, 0.0], [0.5, 0.0, 0.0]]), max_distance_m=0.045)
    assert gated.matched == ((0, 0),)
    assert gated.unmatched_prior == (1,)
    assert gated.unmatched_det == (1,)

    # Variable cardinality M=2, K=1.
    partial = match_positions_3d(prior[:2], np.array([[0.101, 0.0, 0.0]]), max_distance_m=0.045)
    assert partial.matched == ((1, 0),)
    assert partial.unmatched_prior == (0,)

    # Associator preserves IDs across swapped detector labels.
    prior_map = {
        "cube_0": TrackedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.0, 0.0, 0.5])), 0.0254),
        "cube_1": TrackedObject("cube_1", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.1, 0.0, 0.5])), 0.0254),
    }
    swapped = (
        DetectedObject("cube_1", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.002, 0.0, 0.5])), 0.0254, "cv", 0.9),
        DetectedObject("cube_0", FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.101, 0.0, 0.5])), 0.0254, "cv", 0.9),
    )
    assoc = Hungarian3DAssociator(max_distance_m=0.045)
    outcome = assoc.associate(prior_map, swapped)
    matched_dict = {pid: det.pose.position[0] for pid, det in outcome.matched}
    assert matched_dict["cube_0"] == pytest.approx(0.002)
    assert matched_dict["cube_1"] == pytest.approx(0.101)

    bad_det = (DetectedObject("cube_0", FramePose(FrameId.ROBOT_MOUNT, Pose.identity()), 0.0254, "cv", 0.9),)
    with pytest.raises(ValueError, match="WORLD"):
        assoc.associate(prior_map, bad_det)


def test_core_step_helpers_and_look_at_camera_pose() -> None:
    """Verify pure step helpers and OpenCV look-at camera pose helper."""
    from rbe_501_so101.core.step_helpers import (
        blend_ff_scale,
        target_ff_scale_for_phase,
        zero_stress_relax_delta,
    )

    assert target_ff_scale_for_phase("descend", 0.25) == 0.25
    assert target_ff_scale_for_phase("lower_guarded", 0.25) == 0.25
    assert target_ff_scale_for_phase("carry", 0.25) == 1.0
    assert blend_ff_scale(0, 0.0, 1.0, 3) == pytest.approx(1.0 / 3.0)
    assert blend_ff_scale(2, 0.0, 1.0, 3) == pytest.approx(1.0)
    assert blend_ff_scale(10, 0.0, 1.0, 3) == pytest.approx(1.0)
    delta = zero_stress_relax_delta(np.array([0.5, -0.5, 0.0, 0.0, 0.0]), np.zeros(5), 0.02)
    np.testing.assert_allclose(delta, [0.02, -0.02, 0.0, 0.0, 0.0])

    cam_pose = look_at_camera_pose_world(np.array([0.3, -0.4, 0.8]), np.array([0.02, 0.0, 0.48]))
    forward = cam_pose.matrix[:3, 2]
    expected = np.array([0.02, 0.0, 0.48]) - np.array([0.3, -0.4, 0.8])
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(forward, expected, atol=1e-6)


def test_safety_reset_timing_and_backend_reset_control_clock() -> None:
    """Verify SafetyMonitor.reset_timing() and LeRobotSo101Backend.reset_control_clock() clear stale timing/qvel."""
    from rbe_501_so101.config import HardwareConfig, IKConfig, PhysicalEnvironmentConfig
    from rbe_501_so101.hardware.bus import FakeJointBus
    from rbe_501_so101.hardware.clock import FakeClock
    from rbe_501_so101.hardware.joint_mapping import JointMap
    from rbe_501_so101.hardware.real_backend import LeRobotSo101Backend
    from rbe_501_so101.kinematics.ik import PositionIKSolver
    from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
    from rbe_501_so101.safety.config import SafetyConfig
    from rbe_501_so101.safety.monitor import SafetyMonitor

    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    hw_cfg = HardwareConfig(home_ramp_s=0.05, settle_s=0.01, rest_ramp_s=0.05)
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    safety = SafetyMonitor(model, ids, sim_cfg, SafetyConfig(max_consecutive_overruns=3))
    safety.record_timing(True)
    safety.record_timing(True)
    safety.reset_timing()
    # Two more overruns must NOT abort because streak was reset.
    safety.record_timing(True)
    safety.record_timing(True)

    jmap = JointMap.from_model(model, sim_cfg, hw_cfg)
    bus = FakeJointBus(sim_cfg.joints, limits={**{j: (-120.0, 120.0) for j in sim_cfg.arm_joints}, "gripper": (0.0, 100.0)})
    clock = FakeClock()
    backend = LeRobotSo101Backend(
        bus, jmap, safety, PositionIKSolver(model, ids, sim_cfg, IKConfig()), model, sim_cfg, hw_cfg, clock
    )
    backend.reset(np.random.default_rng(0))
    # Simulate a long stationary capture pause (5 seconds).
    clock.sleep(5.0)
    backend.reset_control_clock()
    state = backend.step()
    np.testing.assert_allclose(state.qvel, np.zeros(6))
    assert backend.overrun_count == 0
