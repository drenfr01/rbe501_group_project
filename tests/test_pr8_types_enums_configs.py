"""TDD tests for PR 8B Layer-0 primitives, frozen arrays, StrEnums, DTOs, and JSON compatibility."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_primitives_validate_finite_and_bounds() -> None:
    """Layer-0 primitives must reject NaN/inf and invalid bounds while supporting `.from_raw()`."""
    from rbe_501_so101.core.primitives import (
        RGBA,
        FloatRange,
        HSVBounds,
        HsvColor,
        ImageSize,
        IntRange,
        Vec2M,
        Vec3M,
    )

    # Vec3M
    v3 = Vec3M(0.1, -0.2, 0.5)
    assert v3.as_tuple() == (0.1, -0.2, 0.5)
    np.testing.assert_allclose(v3.as_array(), [0.1, -0.2, 0.5])
    assert Vec3M.from_raw([0.1, -0.2, 0.5]) == v3
    assert Vec3M.from_raw({"x": 0.1, "y": -0.2, "z": 0.5}) == v3
    assert Vec3M.from_raw(v3) is v3
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            Vec3M(bad, 0.0, 0.0)

    # Vec2M
    v2 = Vec2M(-0.16, 0.0)
    assert v2.as_tuple() == (-0.16, 0.0)
    np.testing.assert_allclose(v2.as_array(), [-0.16, 0.0])
    assert Vec2M.from_raw({"x": -0.16, "y": 0.0}) == v2
    with pytest.raises(ValueError):
        Vec2M(0.0, math.nan)

    # FloatRange
    fr = FloatRange(0.85, 1.35)
    assert fr.contains(1.0)
    assert not fr.contains(0.5)
    assert fr.clip(2.0) == pytest.approx(1.35)
    assert fr.clip(0.0) == pytest.approx(0.85)
    assert fr.as_tuple() == (0.85, 1.35)
    assert FloatRange.from_raw([0.85, 1.35]) == fr
    assert FloatRange.from_raw({"lower": 0.85, "upper": 1.35}) == fr
    with pytest.raises(ValueError):
        FloatRange(1.5, 1.0)
    with pytest.raises(ValueError):
        FloatRange(math.nan, 1.0)
    with pytest.raises(ValueError):
        FloatRange(0.0, math.inf)

    # IntRange
    ir = IntRange(1, 2)
    assert ir.as_tuple() == (1, 2)
    assert IntRange.from_raw([1, 2]) == ir
    assert IntRange.from_raw({"lower": 1, "upper": 2}) == ir
    with pytest.raises(ValueError):
        IntRange(3, 1)

    # HsvColor & HSVBounds
    lo = HsvColor(90, 60, 40)
    hi = HsvColor(135, 255, 255)
    assert lo.as_tuple() == (90, 60, 40)
    assert HsvColor.from_raw([90, 60, 40]) == lo
    bounds = HSVBounds(lo, hi)
    assert bounds.as_tuple() == ((90, 60, 40), (135, 255, 255))
    assert HSVBounds.from_raw(((90, 60, 40), (135, 255, 255))) == bounds
    with pytest.raises(ValueError):
        HsvColor(180, 0, 0)  # OpenCV H max is 179
    with pytest.raises(ValueError):
        HsvColor(-1, 0, 0)
    with pytest.raises(ValueError):
        HsvColor(10, 256, 0)
    with pytest.raises(ValueError):
        HSVBounds(HsvColor(100, 0, 0), HsvColor(90, 255, 255))

    # RGBA
    rgba = RGBA(0.15, 0.35, 0.85, 1.0)
    assert rgba.as_tuple() == (0.15, 0.35, 0.85, 1.0)
    assert RGBA.from_raw([0.15, 0.35, 0.85, 1.0]) == rgba
    with pytest.raises(ValueError):
        RGBA(1.1, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        RGBA(math.nan, 0.0, 0.0, 1.0)

    # ImageSize
    sz = ImageSize(1920, 1080)
    assert sz.as_tuple() == (1920, 1080)
    assert ImageSize.from_raw([1920, 1080]) == sz
    with pytest.raises(ValueError):
        ImageSize(0, 1080)
    with pytest.raises(ValueError):
        ImageSize(1920, -1)


def test_to_json_value_preserves_legacy_list_schemas() -> None:
    """`to_json_value()` must serialize primitives as lists, StrEnums/Paths as strings, arrays as lists."""
    from rbe_501_so101.core.enums import TaskName
    from rbe_501_so101.core.primitives import (
        RGBA,
        FloatRange,
        HSVBounds,
        HsvColor,
        ImageSize,
        IntRange,
        Vec2M,
        Vec3M,
        to_json_value,
    )

    payload = {
        "vec3": Vec3M(1.0, 2.0, 3.0),
        "vec2": Vec2M(-0.1, 0.2),
        "frange": FloatRange(0.85, 1.35),
        "irange": IntRange(1, 2),
        "size": ImageSize(1920, 1080),
        "hsv": HsvColor(10, 20, 30),
        "hsv_bounds": HSVBounds(HsvColor(10, 20, 30), HsvColor(40, 50, 60)),
        "rgba": RGBA(0.1, 0.2, 0.3, 1.0),
        "task": TaskName.STACKING,
        "path": Path("data/calibration/joint_mapping.json"),
        "arr": np.array([1.0, 2.0]),
    }
    encoded = to_json_value(payload)
    assert encoded["vec3"] == [1.0, 2.0, 3.0]
    assert encoded["vec2"] == [-0.1, 0.2]
    assert encoded["frange"] == [0.85, 1.35]
    assert encoded["irange"] == [1, 2]
    assert encoded["size"] == [1920, 1080]
    assert encoded["hsv"] == [10, 20, 30]
    assert encoded["hsv_bounds"] == [[10, 20, 30], [40, 50, 60]]
    assert encoded["rgba"] == [0.1, 0.2, 0.3, 1.0]
    assert encoded["task"] == "stacking"
    assert encoded["path"] == "data/calibration/joint_mapping.json"
    assert encoded["arr"] == [1.0, 2.0]
    # Must be valid JSON with allow_nan=False
    dumped = json.dumps(encoded, allow_nan=False)
    assert json.loads(dumped) == encoded


def test_freeze_array_and_core_dto_immutability() -> None:
    """`freeze_array` and frozen core DTOs must prevent external mutation and reject NaNs."""
    from rbe_501_so101.core.arrays import freeze_array
    from rbe_501_so101.core.config import ARM_DOF, TOTAL_DOF
    from rbe_501_so101.core.types import (
        HeldObjectSpec,
        JointLimits,
        ObjectState,
        ObstacleBox,
        PlannedSegment,
        RobotState,
        TrackingCommand,
    )

    assert ARM_DOF == 5
    assert TOTAL_DOF == 6

    src = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    frozen = freeze_array(src, shape=(3,))
    assert not frozen.flags.writeable
    src[0] = 99.0
    assert frozen[0] == pytest.approx(1.0)
    # Already read-only + matching dtype returns same buffer without extra copy
    assert freeze_array(frozen, shape=(3,)) is frozen
    with pytest.raises(ValueError):
        freeze_array(np.array([1.0, math.nan]))
    with pytest.raises(ValueError):
        freeze_array(np.array([1.0, 2.0]), shape=(3,))

    # RobotState read-only arrays and arm/gripper properties
    rs = RobotState(
        qpos=np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        qvel=np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06]),
        q_cmd=np.array([0.11, 0.21, 0.31, 0.41, 0.51, 0.61]),
        tcp_pos=np.array([0.0, 0.0, 0.5]),
    )
    with pytest.raises(ValueError):
        rs.qpos[0] = 999.0
    np.testing.assert_allclose(rs.arm_qpos, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert rs.gripper_qpos == pytest.approx(0.6)
    np.testing.assert_allclose(rs.arm_qvel, [0.01, 0.02, 0.03, 0.04, 0.05])
    np.testing.assert_allclose(rs.arm_q_cmd, [0.11, 0.21, 0.31, 0.41, 0.51])
    assert rs.gripper_q_cmd == pytest.approx(0.61)

    jl = JointLimits(lower=np.zeros(5), upper=np.ones(5))
    obj = ObjectState(p_s=np.array([0.0, 0.0, 0.5]), rest_z=0.49, mass_kg=0.015)
    seg = PlannedSegment(phase="carry", waypoints_q=(np.zeros(6),), waypoints_xyz=(np.zeros(3),), min_clearance_m=0.05)
    tc = TrackingCommand(np.zeros(5), np.zeros(5), np.zeros(5), 1.0)
    obs = ObstacleBox("c0", np.zeros(3), np.full(3, 0.0127))
    held = HeldObjectSpec("c0", np.full(3, 0.0127))
    for arr in (jl.lower, jl.upper, obj.p_s, seg.waypoints_q[0], seg.waypoints_xyz[0], tc.delta_arm_rad, obs.center_world_m, held.half_extents_m):
        with pytest.raises(ValueError):
            arr[0] = 42.0


def test_layer0_strenums_and_skill_phase_mapping() -> None:
    """All PR 8B Layer-0 StrEnums must exist with exact wire values and `SkillPhase.to_rl_phase()`."""
    from rbe_501_so101.core.enums import (
        ActionMode,
        AnchorMode,
        AprilTagDictionary,
        LocalizationSource,
        LoweringStatus,
        MassMode,
        ObsSchema,
        PhysicalSetupStatus,
        PlannedSegmentPhase,
        RenderMode,
        RlResidualPhase,
        SkillPhase,
        TaskName,
        TimeScalingProfile,
        TouchdownTrigger,
        WorkspaceZoneId,
    )

    assert RlResidualPhase.DESCEND == "descend"
    assert RlResidualPhase.LIFT == "lift"
    assert RlResidualPhase.CARRY == "carry"
    assert RlResidualPhase.LOWER == "lower"
    assert PlannedSegmentPhase.LOWER_APPROACH == "lower_approach"
    assert SkillPhase.DESCEND.to_rl_phase() is RlResidualPhase.DESCEND
    assert SkillPhase.LIFT.to_rl_phase() is RlResidualPhase.LIFT
    assert SkillPhase.CARRY.to_rl_phase() is RlResidualPhase.CARRY
    assert SkillPhase.LOWER.to_rl_phase() is RlResidualPhase.LOWER
    assert SkillPhase.HOVER.to_rl_phase() is None
    assert LoweringStatus.READY_TO_RELEASE == "ready_to_release"
    assert TouchdownTrigger.CALIBRATED_FLOOR == "calibrated_floor"
    assert TaskName.PICK_PLACE == "pick_place"
    assert TaskName.STACKING == "stacking"
    assert ObsSchema.REAL_PICK_PLACE_V1 == "real_pick_place_v1"
    assert ObsSchema.STACK_V1 == "stack_v1"
    assert WorkspaceZoneId.DESTINATION == "destination"
    assert PhysicalSetupStatus.MEASURED == "MEASURED_FOR_LOCALIZATION_VALIDATION"
    assert AprilTagDictionary.DICT_36H11 == "DICT_APRILTAG_36h11"
    assert AnchorMode.PRIMARY == "primary"
    assert AnchorMode.JOINT == "joint"
    assert LocalizationSource.APRILTAG_PLANAR == "apriltag_planar"
    assert LocalizationSource.CV_CUBE_3D == "cv_cube_3d"
    assert LocalizationSource.SIM_GROUND_TRUTH == "sim_ground_truth"
    assert ActionMode.DELTA == "delta"
    assert ActionMode.RESIDUAL_IK == "residual_ik"
    assert MassMode.FIXED == "fixed"
    assert MassMode.RANDOM == "random"
    assert TimeScalingProfile.MINIMUM_JERK == "minimum_jerk"
    assert RenderMode.RGB_ARRAY == "rgb_array"


def test_domain_and_protocol_dtos_exist_and_validate() -> None:
    """New Layer-0 and domain DTOs must construct, freeze arrays, and serialize cleanly."""
    from rbe_501_so101.core.geometry import TcpPose
    from rbe_501_so101.core.types import (
        AnomalySnapshot,
        ArmObservationPoseDeg,
        BodyVelocity,
        GraspConfirmResult,
        GraspTelemetrySample,
        LevelStabilityVerdict,
        ObjectPlacement,
        RungCOutcome,
        SceneObservationSummary,
        ShieldProjection,
        StackLevelOutcome,
        StackRunOutcome,
    )
    from rbe_501_so101.envs.types import PhaseStepResult
    from rbe_501_so101.hardware.types import GripperHoldSample, PassiveJawLandmarks
    from rbe_501_so101.perception.types import (
        BGRColor,
        CaptureBanner,
        CubePoseIou,
        PixelPoint,
        SceneAggregateResult,
    )

    tcp = TcpPose(position_m=np.array([0.1, 0.2, 0.5]), rotation=np.eye(3))
    with pytest.raises(ValueError):
        tcp.position_m[0] = 99.0

    vel = BodyVelocity(linear_m_s=np.zeros(3), angular_rad_s=np.zeros(3))
    with pytest.raises(ValueError):
        vel.linear_m_s[0] = 1.0

    placement = ObjectPlacement(xyz_world_m=np.array([0.0, 0.0, 0.5]), yaw_rad=0.1, mass_kg=0.015)
    with pytest.raises(ValueError):
        placement.xyz_world_m[0] = 1.0

    proj = ShieldProjection(residual_rad=np.zeros(5), alpha=0.5)
    assert proj.alpha == pytest.approx(0.5)
    sample = GraspTelemetrySample(measured_pct=13.0, load_fraction=0.25)
    assert sample.measured_pct == pytest.approx(13.0)
    arm_pose = ArmObservationPoseDeg(-60.0, -45.0, 60.0, 20.0, 0.0, 45.0)
    assert arm_pose.as_tuple() == (-60.0, -45.0, 60.0, 20.0, 0.0, 45.0)

    assert StackRunOutcome(True, "", 2, (1.0, 2.0), 0).stacked_levels == 2
    assert StackLevelOutcome(True, "", 1.5, 0).xy_error_mm == pytest.approx(1.5)
    assert LevelStabilityVerdict(True, "", 1.2).stable
    assert RungCOutcome(True, 2.3).final_xy_error_mm == pytest.approx(2.3)
    assert GraspConfirmResult(True, 13.2).confirmed
    obs_sum = SceneObservationSummary(object_ids=("cube_0",), anchor_ids=(0, 6), timestamp_s=1.5)
    assert obs_sum.to_dict() == {"objects": ["cube_0"], "anchors": [0, 6], "timestamp_s": 1.5}
    anom_snap = AnomalySnapshot(detail="ok")
    assert anom_snap.to_dict()["detail"] == "ok"

    assert BGRColor(0, 128, 255).as_tuple() == (0, 128, 255)
    assert PixelPoint(10, 20).as_tuple() == (10, 20)
    assert CubePoseIou(0.1, 0.2, 0.3, 0.85).iou == pytest.approx(0.85)
    assert CaptureBanner("ok", BGRColor(0, 255, 0)).text == "ok"
    assert SceneAggregateResult is not None
    assert PhaseStepResult(True, 1.0).ok
    assert PassiveJawLandmarks(0.2, 14.2, 60.9).cube_contact_pct == pytest.approx(14.2)
    assert GripperHoldSample(13.1, 0.2, 0.35).max_load_fraction == pytest.approx(0.35)


def test_real_committed_json_fixtures_round_trip() -> None:
    """Committed `run_config.json` and `data/calibration/*.json` fixtures must round-trip with list schemas."""
    from rbe_501_so101.core.primitives import FloatRange, IntRange, to_json_value

    run_configs = sorted((PROJECT_ROOT / "models" / "real_pick_place").glob("*/run_config.json"))
    assert run_configs, "Expected committed run_config.json fixtures under models/real_pick_place/"
    for cfg_path in run_configs:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        rl_cfg = raw["rl_config"]
        for key in ("pickup_radial_range_m", "dest_radial_range_m"):
            if key in rl_cfg:
                parsed = FloatRange.from_raw(rl_cfg[key])
                assert to_json_value(parsed) == rl_cfg[key]
        dyn = rl_cfg.get("dynamics", {})
        for key in ("kp_scale_range", "stiction_scale_range", "cube_mass_range_kg"):
            if key in dyn:
                parsed = FloatRange.from_raw(dyn[key])
                assert to_json_value(parsed) == dyn[key]
        if "delay_steps_range" in dyn:
            parsed_int = IntRange.from_raw(dyn["delay_steps_range"])
            assert to_json_value(parsed_int) == dyn["delay_steps_range"]

    cal_files = sorted((PROJECT_ROOT / "data" / "calibration").glob("*.json"))
    assert len(cal_files) >= 4
    for cal_path in cal_files:
        raw = json.loads(cal_path.read_text(encoding="utf-8"))
        assert isinstance(raw, dict)
        assert to_json_value(raw) == raw


def test_domain_local_strenums_and_deduplicated_runner_dtos() -> None:
    """Domain-local StrEnums must exist and `hardware/pick_place_runner.py` must reuse core DTOs."""
    from rbe_501_so101.app.wiring import RunnerMode
    from rbe_501_so101.control.residual_tracker import ACTIVE_PHASES, OBS_SCHEMA_PICK_PLACE_V1
    from rbe_501_so101.core.config import AnomalyThresholdsConfig
    from rbe_501_so101.core.enums import (
        ObsSchema,
        RlResidualPhase,
        TaskName,
        TimeScalingProfile,
    )
    from rbe_501_so101.core.types import (
        AnomalyStepInput,
        MotorStatus,
        PhaseTransitionRecord,
        RungMode,
        StepTraceRecord,
    )
    from rbe_501_so101.hardware.pick_place_runner import (
        PhaseTransitionRecord as RunnerTransition,
    )
    from rbe_501_so101.hardware.pick_place_runner import (
        RungMode as RunnerRungMode,
    )
    from rbe_501_so101.hardware.pick_place_runner import (
        StepTraceRecord as RunnerStepTrace,
    )
    from rbe_501_so101.hardware.sag import APPROACHES, SagApproach
    from rbe_501_so101.planning.config import PhysicalPickPlaceConfig
    from rbe_501_so101.rl.config import BaselineName, CheckpointTag, CorrectionKind, RlAlgorithm
    from rbe_501_so101.safety.anomalies import AnomalyKind, RuntimeAnomalyDetector
    from rbe_501_so101.tasks.pick_place.task import TASK_NAME as PICK_PLACE_TASK_NAME
    from rbe_501_so101.tasks.stacking.config import StackingRLConfig
    from rbe_501_so101.tasks.stacking.task import TASK_NAME as STACKING_TASK_NAME

    # Deduplicated runner DTOs
    assert RunnerRungMode is RungMode
    assert RunnerTransition is PhaseTransitionRecord
    assert RunnerStepTrace is StepTraceRecord

    # Domain-local StrEnums
    assert len(AnomalyKind) == 12
    assert AnomalyKind.ENCODER_JUMP == "encoder_jump"
    assert AnomalyKind.PHASE_NEAR_TIMEOUT == "phase_near_timeout"
    assert RlAlgorithm.SAC == "sac" and RlAlgorithm.PPO == "ppo"
    assert BaselineName.IK_HOLD == "ik_hold" and BaselineName.GRAVITY_COMP == "gravity_comp"
    assert CorrectionKind.FEEDBACK == "feedback" and CorrectionKind.FEEDFORWARD == "feedforward"
    assert CheckpointTag.BEST == "best" and CheckpointTag.FINAL == "final"
    assert SagApproach.ABOVE == "above" and SagApproach.BELOW == "below"
    assert APPROACHES == (SagApproach.ABOVE, SagApproach.BELOW)
    assert RunnerMode.SIM == "sim" and RunnerMode.LIVE == "live"

    # Active module enum adoption
    assert ACTIVE_PHASES == (
        RlResidualPhase.DESCEND,
        RlResidualPhase.LIFT,
        RlResidualPhase.CARRY,
        RlResidualPhase.LOWER,
    )
    assert OBS_SCHEMA_PICK_PLACE_V1 is ObsSchema.REAL_PICK_PLACE_V1
    assert PICK_PLACE_TASK_NAME is TaskName.PICK_PLACE
    assert STACKING_TASK_NAME is TaskName.STACKING
    assert StackingRLConfig().obs_schema is ObsSchema.REAL_PICK_PLACE_V1
    assert PhysicalPickPlaceConfig().time_scaling is TimeScalingProfile.MINIMUM_JERK

    # RuntimeAnomalyDetector emits AnomalyKind instances
    det = RuntimeAnomalyDetector(AnomalyThresholdsConfig(jaw_tracking_error_pct=5.0), 1.0 / 30.0)
    events = det.record_step(
        AnomalyStepInput(
            q_cmd=np.zeros(6),
            q_pos=np.zeros(6),
            q_vel=np.zeros(6),
            status=(MotorStatus("gripper", 30.0, 12.0, 0.1),),
            loop_dt_s=1.0 / 30.0,
            jaw_pct=10.0,
            jaw_cmd_pct=40.0,
        )
    )
    assert events and isinstance(events[0].kind, AnomalyKind)
    assert events[0].kind is AnomalyKind.JAW_TRACKING_ERROR


def test_consolidated_domain_configs_and_constants() -> None:
    """Consolidated domain `config.py` modules must expose canonical configs and reconciled constants."""
    from rbe_501_so101.app.config import SIM_DEFAULT_GRIPPER_CAL, SimSilConfig
    from rbe_501_so101.backends.sim.config import DEFAULT_MAX_GRIPPER_STEP_RAD, CubeContactConfig
    from rbe_501_so101.control.config import DEFAULT_MAX_SAFE_LOAD_FRACTION, ResidualObsScaleConfig
    from rbe_501_so101.core.config import (
        DEFAULT_CAMERA_WARMUP_FRAMES,
        NOMINAL_CUBE_MASS_KG,
        PHYSICAL_CUBE_SIDE_M,
        SIM_NOMINAL_CUBE_SIDE_M,
        SkillConfig,
        StackStabilityTolerances,
        StationaryCaptureConfig,
    )
    from rbe_501_so101.core.types import SkillConfig as TypesSkillConfig
    from rbe_501_so101.envs.config import INITIAL_CLAMP_FILTER_DEG, VIEWER_JOIN_TIMEOUT_S
    from rbe_501_so101.hardware.config import LOAD_FULL_SCALE, VOLTAGE_LSB_V, RunnerExecutionBudgets
    from rbe_501_so101.kinematics.config import PAN_PROBE_RAD, PARKED_POSITION, JawIKConfig
    from rbe_501_so101.perception.stationary_capture import StationaryCaptureConfig as PercStationaryCfg
    from rbe_501_so101.rl.config import RealPickPlaceTrainConfig
    from rbe_501_so101.rl.config import TaskTrainConfig as RlCfgTaskTrain
    from rbe_501_so101.rl.train import TaskTrainConfig
    from rbe_501_so101.safety.config import DEFAULT_SHIELD_ITERATIONS, ShieldConfig

    # Distinct sim vs physical cube size constants preserved
    assert SIM_NOMINAL_CUBE_SIDE_M == pytest.approx(0.025)
    assert PHYSICAL_CUBE_SIDE_M == pytest.approx(0.0254)
    assert NOMINAL_CUBE_MASS_KG == pytest.approx(0.015)
    assert DEFAULT_CAMERA_WARMUP_FRAMES == 15

    # SkillConfig canonical sign (+2mm above rest_z) and single definition
    assert TypesSkillConfig is SkillConfig
    assert SkillConfig().lower_floor_margin_m == pytest.approx(0.002)
    assert PercStationaryCfg is StationaryCaptureConfig
    assert StackStabilityTolerances().xy_tol_m == pytest.approx(0.006)

    # Domain configs
    assert ResidualObsScaleConfig().history_len == 6
    assert DEFAULT_MAX_SAFE_LOAD_FRACTION == pytest.approx(0.70)
    assert DEFAULT_SHIELD_ITERATIONS == 6
    assert ShieldConfig().search_iterations == 6
    assert DEFAULT_MAX_GRIPPER_STEP_RAD == pytest.approx(0.030)
    assert CubeContactConfig().solimp is not None
    assert VIEWER_JOIN_TIMEOUT_S > 0.0 and INITIAL_CLAMP_FILTER_DEG > 0.0
    assert RunnerExecutionBudgets().hover_settle_budget_steps == 90
    assert LOAD_FULL_SCALE == pytest.approx(1000.0) and VOLTAGE_LSB_V == pytest.approx(0.1)
    assert JawIKConfig().iterations > 0 and PAN_PROBE_RAD > 0.0 and len(PARKED_POSITION) == 7
    assert SimSilConfig().max_retries == 2 and SIM_DEFAULT_GRIPPER_CAL.cube_width_mm == pytest.approx(25.4)

    # Unified RL train config (norm_obs=False wired into rl/train.py)
    assert TaskTrainConfig is RealPickPlaceTrainConfig
    assert RlCfgTaskTrain is RealPickPlaceTrainConfig
    assert TaskTrainConfig().norm_obs is False
    train_src = (PROJECT_ROOT / "src" / "rbe_501_so101" / "rl" / "train.py").read_text(encoding="utf-8")
    assert "norm_obs=True" not in train_src
    assert "norm_obs=train_cfg.norm_obs" in train_src


def test_validate_safety_invariants_enforces_pre_torque_rules() -> None:
    """`validate_safety_invariants()` must verify load, thermal, timing, step-rate, and geometry invariants."""
    from dataclasses import replace

    from rbe_501_so101.calibration.config import GripperCalibrationConfig
    from rbe_501_so101.config import HardwareConfig, PhysicalPickPlaceConfig
    from rbe_501_so101.control.config import DEFAULT_MAX_SAFE_LOAD_FRACTION
    from rbe_501_so101.core.config import PHYSICAL_CUBE_SIDE_M, AnomalyThresholdsConfig
    from rbe_501_so101.safety.config import SafetyConfig, validate_safety_invariants

    safety = SafetyConfig()
    anomalies = AnomalyThresholdsConfig()
    pp_cfg = PhysicalPickPlaceConfig()
    hw_cfg = HardwareConfig()
    grip_cal = GripperCalibrationConfig()

    # Valid default configuration passes cleanly
    validate_safety_invariants(
        safety_cfg=safety,
        anomaly_cfg=anomalies,
        pp_cfg=pp_cfg,
        hw_cfg=hw_cfg,
        control_dt_s=1.0 / 30.0,
        cube_side_m=PHYSICAL_CUBE_SIDE_M,
        gripper_cal_max_load=grip_cal.max_safe_load_fraction,
        grasp_guard_max_load=DEFAULT_MAX_SAFE_LOAD_FRACTION,
    )

    # 1. Load hierarchy violation
    with pytest.raises(ValueError, match="load"):
        validate_safety_invariants(
            safety_cfg=safety,
            anomaly_cfg=replace(anomalies, warn_load_fraction=0.65),
            pp_cfg=pp_cfg,
            hw_cfg=hw_cfg,
            control_dt_s=1.0 / 30.0,
            cube_side_m=PHYSICAL_CUBE_SIDE_M,
            gripper_cal_max_load=0.60,
            grasp_guard_max_load=0.70,
        )

    # 2. Thermal hierarchy violation
    with pytest.raises(ValueError, match="temperature"):
        validate_safety_invariants(
            safety_cfg=safety,
            anomaly_cfg=replace(anomalies, warn_temperature_c=60.0),
            pp_cfg=pp_cfg,
            hw_cfg=hw_cfg,
            control_dt_s=1.0 / 30.0,
            cube_side_m=PHYSICAL_CUBE_SIDE_M,
        )

    # 3. Control timing margin violation
    with pytest.raises(ValueError, match="loop"):
        validate_safety_invariants(
            safety_cfg=safety,
            anomaly_cfg=replace(anomalies, warn_loop_dt_ms=20.0),
            pp_cfg=pp_cfg,
            hw_cfg=hw_cfg,
            control_dt_s=1.0 / 30.0,
            cube_side_m=PHYSICAL_CUBE_SIDE_M,
        )

    # 4. Step-rate safety violation
    with pytest.raises(ValueError, match="arm_rate_rad"):
        validate_safety_invariants(
            safety_cfg=safety,
            anomaly_cfg=anomalies,
            pp_cfg=replace(pp_cfg, arm_rate_rad=hw_cfg.max_command_step_rad + 0.05),
            hw_cfg=hw_cfg,
            control_dt_s=1.0 / 30.0,
            cube_side_m=PHYSICAL_CUBE_SIDE_M,
        )

    # 5. Geometric/guarded-move invariant violation
    with pytest.raises(ValueError, match="lower_step_m"):
        validate_safety_invariants(
            safety_cfg=safety,
            anomaly_cfg=anomalies,
            pp_cfg=replace(pp_cfg, lower_step_m=0.02, guard_window_m=0.01),
            hw_cfg=hw_cfg,
            control_dt_s=1.0 / 30.0,
            cube_side_m=PHYSICAL_CUBE_SIDE_M,
        )
    with pytest.raises(ValueError, match="carry_clearance_m"):
        validate_safety_invariants(
            safety_cfg=safety,
            anomaly_cfg=anomalies,
            pp_cfg=pp_cfg,
            hw_cfg=hw_cfg,
            control_dt_s=1.0 / 30.0,
            cube_side_m=PHYSICAL_CUBE_SIDE_M,
            carry_clearance_m=0.010,
        )


def test_30hz_control_loop_timing_regression() -> None:
    """1,000 ticks of `ResidualSegmentTracker.compute_step()` must stay well below the 33.3 ms 30 Hz budget."""
    import time

    from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder
    from rbe_501_so101.control.residual_tracker import ResidualSegmentTracker
    from rbe_501_so101.core.enums import RlResidualPhase
    from rbe_501_so101.core.types import RobotState

    class _ZeroPolicy:
        def predict(self, obs: np.ndarray) -> np.ndarray:
            del obs
            return np.zeros(5, dtype=np.float32)

    class _PassThroughShield:
        def project(
            self,
            q_ff: np.ndarray,
            q_cmd: np.ndarray,
            residual_arm_rad: np.ndarray,
            arm_rate_rad: float,
        ) -> tuple[np.ndarray, float]:
            del q_ff, q_cmd, arm_rate_rad
            return residual_arm_rad, 1.0

    tracker = ResidualSegmentTracker(
        pinch_fk=lambda q, *, held=False: np.array([float(q[0]) * 0.1, float(q[1]) * 0.1, 0.50], dtype=float),
        gravity_ff=lambda q, *, scale=1.0: q,
        shield=_PassThroughShield(),
        obs_builder=PickPlaceObsBuilder(history_len=6),
        arm_rate_rad=0.025,
        max_residual_rad=0.10,
    )
    q0 = np.zeros(6, dtype=float)
    q_ref = np.array([0.1, -0.2, 0.3, 0.1, 0.0, 0.0], dtype=float)
    state = RobotState(qpos=q0, qvel=q0, q_cmd=q0, tcp_pos=np.array([0.0, 0.0, 0.50]))
    policy = _ZeroPolicy()
    tracker.reset(q0, q0, policy=policy)

    n_steps = 1000
    t0 = time.perf_counter()
    for step in range(n_steps):
        cmd = tracker.compute_step(
            state=state,
            q_ref=q_ref,
            phase=RlResidualPhase.CARRY,
            phase_progress=step / n_steps,
            is_grasped=True,
            policy=policy,
        )
        assert cmd.delta_arm_rad.shape == (5,)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_ms = elapsed_ms / n_steps
    # 30 Hz period is 33.3 ms; pure tracker step must stay under 2.0 ms/step on average.
    assert mean_ms < 2.0, f"ResidualSegmentTracker step latency regression: {mean_ms:.3f} ms/step"



