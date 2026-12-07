"""TDD tests for PR 3: domain configs, unified calibration bundle, provenance hashing, and calibration CLIs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_domain_configs_split_and_reexported_identically() -> None:
    """Domain config modules own their respective dataclasses and `rbe_501_so101.config` re-exports them."""
    import rbe_501_so101.config as root_cfg
    from rbe_501_so101.calibration.config import (
        GripperCalibrationConfig,
        HardwareConfig,
        JointMappingEntry,
        MirrorConfig,
        PoseCheckConfig,
        SagCheckConfig,
        SagFitConfig,
    )
    from rbe_501_so101.kinematics.config import IKConfig, PinchIKConfig
    from rbe_501_so101.perception.config import CubeCvConfig, CubeDetectorMode
    from rbe_501_so101.planning.config import PhysicalPickPlaceConfig, PlannerConfig
    from rbe_501_so101.rl.config import (
        RealPickPlaceDynamicsConfig,
        RealPickPlaceRLConfig,
        RealPickPlaceTrainConfig,
        SimAcceptanceGateConfig,
        TrainConfig,
    )
    from rbe_501_so101.safety.config import AnomalyThresholdsConfig, PathCheckConfig, SafetyConfig

    assert root_cfg.IKConfig is IKConfig
    assert root_cfg.PinchIKConfig is PinchIKConfig
    assert root_cfg.SafetyConfig is SafetyConfig
    assert root_cfg.PathCheckConfig is PathCheckConfig
    assert root_cfg.AnomalyThresholdsConfig is AnomalyThresholdsConfig
    assert root_cfg.CubeCvConfig is CubeCvConfig
    assert root_cfg.CubeDetectorMode is CubeDetectorMode
    assert root_cfg.PhysicalPickPlaceConfig is PhysicalPickPlaceConfig
    assert PlannerConfig is PhysicalPickPlaceConfig
    assert root_cfg.HardwareConfig is HardwareConfig
    assert root_cfg.JointMappingEntry is JointMappingEntry
    assert root_cfg.GripperCalibrationConfig is GripperCalibrationConfig
    assert root_cfg.SagCheckConfig is SagCheckConfig
    assert root_cfg.SagFitConfig is SagFitConfig
    assert root_cfg.PoseCheckConfig is PoseCheckConfig
    assert root_cfg.MirrorConfig is MirrorConfig
    assert root_cfg.TrainConfig is TrainConfig
    assert root_cfg.RealPickPlaceRLConfig is RealPickPlaceRLConfig
    assert root_cfg.RealPickPlaceDynamicsConfig is RealPickPlaceDynamicsConfig
    assert root_cfg.RealPickPlaceTrainConfig is RealPickPlaceTrainConfig
    assert root_cfg.SimAcceptanceGateConfig is SimAcceptanceGateConfig


def test_physical_setup_repository_single_verified_parser(tmp_path: Path) -> None:
    """`PhysicalSetupRepository` parses `configs/vision/physical_setup.json` and rejects unverified templates."""
    from rbe_501_so101.calibration.setup import PhysicalSetupRepository

    setup = PhysicalSetupRepository().load()
    assert setup.measurements_verified is True
    assert setup.resolution_width_height == (1920, 1080)
    assert setup.fps == 30
    assert setup.cube_side_m == pytest.approx(0.0254)
    assert setup.table_z_base_m == pytest.approx(0.00491)
    assert setup.table_z_world_m == pytest.approx(0.4775 + 0.00491)
    assert 0 in setup.black_square_sizes_m and 6 in setup.black_square_sizes_m

    # Reject unverified template
    bad_file = tmp_path / "bad_setup.json"
    bad_file.write_text(json.dumps({"status": "TEMPLATE", "measurements_verified": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="status"):
        PhysicalSetupRepository(bad_file).load()


def test_joint_mapping_json_schema_v1_and_repository_round_trip(tmp_path: Path) -> None:
    """`data/calibration/joint_mapping.json` exists in schema v1 and round-trips through `JointMappingRepository`."""
    from rbe_501_so101.calibration.config import HardwareConfig
    from rbe_501_so101.calibration.joint_mapping import (
        JointMappingRepository,
        apply_joint_mapping_to_hardware_config,
        joint_mapping_from_hardware_config,
    )
    from rbe_501_so101.core.config import DEFAULT_JOINT_MAPPING_FILE, resolve_project_path

    default_path = resolve_project_path(DEFAULT_JOINT_MAPPING_FILE)
    assert default_path.exists(), "data/calibration/joint_mapping.json must be exported"

    loaded = JointMappingRepository(default_path).load()
    assert loaded.schema == 1
    assert loaded.position_p_gain == 24
    assert len(loaded.real_half_range_deg) == 5
    assert len(loaded.rest_deg) == 6
    assert set(loaded.joint_map) == {"shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"}

    # Round-trip HardwareConfig <-> JointMappingCalibration
    hw = HardwareConfig()
    assert joint_mapping_from_hardware_config(hw) == loaded
    rebuilt_hw = apply_joint_mapping_to_hardware_config(loaded, hw)
    assert rebuilt_hw == hw

    out_path = tmp_path / "jm.json"
    JointMappingRepository(out_path).save(loaded)
    reloaded = JointMappingRepository(out_path).load()
    assert reloaded == loaded

    # Reject bad schema version
    bad = tmp_path / "bad_jm.json"
    bad.write_text(json.dumps({"schema": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        JointMappingRepository(bad).load()


def test_actuator_calibration_migrated_to_schema_v1_with_p_gain(tmp_path: Path) -> None:
    """`data/calibration/actuator_calibration.json` uses schema v1 with explicit `position_p_gain`."""
    from rbe_501_so101.calibration.actuator import ActuatorCalibrationRepository
    from rbe_501_so101.core.calibration_models import ActuatorCalibrationModel
    from rbe_501_so101.core.config import DEFAULT_CALIBRATION_FILE, resolve_project_path

    path = resolve_project_path(DEFAULT_CALIBRATION_FILE)
    cal = ActuatorCalibrationRepository(path).load()
    assert cal.schema == 1
    assert cal.position_p_gain == 24
    assert len(cal.joints) == 5

    out = tmp_path / "act.json"
    ActuatorCalibrationRepository(out).save(cal)
    assert ActuatorCalibrationRepository(out).load() == cal

    # Strict v1 validation rejects missing position_p_gain on load and save
    bad = tmp_path / "bad_act.json"
    bad.write_text(json.dumps({"schema": 1, "joints": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="position_p_gain"):
        ActuatorCalibrationRepository(bad).load()

    with pytest.raises(ValueError, match="position_p_gain"):
        ActuatorCalibrationRepository(tmp_path / "no_pgain.json").save(
            ActuatorCalibrationModel(joints=cal.joints, position_p_gain=None)
        )


def test_camera_and_gripper_repositories_round_trip_and_validate(tmp_path: Path) -> None:
    """Pure-NumPy camera and gripper repositories load project artifacts, round-trip, and reject invalid files."""
    from rbe_501_so101.calibration.camera import CameraCalibrationRepository
    from rbe_501_so101.calibration.gripper import GripperCalibrationRepository

    cam = CameraCalibrationRepository().load()
    assert (cam.width, cam.height) == (1920, 1080)
    assert cam.camera_matrix.shape == (3, 3)

    cam_out = tmp_path / "cam.json"
    CameraCalibrationRepository(cam_out).save(cam)
    cam_reloaded = CameraCalibrationRepository(cam_out).load()
    assert (cam_reloaded.width, cam_reloaded.height) == (1920, 1080)
    np.testing.assert_allclose(cam_reloaded.camera_matrix, cam.camera_matrix)
    np.testing.assert_allclose(cam_reloaded.dist_coeffs, cam.dist_coeffs)

    bad_cam = tmp_path / "bad_cam.json"
    bad_cam.write_text(json.dumps({"schema": 1, "width": 640, "height": 480, "camera_matrix": [[1]], "dist_coeffs": []}))
    with pytest.raises(ValueError, match="shape"):
        CameraCalibrationRepository(bad_cam).load()

    grip = GripperCalibrationRepository().load()
    assert grip.schema == 1
    assert grip.cube_width_mm == pytest.approx(25.4)
    grip_out = tmp_path / "grip.json"
    GripperCalibrationRepository(grip_out).save(grip)
    assert GripperCalibrationRepository(grip_out).load() == grip

    bad_grip = tmp_path / "bad_grip.json"
    bad_grip.write_text(json.dumps({"schema": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        GripperCalibrationRepository(bad_grip).load()


def test_calibration_bundle_loads_real_files_computes_sha256_and_cross_validates(tmp_path: Path) -> None:
    """`CalibrationBundleRepository` loads all 4 calibrations, records SHA-256 provenance, and cross-validates."""
    from rbe_501_so101.app.wiring import load_calibration_bundle
    from rbe_501_so101.calibration.bundle import CalibrationBundlePaths, CalibrationBundleRepository
    from rbe_501_so101.core.config import (
        DEFAULT_CALIBRATION_FILE,
        DEFAULT_CAMERA_CALIBRATION_FILE,
        DEFAULT_GRIPPER_CALIBRATION_FILE,
        DEFAULT_JOINT_MAPPING_FILE,
        DEFAULT_PHYSICAL_SETUP_FILE,
        resolve_project_path,
    )
    from rbe_501_so101.core.protocols import CalibrationSource

    repo = CalibrationBundleRepository()
    assert isinstance(repo, CalibrationSource)
    bundle = repo.load(require_live_vision=True, require_gripper=True)
    assert bundle.joint_mapping.position_p_gain == bundle.actuator.position_p_gain == 24
    assert bundle.gripper is not None
    assert bundle.camera is not None
    assert len(bundle.provenance.git_commit) >= 7
    assert set(bundle.provenance.file_sha256) == {"setup", "joint_mapping", "actuator", "gripper", "camera"}

    expected_sha = hashlib.sha256(resolve_project_path(DEFAULT_CALIBRATION_FILE).read_bytes()).hexdigest()
    assert bundle.provenance.file_sha256["actuator"] == expected_sha

    # Composition root helper matches repository output
    wired_bundle = load_calibration_bundle(require_live_vision=True, require_gripper=True)
    assert wired_bundle.provenance.file_sha256 == bundle.provenance.file_sha256

    # Optional gripper/camera omitted cleanly when not required
    sim_only = CalibrationBundleRepository(
        CalibrationBundlePaths(gripper=None, camera=None)
    ).load(require_live_vision=False, require_gripper=False)
    assert sim_only.gripper is None and sim_only.camera is None
    assert set(sim_only.provenance.file_sha256) == {"setup", "joint_mapping", "actuator"}

    # Missing required gripper file raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="gripper"):
        CalibrationBundleRepository(
            CalibrationBundlePaths(gripper=tmp_path / "missing_gripper.json")
        ).load(require_gripper=True)

    # Mutate actuator P-gain in a temp copy -> bundle must fail fast!
    bad_act = tmp_path / "actuator_p16.json"
    raw_act = json.loads(resolve_project_path(DEFAULT_CALIBRATION_FILE).read_text(encoding="utf-8"))
    raw_act["position_p_gain"] = 16
    bad_act.write_text(json.dumps(raw_act), encoding="utf-8")
    bad_paths = CalibrationBundlePaths(
        setup=resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE),
        joint_mapping=resolve_project_path(DEFAULT_JOINT_MAPPING_FILE),
        actuator=bad_act,
        gripper=resolve_project_path(DEFAULT_GRIPPER_CALIBRATION_FILE),
        camera=resolve_project_path(DEFAULT_CAMERA_CALIBRATION_FILE),
    )
    with pytest.raises(ValueError, match="P-gain mismatch"):
        CalibrationBundleRepository(bad_paths).load(require_live_vision=True, require_gripper=True)

    # Mutate gripper cube width -> fail fast!
    bad_grip = tmp_path / "grip_30mm.json"
    raw_grip = json.loads(resolve_project_path(DEFAULT_GRIPPER_CALIBRATION_FILE).read_text(encoding="utf-8"))
    raw_grip["cube_width_mm"] = 30.0
    bad_grip.write_text(json.dumps(raw_grip), encoding="utf-8")
    with pytest.raises(ValueError, match="Cube width mismatch"):
        CalibrationBundleRepository(CalibrationBundlePaths(gripper=bad_grip)).load(require_gripper=True)

    # Mutate camera resolution -> fail fast!
    bad_cam = tmp_path / "cam_720p.json"
    raw_cam = json.loads(resolve_project_path(DEFAULT_CAMERA_CALIBRATION_FILE).read_text(encoding="utf-8"))
    raw_cam["intrinsics"]["width"] = 1280
    raw_cam["intrinsics"]["height"] = 720
    bad_cam.write_text(json.dumps(raw_cam), encoding="utf-8")
    with pytest.raises(ValueError, match="Camera resolution mismatch"):
        CalibrationBundleRepository(CalibrationBundlePaths(camera=bad_cam)).load(require_live_vision=True)


def test_consolidated_scripts_calibration_clis_exist_and_duplicate_removed(tmp_path: Path) -> None:
    """Consolidated calibration CLIs live under `scripts/calibration/` and duplicate camera script is removed."""
    expected_scripts = (
        "scripts/calibration/__init__.py",
        "scripts/calibration/camera.py",
        "scripts/calibration/gripper.py",
        "scripts/calibration/joints.py",
        "scripts/calibration/sag.py",
        "scripts/calibration/generate_tags.py",
    )
    for rel in expected_scripts:
        assert (PROJECT_ROOT / rel).exists(), f"Missing consolidated calibration CLI: {rel}"

    assert not (PROJECT_ROOT / "scripts/perception/calibrate_camera.py").exists(), (
        "Duplicate scripts/perception/calibrate_camera.py must be removed"
    )

    from scripts.calibration import camera, generate_tags, gripper, joints, sag

    assert camera.parse_args(["--sweep-focus"]).sweep_focus is True
    assert gripper.parse_args(["--sim"]).sim is True
    assert joints.parse_args(["export"]).command == "export"
    assert sag.parse_args(["collect"]).command == "collect"
    assert generate_tags.parse_args(["--out", str(tmp_path / "tags.pdf")]).out == tmp_path / "tags.pdf"

    exported = joints.export_joint_mapping(tmp_path / "exported_jm.json", p_gain=24)
    assert exported.exists()
    data = json.loads(exported.read_text(encoding="utf-8"))
    assert data["schema"] == 1 and data["position_p_gain"] == 24
