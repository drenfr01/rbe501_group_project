"""Composition Root wiring helpers constructing concrete adapters and injecting protocols."""

from __future__ import annotations

from pathlib import Path

from rbe_501_so101.calibration.bundle import CalibrationBundlePaths, CalibrationBundleRepository
from rbe_501_so101.config import (
    DEFAULT_CALIBRATION_FILE,
    DEFAULT_CAMERA_CALIBRATION_FILE,
    DEFAULT_GRIPPER_CALIBRATION_FILE,
    DEFAULT_JOINT_MAPPING_FILE,
    DEFAULT_PHYSICAL_SETUP_FILE,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    resolve_project_path,
)
from rbe_501_so101.core.calibration_models import RobotCalibrationBundle
from rbe_501_so101.core.protocols import AbortToken, TimeScaler
from rbe_501_so101.core.types import JointLimits
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.planning.planner import PhysicalTrajectoryPlanner
from rbe_501_so101.safety.abort import (
    CompositeAbortToken,
    KeyAbortToken,
    KeyPoller,
    NoOpAbortToken,
    SignalAbortToken,
)
from rbe_501_so101.safety.monitor import SafetyMonitor


def load_calibration_bundle(
    *,
    setup_path: Path | str = DEFAULT_PHYSICAL_SETUP_FILE,
    joint_mapping_path: Path | str = DEFAULT_JOINT_MAPPING_FILE,
    actuator_path: Path | str = DEFAULT_CALIBRATION_FILE,
    gripper_path: Path | str | None = DEFAULT_GRIPPER_CALIBRATION_FILE,
    camera_path: Path | str | None = DEFAULT_CAMERA_CALIBRATION_FILE,
    require_live_vision: bool = False,
    require_gripper: bool = False,
) -> RobotCalibrationBundle:
    """Load, hash, and cross-validate the full `RobotCalibrationBundle` before startup."""
    paths = CalibrationBundlePaths(
        setup=resolve_project_path(setup_path),
        joint_mapping=resolve_project_path(joint_mapping_path),
        actuator=resolve_project_path(actuator_path),
        gripper=None if gripper_path is None else resolve_project_path(gripper_path),
        camera=None if camera_path is None else resolve_project_path(camera_path),
    )
    return CalibrationBundleRepository(paths).load(
        require_live_vision=require_live_vision,
        require_gripper=require_gripper,
    )


def build_physical_planner(
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    calibration_path: str | None = DEFAULT_CALIBRATION_FILE,
    joint_limits: JointLimits | None = None,
    scaler: TimeScaler | None = None,
) -> PhysicalTrajectoryPlanner:
    """Wire a `PhysicalTrajectoryPlanner` with a dedicated shifted-table `SafetyMonitor`."""
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    safety = SafetyMonitor(model, ids, sim_cfg, env_cfg.safety_config(manipulation=True))
    return PhysicalTrajectoryPlanner.from_environment(
        env_cfg,
        cfg,
        calibration_path=calibration_path,
        joint_limits=joint_limits,
        scaler=scaler,
        safety=safety,
    )


def build_sim_abort_token() -> AbortToken:
    """Return a no-op abort token for simulated dry runs and unit tests."""
    return NoOpAbortToken()


def build_live_abort_token(keys: KeyPoller | None = None) -> tuple[AbortToken, SignalAbortToken]:
    """Build a cooperative live abort token combining OS signals with optional keyboard polling."""
    sig_token = SignalAbortToken()
    tokens: list[AbortToken] = [sig_token]
    if keys is not None:
        tokens.append(KeyAbortToken(keys))
    return CompositeAbortToken(tuple(tokens)), sig_token
