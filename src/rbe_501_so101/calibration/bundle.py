"""Unified calibration bundle loader with SHA-256 provenance and fail-fast cross-validation."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rbe_501_so101.calibration.actuator import ActuatorCalibrationRepository
from rbe_501_so101.calibration.camera import CameraCalibrationRepository
from rbe_501_so101.calibration.gripper import GripperCalibrationRepository
from rbe_501_so101.calibration.joint_mapping import JointMappingRepository
from rbe_501_so101.calibration.setup import PhysicalSetupRepository
from rbe_501_so101.core.calibration_models import (
    CalibrationProvenance,
    CameraIntrinsicsModel,
    GripperCalibrationModel,
    RobotCalibrationBundle,
)
from rbe_501_so101.core.config import (
    DEFAULT_CALIBRATION_FILE,
    DEFAULT_CAMERA_CALIBRATION_FILE,
    DEFAULT_GRIPPER_CALIBRATION_FILE,
    DEFAULT_JOINT_MAPPING_FILE,
    DEFAULT_PHYSICAL_SETUP_FILE,
    PROJECT_ROOT,
    resolve_project_path,
)


@dataclass(frozen=True)
class CalibrationBundlePaths:
    """Resolved file locations for all artifacts in a `RobotCalibrationBundle`."""

    setup: Path = resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE)
    joint_mapping: Path = resolve_project_path(DEFAULT_JOINT_MAPPING_FILE)
    actuator: Path = resolve_project_path(DEFAULT_CALIBRATION_FILE)
    gripper: Path | None = resolve_project_path(DEFAULT_GRIPPER_CALIBRATION_FILE)
    camera: Path | None = resolve_project_path(DEFAULT_CAMERA_CALIBRATION_FILE)


class CalibrationBundleRepository:
    """Implements `CalibrationSource`: loads, hashes, and cross-validates all calibration files."""

    def __init__(self, paths: CalibrationBundlePaths = CalibrationBundlePaths()) -> None:
        """Store artifact paths without performing disk I/O."""
        self.paths = paths

    def load(
        self,
        *,
        require_live_vision: bool = False,
        require_gripper: bool = False,
    ) -> RobotCalibrationBundle:
        """Load every configured calibration artifact, hash each file, and validate consistency."""
        setup_path = resolve_project_path(self.paths.setup)
        joint_path = resolve_project_path(self.paths.joint_mapping)
        actuator_path = resolve_project_path(self.paths.actuator)

        setup = PhysicalSetupRepository(setup_path).load()
        joint_mapping = JointMappingRepository(joint_path).load()
        actuator = ActuatorCalibrationRepository(actuator_path).load()
        gripper, gripper_resolved = _load_optional_gripper(self.paths.gripper, require_gripper)
        camera, camera_resolved = _load_optional_camera(self.paths.camera, require_live_vision)

        hashes = _hash_loaded_files(
            {
                "setup": setup_path,
                "joint_mapping": joint_path,
                "actuator": actuator_path,
                **({"gripper": gripper_resolved} if gripper_resolved is not None else {}),
                **({"camera": camera_resolved} if camera_resolved is not None else {}),
            }
        )
        bundle = RobotCalibrationBundle(
            setup=setup,
            joint_mapping=joint_mapping,
            actuator=actuator,
            gripper=gripper,
            camera=camera,
            provenance=CalibrationProvenance(git_commit=_git_head_sha(), file_sha256=hashes),
        )
        bundle.validate_consistency(require_live_vision=require_live_vision, require_gripper=require_gripper)
        return bundle


def _load_optional_gripper(path: Path | None, required: bool) -> tuple[GripperCalibrationModel | None, Path | None]:
    """Load gripper calibration if configured and present (or raise when required)."""
    if path is None:
        return None, None
    resolved = resolve_project_path(path)
    if not resolved.exists():
        if required:
            raise FileNotFoundError(f"Required gripper calibration file not found: {resolved}")
        return None, None
    return GripperCalibrationRepository(resolved).load(), resolved


def _load_optional_camera(path: Path | None, required: bool) -> tuple[CameraIntrinsicsModel | None, Path | None]:
    """Load camera intrinsics if configured and present (or raise when required)."""
    if path is None:
        return None, None
    resolved = resolve_project_path(path)
    if not resolved.exists():
        if required:
            raise FileNotFoundError(f"Required camera calibration file not found: {resolved}")
        return None, None
    return CameraCalibrationRepository(resolved).load(), resolved


def _hash_loaded_files(files: dict[str, Path]) -> dict[str, str]:
    """Return SHA-256 hex digests for every loaded calibration file."""
    return {label: hashlib.sha256(path.read_bytes()).hexdigest() for label, path in files.items()}


def _git_head_sha() -> str:
    """Return current git HEAD commit hash, or `'unknown'` outside a git worktree."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"
