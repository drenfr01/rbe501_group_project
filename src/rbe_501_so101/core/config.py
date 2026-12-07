"""Project path resolution and shared physical constants (Layer 0, pure stdlib)."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

ENCODER_COUNTS_PER_REV = 4096
DEFAULT_PHYSICAL_SETUP_FILE = "configs/vision/physical_setup.json"
DEFAULT_CALIBRATION_FILE = "data/calibration/actuator_calibration.json"
DEFAULT_JOINT_MAPPING_FILE = "data/calibration/joint_mapping.json"
DEFAULT_GRIPPER_CALIBRATION_FILE = "data/calibration/gripper_calibration.json"
DEFAULT_CAMERA_CALIBRATION_FILE = "data/calibration/camera_calibration.json"
MEASURED_SETUP_STATUS = "MEASURED_FOR_LOCALIZATION_VALIDATION"

# Nominal MuJoCo model geometry (models/so101/so101.xml) shared across sim configs.
SIM_ROBOT_MOUNT_POS_M: tuple[float, float, float] = (-0.20, 0.0, 0.4775)
SIM_TABLE_Z_WORLD_M: float = 0.475
SIM_TABLE_Z_BASE_M: float = SIM_TABLE_Z_WORLD_M - SIM_ROBOT_MOUNT_POS_M[2]
SIM_CUBE_SIDE_M: float = 0.025
SIM_PAN_AXIS_XY: tuple[float, float] = (-0.1611647, 0.0)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve `path` relative to `PROJECT_ROOT` unless it is already absolute."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
