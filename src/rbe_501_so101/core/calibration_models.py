"""Pure-Python + NumPy frozen calibration data models and cross-file validation (Layer 0)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rbe_501_so101.core.geometry import Pose

CALIBRATION_SCHEMA_VERSION = 1
CUBE_WIDTH_TOLERANCE_MM = 0.5


@dataclass(frozen=True)
class CalibrationProvenance:
    """Reproducibility metadata stamped into every trial and training run artifact."""

    git_commit: str
    file_sha256: Mapping[str, str]


@dataclass(frozen=True)
class JointMappingCalibration:
    """Versioned schema-v1 physical-to-sim joint mapping calibration."""

    schema: int
    robot_id: str
    position_p_gain: int
    real_half_range_deg: float
    rest_deg: tuple[float, ...]
    joint_map: Mapping[str, tuple[float, float]]

    def __post_init__(self) -> None:
        if self.schema != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported joint_mapping schema {self.schema}; expected {CALIBRATION_SCHEMA_VERSION}")
        if self.position_p_gain <= 0:
            raise ValueError(f"position_p_gain must be positive, got {self.position_p_gain}")
        if self.real_half_range_deg <= 0.0:
            raise ValueError(f"real_half_range_deg must be positive, got {self.real_half_range_deg}")


@dataclass(frozen=True)
class JointActuatorCalibration:
    """Identified actuator stiffness and stiction parameters for one arm joint."""

    joint: str
    kp_nm_per_rad: float | None = None
    frictionloss_nm: float | None = None
    kp_assumed: bool = False
    stiction_half_band_rad: float | None = None
    stiction_load_slope_rad_per_nm: float | None = None


@dataclass(frozen=True)
class ActuatorCalibrationModel:
    """Versioned schema-v1 actuator stiffness and stiction calibration data."""

    joints: tuple[JointActuatorCalibration, ...]
    source: str = ""
    schema: int = CALIBRATION_SCHEMA_VERSION
    position_p_gain: int | None = None


@dataclass(frozen=True)
class PassiveJawSample:
    """One passive (torque-off) jaw calibration reading against a known gap."""

    label: str
    gap_mm: float
    position_pct: float


@dataclass(frozen=True)
class PoweredGraspStep:
    """One powered torque-on pinch step on the physical cube."""

    cmd_pct: float
    measured_pct: float
    mean_load_fraction: float
    max_load_fraction: float
    held_firmly: bool


@dataclass(frozen=True)
class GripperCalibrationModel:
    """Validated Rung 0 gripper calibration artifact."""

    robot_id: str
    cube_width_mm: float
    empty_closed_pct: float
    cube_contact_pct: float
    full_open_pct: float
    open_cmd_pct: float
    grasp_cmd_pct: float
    held_cube_measured_pct: float
    empty_at_grasp_cmd_pct: float
    jaw_cube_min_pct: float
    jaw_cube_max_pct: float
    max_hold_load_fraction: float
    passive_samples: tuple[PassiveJawSample, ...]
    powered_steps: tuple[PoweredGraspStep, ...]
    schema: int = CALIBRATION_SCHEMA_VERSION


@dataclass(frozen=True)
class CameraIntrinsicsModel:
    """Persisted OpenCV pinhole camera intrinsics and distortion model."""

    width: int
    height: int
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    reprojection_rmse_px: float
    num_frames: int
    focus: int | None = None
    exposure: float | None = None
    device_name: str = ""
    schema: int = CALIBRATION_SCHEMA_VERSION


@dataclass(frozen=True)
class PhysicalSetupConfig:
    """Unified, verified physical desk, camera stream, cube, and anchor geometry."""

    status: str
    measurements_verified: bool
    camera_model: str
    resolution_width_height: tuple[int, int]
    fps: int
    calibration_file: Path
    robot_mount_pos_m: tuple[float, float, float]
    table_z_base_m: float
    cube_dimensions_m: tuple[float, float, float]
    base_from_anchor_a: Pose
    base_from_anchor_b: Pose
    destination_tag_from_cube_center: Pose
    tag_dictionary: str
    black_square_sizes_m: Mapping[int, float]
    planar_shape_residual_m: float = 0.003

    @property
    def table_z_world_m(self) -> float:
        """Desk top Z coordinate in MuJoCo world frame (meters)."""
        return float(self.robot_mount_pos_m[2] + self.table_z_base_m)

    @property
    def cube_side_m(self) -> float:
        """Nominal cube side length in meters."""
        return float(self.cube_dimensions_m[0])


@dataclass(frozen=True)
class RobotCalibrationBundle:
    """Validated snapshot of all physical calibrations required before training or hardware motion."""

    setup: PhysicalSetupConfig
    joint_mapping: JointMappingCalibration
    actuator: ActuatorCalibrationModel
    gripper: GripperCalibrationModel | None
    camera: CameraIntrinsicsModel | None
    provenance: CalibrationProvenance

    def validate_consistency(self, *, require_live_vision: bool, require_gripper: bool) -> None:
        """Fail fast on cross-file mismatches before torque is enabled or training starts."""
        self._validate_schemas()
        self._validate_p_gain()
        self._validate_gripper(require_gripper)
        self._validate_camera(require_live_vision)

    def _validate_schemas(self) -> None:
        """Verify all loaded calibration artifacts use supported schema versions."""
        if self.joint_mapping.schema != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported joint_mapping schema: {self.joint_mapping.schema}")
        if self.actuator.schema != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported actuator calibration schema: {self.actuator.schema}")
        if self.gripper is not None and self.gripper.schema != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported gripper calibration schema: {self.gripper.schema}")
        if self.camera is not None and self.camera.schema != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported camera calibration schema: {self.camera.schema}")

    def _validate_p_gain(self) -> None:
        """Ensure actuator stiffness calibration matches the active servo P_Coefficient."""
        if self.actuator.position_p_gain is None:
            raise ValueError("actuator_calibration.json is missing required `position_p_gain` (schema v1)")
        if self.actuator.position_p_gain != self.joint_mapping.position_p_gain:
            raise ValueError(
                f"P-gain mismatch: actuator calibration has position_p_gain={self.actuator.position_p_gain}, "
                f"but joint_mapping has position_p_gain={self.joint_mapping.position_p_gain}"
            )

    def _validate_gripper(self, require_gripper: bool) -> None:
        """Verify gripper calibration presence and cube-width match with `physical_setup.json`."""
        if self.gripper is None:
            if require_gripper:
                raise ValueError("Gripper calibration is required for live manipulation")
            return
        setup_mm = self.setup.cube_side_m * 1000.0
        if abs(self.gripper.cube_width_mm - setup_mm) > CUBE_WIDTH_TOLERANCE_MM:
            raise ValueError(
                f"Cube width mismatch: gripper calibrated for {self.gripper.cube_width_mm:.2f} mm, "
                f"but physical_setup.json specifies {setup_mm:.2f} mm"
            )

    def _validate_camera(self, require_live_vision: bool) -> None:
        """Verify camera intrinsics presence and resolution match with `physical_setup.json`."""
        if self.camera is None:
            if require_live_vision:
                raise ValueError("Camera intrinsics calibration is required for live vision")
            return
        expected = self.setup.resolution_width_height
        actual = (self.camera.width, self.camera.height)
        if actual != expected:
            raise ValueError(
                f"Camera resolution mismatch: intrinsics are {actual}, but physical_setup.json expects {expected}"
            )
