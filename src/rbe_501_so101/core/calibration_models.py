"""Pure-Python + NumPy frozen calibration data models, single setup parser, and validation (Layer 0)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rbe_501_so101.core.config import MEASURED_SETUP_STATUS, SIM_ROBOT_MOUNT_POS_M
from rbe_501_so101.core.geometry import Pose

CALIBRATION_SCHEMA_VERSION = 1
CUBE_WIDTH_TOLERANCE_MM = 0.5
REQUIRED_TAG_DICTIONARY = "DICT_APRILTAG_36h11"
DEFAULT_ANCHOR_CONSISTENCY_M = 0.008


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
    real_half_range_deg: tuple[float, ...]
    rest_deg: tuple[float, ...]
    joint_map: Mapping[str, tuple[float, float]]

    def __post_init__(self) -> None:
        if self.schema != CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"Unsupported joint_mapping schema {self.schema}; expected {CALIBRATION_SCHEMA_VERSION}")
        if self.position_p_gain <= 0:
            raise ValueError(f"position_p_gain must be positive, got {self.position_p_gain}")
        if not self.real_half_range_deg or any(v <= 0.0 for v in self.real_half_range_deg):
            raise ValueError(f"real_half_range_deg values must be positive, got {self.real_half_range_deg}")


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

    def is_cube_grasped(self, measured_pct: float) -> bool:
        """True when the measured jaw opening lies inside the calibrated held-cube band."""
        return self.jaw_cube_min_pct <= measured_pct <= self.jaw_cube_max_pct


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

    def __post_init__(self) -> None:
        """Validate matrix dimensions and store immutable float64 NumPy arrays."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Intrinsics width and height must be positive")
        k_mat = np.asarray(self.camera_matrix, dtype=np.float64).copy()
        if k_mat.shape != (3, 3):
            raise ValueError(f"camera_matrix must be 3x3, got shape {k_mat.shape}")
        dist = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1).copy()
        if dist.size < 4:
            raise ValueError("dist_coeffs must contain at least 4 distortion coefficients")
        k_mat.setflags(write=False)
        dist.setflags(write=False)
        object.__setattr__(self, "camera_matrix", k_mat)
        object.__setattr__(self, "dist_coeffs", dist)

    def k_matrix(self) -> np.ndarray:
        """Return the 3x3 float64 pinhole camera matrix K."""
        return self.camera_matrix.copy()

    def dist_array(self) -> np.ndarray:
        """Return the 1D float64 OpenCV distortion coefficient vector."""
        return self.dist_coeffs.copy()

    def __eq__(self, other: object) -> bool:
        """Value equality supporting NumPy array fields."""
        if not isinstance(other, CameraIntrinsicsModel):
            return NotImplemented
        return (
            self.width == other.width
            and self.height == other.height
            and np.array_equal(self.camera_matrix, other.camera_matrix)
            and np.array_equal(self.dist_coeffs, other.dist_coeffs)
            and self.reprojection_rmse_px == other.reprojection_rmse_px
            and self.num_frames == other.num_frames
            and self.focus == other.focus
            and self.exposure == other.exposure
            and self.device_name == other.device_name
            and self.schema == other.schema
        )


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
    base_from_anchor_b: Pose | None
    destination_tag_from_cube_center: Pose
    tag_dictionary: str
    black_square_sizes_m: Mapping[int, float]
    planar_shape_residual_m: float = 0.003
    anchor_consistency_m: float = DEFAULT_ANCHOR_CONSISTENCY_M
    approximate_camera_position_in_robot_base_m: tuple[float, float, float] | None = None
    base_from_camera: Pose | None = None

    @property
    def table_z_world_m(self) -> float:
        """Desk top Z coordinate in MuJoCo world frame (meters)."""
        return float(self.robot_mount_pos_m[2] + self.table_z_base_m)

    @property
    def cube_side_m(self) -> float:
        """Nominal cube side length in meters (uses height Z dimension)."""
        return float(self.cube_dimensions_m[2])


def load_physical_setup_file(path: Path) -> PhysicalSetupConfig:
    """Load and validate `physical_setup.json` through the single verified parser."""
    record = json.loads(path.read_text(encoding="utf-8"))
    return parse_physical_setup_record(record, base_dir=path.parent)


def parse_physical_setup_record(
    record: Mapping[str, Any], *, base_dir: Path | None = None
) -> PhysicalSetupConfig:
    """Validate and parse a measured `physical_setup.json` mapping into `PhysicalSetupConfig`."""
    _validate_setup_flags(record)
    resolution = _parse_resolution(record)
    fps = _parse_positive_int(record, "fps")
    cal_path = _parse_calibration_path(record, base_dir)
    table_z = _parse_finite_float(record, "table_z_base_m")
    dims = _parse_cube_dimensions(record)
    anchor_a = _parse_required_pose(record, "base_from_anchor_a_4x4")
    anchor_b = (
        _parse_required_pose(record, "base_from_anchor_b_4x4")
        if record.get("base_from_anchor_b_4x4") is not None
        else None
    )
    dest_offset = _parse_destination_offset(record)
    sizes = _parse_black_square_sizes(record, has_anchor_b=anchor_b is not None)
    residual = _parse_positive_float(record.get("planar_shape_residual_m", 0.003), "planar_shape_residual_m")
    anchor_consistency = _parse_positive_float(
        record.get("anchor_consistency_m", DEFAULT_ANCHOR_CONSISTENCY_M),
        "anchor_consistency_m",
    )
    approx_cam = _parse_optional_vec3(record, "approximate_camera_position_in_robot_base_m")
    base_from_cam = (
        _parse_required_pose(record, "base_from_camera_4x4")
        if record.get("base_from_camera_4x4") is not None
        else None
    )
    return PhysicalSetupConfig(
        status=str(record["status"]),
        measurements_verified=True,
        camera_model=str(record.get("camera_model", "")),
        resolution_width_height=resolution,
        fps=fps,
        calibration_file=cal_path,
        robot_mount_pos_m=SIM_ROBOT_MOUNT_POS_M,
        table_z_base_m=table_z,
        cube_dimensions_m=dims,
        base_from_anchor_a=anchor_a,
        base_from_anchor_b=anchor_b,
        destination_tag_from_cube_center=dest_offset,
        tag_dictionary=str(record["tag_dictionary"]),
        black_square_sizes_m=sizes,
        planar_shape_residual_m=residual,
        anchor_consistency_m=anchor_consistency,
        approximate_camera_position_in_robot_base_m=approx_cam,
        base_from_camera=base_from_cam,
    )


def _validate_setup_flags(record: Mapping[str, Any]) -> None:
    """Reject unmeasured templates, unverified tags, or mismatched AprilTag dictionaries."""
    if record.get("status") != MEASURED_SETUP_STATUS:
        raise ValueError(f"Physical setup must have status {MEASURED_SETUP_STATUS}; template is not calibration")
    if record.get("measurements_verified") is not True:
        raise ValueError("Physical setup must have measurements_verified=true")
    if record.get("printed_tag_sheet_verified_against_opencv") is not True:
        raise ValueError("Verify printed tag sheet against OpenCV before localization")
    if record.get("tag_dictionary") != REQUIRED_TAG_DICTIONARY:
        raise ValueError(f"Physical setup must use {REQUIRED_TAG_DICTIONARY}")


def _parse_resolution(record: Mapping[str, Any]) -> tuple[int, int]:
    """Validate `[width, height]` integer camera capture resolution."""
    raw = record.get("resolution_width_height")
    if not isinstance(raw, list) or len(raw) != 2:
        raise ValueError("resolution_width_height must be a 2-element [width, height] list")
    w, h = raw
    if isinstance(w, bool) or isinstance(h, bool) or not isinstance(w, int) or not isinstance(h, int):
        raise ValueError("resolution_width_height entries must be integers")
    if w <= 0 or h <= 0:
        raise ValueError("resolution_width_height entries must be positive")
    return (w, h)


def _parse_positive_int(record: Mapping[str, Any], key: str) -> int:
    """Extract a required positive integer (accepting exact integral floats)."""
    raw = record.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not np.isfinite(raw) or raw <= 0:
        raise ValueError(f"Positive {key} is required")
    return int(raw)


def _parse_finite_float(record: Mapping[str, Any], key: str) -> float:
    """Extract a required finite float field."""
    raw = record.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not np.isfinite(raw):
        raise ValueError(f"Measured finite {key} is required")
    return float(raw)


def _parse_positive_float(raw: Any, key: str) -> float:
    """Validate a positive finite float value."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not np.isfinite(raw) or raw <= 0.0:
        raise ValueError(f"Positive {key} is required")
    return float(raw)


def _parse_calibration_path(record: Mapping[str, Any], base_dir: Path | None) -> Path:
    """Resolve `calibration_file` relative to the setup JSON parent directory."""
    raw = record.get("calibration_file")
    if not isinstance(raw, str) or not raw:
        raise ValueError("Provide calibration_file relative to the physical setup JSON")
    path = Path(raw)
    return (base_dir / path).resolve() if base_dir is not None and not path.is_absolute() else path


def _parse_cube_dimensions(record: Mapping[str, Any]) -> tuple[float, float, float]:
    """Validate positive 3-element cube dimensions in meters."""
    raw = record.get("cube_dimensions_m")
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError("Measured 3-element cube_dimensions_m is required")
    dims = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(dims)) or np.any(dims <= 0.0):
        raise ValueError("Measured positive cube XYZ dimensions in meters are required")
    return (float(dims[0]), float(dims[1]), float(dims[2]))


def _parse_optional_vec3(record: Mapping[str, Any], key: str) -> tuple[float, float, float] | None:
    """Parse an optional finite 3-element coordinate list."""
    raw = record.get(key)
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"{key} must be a 3-element list")
    vals = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"{key} entries must be finite")
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def _parse_required_pose(record: Mapping[str, Any], key: str) -> Pose:
    """Parse a required 4x4 homogeneous transform matrix."""
    raw = record.get(key)
    if raw is None:
        raise ValueError(f"Measured {key} is required")
    return Pose(np.asarray(raw, dtype=float))


def _parse_destination_offset(record: Mapping[str, Any]) -> Pose:
    """Parse destination-tag-to-cube-center offset and require identity rotation."""
    offset = _parse_required_pose(record, "destination_tag_from_cube_center_4x4")
    if not np.allclose(offset.matrix[:3, :3], np.eye(3)):
        raise ValueError("Current destination offset supports translation only; use identity rotation")
    return offset


def _parse_black_square_sizes(record: Mapping[str, Any], *, has_anchor_b: bool) -> dict[int, float]:
    """Parse all measured tag black-square widths and require essential tag IDs."""
    raw_sizes = record.get("black_square_sizes_m")
    if not isinstance(raw_sizes, Mapping):
        raise ValueError("black_square_sizes_m mapping is required")
    required = {0, 1, 7} | ({6} if has_anchor_b else set())
    sizes: dict[int, float] = {}
    for key, val in raw_sizes.items():
        tag_id = int(key)
        sizes[tag_id] = _parse_positive_float(val, f"black_square_sizes_m[{tag_id}]")
    missing = sorted(required - set(sizes))
    if missing:
        raise ValueError(f"Measured positive black-square size required for tags {missing}")
    return sizes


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
