"""Load measured physical installation geometry; unmeasured templates never become poses."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rbe_501_so101.config import MEASURED_SETUP_STATUS
from rbe_501_so101.perception.calibration import Calibration, CalibrationRepository
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import LocalizationConfig
from rbe_501_so101.perception.planar import PlaneConfig

MEASURED_STATUS = MEASURED_SETUP_STATUS


@dataclass(frozen=True)
class PhysicalSetup:
    """Read-only physical perception configuration; no robot connection or command interface."""

    calibration: Calibration
    localization: LocalizationConfig
    plane: PlaneConfig
    sizes: dict[int, float]
    fps: float

    @classmethod
    def load(cls, path: Path, anchor_mode: str = "primary") -> "PhysicalSetup":
        """Require measured, verified geometry and a separate physical intrinsic calibration."""
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != MEASURED_STATUS:
            raise ValueError(f"Physical setup must have status {MEASURED_STATUS}; template is not calibration")
        if record.get("measurements_verified") is not True or record.get("printed_tag_sheet_verified_against_opencv") is not True:
            raise ValueError("Verify actual printed tags and installation measurements before localization")
        if record.get("tag_dictionary") != "DICT_APRILTAG_36h11":
            raise ValueError("Physical setup must use DICT_APRILTAG_36h11")
        value = record.get("calibration_file")
        if not isinstance(value, str) or not value:
            raise ValueError("Provide calibration_file relative to the physical setup JSON")
        calibration = CalibrationRepository(path.parent / value).load()
        resolution = record.get("resolution_width_height")
        if resolution != [calibration.width, calibration.height]:
            raise ValueError("Setup resolution must match physical intrinsic calibration")
        return cls.from_record(record, calibration, anchor_mode)

    @classmethod
    def from_record(cls, record: dict, calibration: Calibration, anchor_mode: str) -> "PhysicalSetup":
        """Validate surveyed table/tag geometry without any simulated defaults."""
        anchors = {0: required_pose(record, "base_from_anchor_a_4x4")}
        if record.get("base_from_anchor_b_4x4") is not None:
            anchors[6] = required_pose(record, "base_from_anchor_b_4x4")
        if anchor_mode == "joint" and 6 not in anchors:
            raise ValueError("Joint mode requires a measured secondary anchor B transform")
        required = {0, 1, 7} | ({6} if 6 in anchors else set())
        raw_sizes = record.get("black_square_sizes_m", {})
        sizes = {}
        for tag_id in required:
            value = raw_sizes.get(str(tag_id)) if isinstance(raw_sizes, dict) else None
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Measured positive black-square size required for tag {tag_id}")
            sizes[tag_id] = float(value)
        dimensions = np.asarray(record["cube_dimensions_m"], dtype=float)
        if dimensions.shape != (3,) or not np.all(np.isfinite(dimensions)) or np.any(dimensions <= 0):
            raise ValueError("Measured positive cube XYZ dimensions in meters are required")
        table = record.get("table_z_base_m")
        if not isinstance(table, (int, float)) or not np.isfinite(table):
            raise ValueError("Measured table_z_base_m is required; base Z must be table-normal")
        offset = required_pose(record, "destination_tag_from_cube_center_4x4")
        if not np.allclose(offset.matrix[:3, :3], np.eye(3)):
            raise ValueError("Current destination offset supports translation only; use identity rotation")
        cfg = LocalizationConfig(anchors, float(dimensions[2]), destination_offset_m=tuple(offset.position),
                                 anchor_black_sizes_m={i: sizes[i] for i in anchors})
        residual = record.get("planar_shape_residual_m", PlaneConfig().maximum_shape_residual_m)
        if not isinstance(residual, (int, float)) or not np.isfinite(residual) or residual <= 0:
            raise ValueError("Positive planar_shape_residual_m is required when specified")
        plane = PlaneConfig(table_z_base_m=float(table), tag_black_m=sizes[1],
                            maximum_shape_residual_m=float(residual), anchor_mode=anchor_mode,
                            destination_black_m=sizes[7])
        fps = record.get("fps")
        if not isinstance(fps, (int, float)) or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Positive capture fps is required")
        return cls(calibration, cfg, plane, sizes, float(fps))


def required_pose(record: dict, key: str) -> Pose:
    """Name the missing survey entry rather than accepting null as an identity transform."""
    if record.get(key) is None:
        raise ValueError(f"Measured {key} is required")
    return Pose(np.asarray(record[key], dtype=float))
