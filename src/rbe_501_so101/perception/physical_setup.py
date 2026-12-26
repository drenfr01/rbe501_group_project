"""Load measured physical installation geometry; unmeasured templates never become poses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rbe_501_so101.core.calibration_models import (
    PhysicalSetupConfig,
    load_physical_setup_file,
    parse_physical_setup_record,
)
from rbe_501_so101.core.config import MEASURED_SETUP_STATUS
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.perception.calibration import Calibration, CalibrationRepository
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
    base_from_camera: Pose | None = None

    @classmethod
    def load(cls, path: Path, anchor_mode: str = "primary") -> PhysicalSetup:
        """Require measured, verified geometry and a separate physical intrinsic calibration."""
        setup_cfg = load_physical_setup_file(path)
        calibration = CalibrationRepository(setup_cfg.calibration_file).load()
        if list(setup_cfg.resolution_width_height) != [calibration.width, calibration.height]:
            raise ValueError("Setup resolution must match physical intrinsic calibration")
        return cls.from_setup_config(setup_cfg, calibration, anchor_mode)

    @classmethod
    def from_record(cls, record: dict[str, Any], calibration: Calibration, anchor_mode: str) -> PhysicalSetup:
        """Validate surveyed table/tag geometry without any simulated defaults."""
        setup_cfg = parse_physical_setup_record(record)
        return cls.from_setup_config(setup_cfg, calibration, anchor_mode)

    @classmethod
    def from_setup_config(
        cls, setup_cfg: PhysicalSetupConfig, calibration: Calibration, anchor_mode: str
    ) -> PhysicalSetup:
        """Convert a validated `PhysicalSetupConfig` into perception localizer settings."""
        anchors = {0: setup_cfg.base_from_anchor_a}
        if setup_cfg.base_from_anchor_b is not None:
            anchors[6] = setup_cfg.base_from_anchor_b
        if anchor_mode == "joint" and 6 not in anchors:
            raise ValueError("Joint mode requires a measured secondary anchor B transform")
        sizes = dict(setup_cfg.black_square_sizes_m)
        cfg = LocalizationConfig(
            anchors,
            setup_cfg.cube_side_m,
            consistency_m=setup_cfg.anchor_consistency_m,
            destination_offset_m=tuple(setup_cfg.destination_tag_from_cube_center.position),
            anchor_black_sizes_m={i: sizes[i] for i in anchors},
        )
        plane = PlaneConfig(
            table_z_base_m=setup_cfg.table_z_base_m,
            tag_black_m=sizes[1],
            maximum_shape_residual_m=setup_cfg.planar_shape_residual_m,
            anchor_mode=anchor_mode,
            destination_black_m=sizes[7],
        )
        return cls(calibration, cfg, plane, sizes, float(setup_cfg.fps), base_from_camera=setup_cfg.base_from_camera)
