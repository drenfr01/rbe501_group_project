"""Repository for loading verified physical-environment settings from setup JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from rbe_501_so101.config import (
    DEFAULT_PHYSICAL_SETUP_FILE,
    PhysicalEnvironmentConfig,
    resolve_project_path,
)
from rbe_501_so101.core.calibration_models import load_physical_setup_file


@runtime_checkable
class PhysicalEnvironmentSource(Protocol):
    """Abstract source returning a validated `PhysicalEnvironmentConfig`."""

    def load(self) -> PhysicalEnvironmentConfig:
        """Load and validate physical desk, cube, and camera configuration."""
        ...


class PhysicalEnvironmentRepository:
    """JSON repository backed by the single verified `physical_setup.json` parser."""

    def __init__(self, path: Path | str = DEFAULT_PHYSICAL_SETUP_FILE) -> None:
        """Store the resolved survey JSON path without performing I/O."""
        self.path = resolve_project_path(path)

    def load(self) -> PhysicalEnvironmentConfig:
        """Parse and validate measured desk/cube geometry via `load_physical_setup_file`."""
        setup = load_physical_setup_file(self.path)
        return PhysicalEnvironmentConfig(
            robot_mount_pos_m=setup.robot_mount_pos_m,
            table_z_base_m=setup.table_z_base_m,
            cube_side_m=setup.cube_side_m,
            setup_path=self.path,
        )
