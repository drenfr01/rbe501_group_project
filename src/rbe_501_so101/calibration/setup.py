"""Single verified repository for `configs/vision/physical_setup.json`."""

from __future__ import annotations

from pathlib import Path

from rbe_501_so101.core.calibration_models import PhysicalSetupConfig, load_physical_setup_file
from rbe_501_so101.core.config import DEFAULT_PHYSICAL_SETUP_FILE, resolve_project_path


class PhysicalSetupRepository:
    """Repository loading and validating measured physical installation geometry."""

    def __init__(self, path: Path | str = DEFAULT_PHYSICAL_SETUP_FILE) -> None:
        """Store the resolved `physical_setup.json` path without performing I/O."""
        self.path = resolve_project_path(path)

    def load(self) -> PhysicalSetupConfig:
        """Parse and validate `physical_setup.json` via the single verified parser."""
        return load_physical_setup_file(self.path)
