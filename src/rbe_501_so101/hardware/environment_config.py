"""Repository for loading verified physical-environment settings from setup JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from rbe_501_so101.config import (
    DEFAULT_PHYSICAL_SETUP_FILE,
    MEASURED_SETUP_STATUS,
    PhysicalEnvironmentConfig,
    resolve_project_path,
)


@runtime_checkable
class PhysicalEnvironmentSource(Protocol):
    """Abstract source returning a validated `PhysicalEnvironmentConfig`."""

    def load(self) -> PhysicalEnvironmentConfig:
        """Load and validate physical desk, cube, and camera configuration."""
        ...


class PhysicalEnvironmentRepository:
    """JSON repository backed by a verified `physical_setup.json` survey file."""

    def __init__(self, path: Path | str = DEFAULT_PHYSICAL_SETUP_FILE) -> None:
        """Store the resolved survey JSON path without performing I/O."""
        self.path = resolve_project_path(path)

    def load(self) -> PhysicalEnvironmentConfig:
        """Parse and validate measured desk/cube geometry from the JSON record."""
        record = json.loads(self.path.read_text(encoding="utf-8"))
        _validate_measured_record(record)
        table_z_base_m = _require_finite_float(record, "table_z_base_m")
        cube_side_m = _require_cube_side_m(record)
        return PhysicalEnvironmentConfig(
            table_z_base_m=table_z_base_m,
            cube_side_m=cube_side_m,
            setup_path=self.path,
        )


def _validate_measured_record(record: dict[str, object]) -> None:
    """Reject unmeasured templates or unverified setup files."""
    if record.get("status") != MEASURED_SETUP_STATUS:
        raise ValueError(f"Physical setup must have status {MEASURED_SETUP_STATUS}")
    if record.get("measurements_verified") is not True:
        raise ValueError("Physical setup must have measurements_verified=true")


def _require_finite_float(record: dict[str, object], key: str) -> float:
    """Extract a required finite float field from a setup JSON mapping."""
    value = record.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f"Measured finite {key} is required")
    return float(value)


def _require_cube_side_m(record: dict[str, object]) -> float:
    """Extract cube height/side length from `cube_dimensions_m`."""
    raw = record.get("cube_dimensions_m")
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError("Measured 3-element cube_dimensions_m is required")
    dims = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(dims)) or np.any(dims <= 0.0):
        raise ValueError("cube_dimensions_m values must be finite and positive")
    return float(dims[2])
