"""Strict schema-v1 repository for actuator stiffness and stiction calibration."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rbe_501_so101.core.calibration_models import (
    CALIBRATION_SCHEMA_VERSION,
    ActuatorCalibrationModel,
    JointActuatorCalibration,
)
from rbe_501_so101.core.config import DEFAULT_CALIBRATION_FILE, resolve_project_path


class ActuatorCalibrationRepository:
    """JSON repository enforcing schema-v1 actuator calibration with required `position_p_gain`."""

    def __init__(self, path: Path | str = DEFAULT_CALIBRATION_FILE) -> None:
        """Store the resolved actuator calibration JSON path without performing I/O."""
        self.path = resolve_project_path(path)

    def load(self) -> ActuatorCalibrationModel:
        """Load and strictly validate schema-v1 `actuator_calibration.json`."""
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return _parse_actuator_calibration(raw)

    def save(self, calibration: ActuatorCalibrationModel) -> Path:
        """Persist a schema-v1 `ActuatorCalibrationModel` to disk."""
        _validate_model_for_save(calibration)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(calibration), indent=2) + "\n", encoding="utf-8")
        return self.path


def _parse_actuator_calibration(raw: dict[str, Any]) -> ActuatorCalibrationModel:
    """Validate schema version, `position_p_gain`, and per-joint records."""
    schema = raw.get("schema")
    if schema != CALIBRATION_SCHEMA_VERSION:
        raise ValueError(f"actuator_calibration.json requires schema={CALIBRATION_SCHEMA_VERSION}, got {schema!r}")
    p_gain = raw.get("position_p_gain")
    if isinstance(p_gain, bool) or not isinstance(p_gain, int) or p_gain <= 0:
        raise ValueError(
            f"actuator_calibration.json requires positive integer position_p_gain, got {p_gain!r}"
        )
    raw_joints = raw.get("joints")
    if not isinstance(raw_joints, list) or not raw_joints:
        raise ValueError("actuator_calibration.json requires a non-empty `joints` list")
    joints = tuple(JointActuatorCalibration(**entry) for entry in raw_joints)
    return ActuatorCalibrationModel(
        joints=joints,
        source=str(raw.get("source", "")),
        schema=schema,
        position_p_gain=p_gain,
    )


def _validate_model_for_save(calibration: ActuatorCalibrationModel) -> None:
    """Refuse to persist unversioned or P-gain-less actuator calibrations."""
    if calibration.schema != CALIBRATION_SCHEMA_VERSION:
        raise ValueError(f"Expected schema={CALIBRATION_SCHEMA_VERSION}, got {calibration.schema}")
    if calibration.position_p_gain is None or calibration.position_p_gain <= 0:
        raise ValueError("position_p_gain must be a positive integer before saving schema-v1 calibration")
