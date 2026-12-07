"""Schema-v1 repository for Rung 0 gripper calibration (`gripper_calibration.json`)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rbe_501_so101.core.calibration_models import (
    CALIBRATION_SCHEMA_VERSION,
    GripperCalibrationModel,
    PassiveJawSample,
    PoweredGraspStep,
)
from rbe_501_so101.core.config import DEFAULT_GRIPPER_CALIBRATION_FILE, resolve_project_path


class GripperCalibrationRepository:
    """JSON repository for schema-v1 `gripper_calibration.json` artifacts."""

    def __init__(self, path: Path | str = DEFAULT_GRIPPER_CALIBRATION_FILE) -> None:
        """Store the resolved gripper calibration JSON path without performing I/O."""
        self.path = resolve_project_path(path)

    def load(self) -> GripperCalibrationModel:
        """Load and validate a schema-v1 gripper calibration file."""
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return _parse_gripper_calibration(raw)

    def save(self, calibration: GripperCalibrationModel) -> Path:
        """Persist a schema-v1 `GripperCalibrationModel` to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(calibration), indent=2) + "\n", encoding="utf-8")
        return self.path


def _parse_gripper_calibration(raw: dict[str, Any]) -> GripperCalibrationModel:
    """Validate schema version and parse passive/powered jaw samples."""
    schema = raw.get("schema")
    if schema != CALIBRATION_SCHEMA_VERSION:
        raise ValueError(f"gripper_calibration.json requires schema={CALIBRATION_SCHEMA_VERSION}, got {schema!r}")
    passive = tuple(
        PassiveJawSample(label=str(s["label"]), gap_mm=float(s["gap_mm"]), position_pct=float(s["position_pct"]))
        for s in raw.get("passive_samples", [])
    )
    powered = tuple(
        PoweredGraspStep(
            cmd_pct=float(s["cmd_pct"]),
            measured_pct=float(s["measured_pct"]),
            mean_load_fraction=float(s["mean_load_fraction"]),
            max_load_fraction=float(s["max_load_fraction"]),
            held_firmly=bool(s["held_firmly"]),
        )
        for s in raw.get("powered_steps", [])
    )
    return GripperCalibrationModel(
        robot_id=str(raw["robot_id"]),
        cube_width_mm=float(raw["cube_width_mm"]),
        empty_closed_pct=float(raw["empty_closed_pct"]),
        cube_contact_pct=float(raw["cube_contact_pct"]),
        full_open_pct=float(raw["full_open_pct"]),
        open_cmd_pct=float(raw["open_cmd_pct"]),
        grasp_cmd_pct=float(raw["grasp_cmd_pct"]),
        held_cube_measured_pct=float(raw["held_cube_measured_pct"]),
        empty_at_grasp_cmd_pct=float(raw["empty_at_grasp_cmd_pct"]),
        jaw_cube_min_pct=float(raw["jaw_cube_min_pct"]),
        jaw_cube_max_pct=float(raw["jaw_cube_max_pct"]),
        max_hold_load_fraction=float(raw["max_hold_load_fraction"]),
        passive_samples=passive,
        powered_steps=powered,
        schema=schema,
    )
