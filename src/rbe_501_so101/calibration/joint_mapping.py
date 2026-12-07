"""Versioned repository for physical-to-sim joint mapping calibration (`joint_mapping.json`)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from rbe_501_so101.calibration.config import HardwareConfig, JointMappingEntry
from rbe_501_so101.core.calibration_models import CALIBRATION_SCHEMA_VERSION, JointMappingCalibration
from rbe_501_so101.core.config import DEFAULT_JOINT_MAPPING_FILE, SimConfig, resolve_project_path


class JointMappingRepository:
    """JSON repository for schema-v1 `joint_mapping.json` calibration files."""

    def __init__(self, path: Path | str = DEFAULT_JOINT_MAPPING_FILE) -> None:
        """Store the resolved `joint_mapping.json` path without performing I/O."""
        self.path = resolve_project_path(path)

    def load(self) -> JointMappingCalibration:
        """Load and validate schema-v1 joint mapping parameters from disk."""
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return _parse_joint_mapping(raw)

    def save(self, calibration: JointMappingCalibration) -> Path:
        """Persist a validated schema-v1 `JointMappingCalibration` to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": calibration.schema,
            "robot_id": calibration.robot_id,
            "position_p_gain": calibration.position_p_gain,
            "real_half_range_deg": list(calibration.real_half_range_deg),
            "rest_deg": list(calibration.rest_deg),
            "joint_map": {k: [float(v[0]), float(v[1])] for k, v in calibration.joint_map.items()},
        }
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return self.path


def joint_mapping_from_hardware_config(
    hw_cfg: HardwareConfig, sim_cfg: SimConfig = SimConfig()
) -> JointMappingCalibration:
    """Export the calibrated fields of `HardwareConfig` into a schema-v1 `JointMappingCalibration`."""
    mapping = {
        joint: (float(entry.sign), float(entry.offset_rad))
        for joint, entry in zip(sim_cfg.arm_joints, hw_cfg.joint_map, strict=True)
    }
    return JointMappingCalibration(
        schema=CALIBRATION_SCHEMA_VERSION,
        robot_id=hw_cfg.robot_id,
        position_p_gain=hw_cfg.position_p_gain,
        real_half_range_deg=hw_cfg.real_half_range_deg,
        rest_deg=hw_cfg.rest_deg,
        joint_map=mapping,
    )


def apply_joint_mapping_to_hardware_config(
    calibration: JointMappingCalibration,
    base: HardwareConfig = HardwareConfig(),
    sim_cfg: SimConfig = SimConfig(),
) -> HardwareConfig:
    """Return a `HardwareConfig` updated with fields from `JointMappingCalibration`."""
    entries = tuple(
        JointMappingEntry(sign=float(calibration.joint_map[j][0]), offset_rad=float(calibration.joint_map[j][1]))
        for j in sim_cfg.arm_joints
    )
    return replace(
        base,
        robot_id=calibration.robot_id,
        position_p_gain=calibration.position_p_gain,
        real_half_range_deg=calibration.real_half_range_deg,
        rest_deg=calibration.rest_deg,
        joint_map=entries,
    )


def _parse_joint_mapping(raw: dict[str, Any]) -> JointMappingCalibration:
    """Validate required schema-v1 fields of `joint_mapping.json`."""
    schema = raw.get("schema")
    if schema != CALIBRATION_SCHEMA_VERSION:
        raise ValueError(f"joint_mapping.json requires schema={CALIBRATION_SCHEMA_VERSION}, got {schema!r}")
    p_gain = raw.get("position_p_gain")
    if isinstance(p_gain, bool) or not isinstance(p_gain, int) or p_gain <= 0:
        raise ValueError(f"joint_mapping.json requires positive integer position_p_gain, got {p_gain!r}")
    raw_map = raw.get("joint_map")
    if not isinstance(raw_map, dict) or not raw_map:
        raise ValueError("joint_mapping.json requires a non-empty joint_map dictionary")
    joint_map = {str(k): (float(v[0]), float(v[1])) for k, v in raw_map.items()}
    return JointMappingCalibration(
        schema=schema,
        robot_id=str(raw["robot_id"]),
        position_p_gain=p_gain,
        real_half_range_deg=tuple(float(x) for x in raw["real_half_range_deg"]),
        rest_deg=tuple(float(x) for x in raw["rest_deg"]),
        joint_map=joint_map,
    )
