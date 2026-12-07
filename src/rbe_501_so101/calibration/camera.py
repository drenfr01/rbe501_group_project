"""Pure-NumPy schema-v1 repository for persisted camera intrinsics (`camera_calibration.json`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from rbe_501_so101.core.calibration_models import CALIBRATION_SCHEMA_VERSION, CameraIntrinsicsModel
from rbe_501_so101.core.config import DEFAULT_CAMERA_CALIBRATION_FILE, resolve_project_path


class CameraCalibrationRepository:
    """JSON repository for camera intrinsics (no OpenCV runtime dependency required to load)."""

    def __init__(self, path: Path | str = DEFAULT_CAMERA_CALIBRATION_FILE) -> None:
        """Store the resolved camera calibration JSON path without performing I/O."""
        self.path = resolve_project_path(path)

    def load(self) -> CameraIntrinsicsModel:
        """Load and validate schema-v1 camera intrinsics from disk."""
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return _parse_camera_calibration(raw)

    def save(self, model: CameraIntrinsicsModel) -> Path:
        """Persist camera intrinsics in the standard schema-v1 envelope."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": model.schema,
            "intrinsics": {
                "width": int(model.width),
                "height": int(model.height),
                "camera_matrix": np.asarray(model.camera_matrix, dtype=float).tolist(),
                "dist_coeffs": np.asarray(model.dist_coeffs, dtype=float).reshape(-1).tolist(),
                "reprojection_rmse_px": float(model.reprojection_rmse_px),
                "num_frames": int(model.num_frames),
                "focus": model.focus,
                "exposure": model.exposure,
                "device_name": model.device_name,
            },
        }
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return self.path


def _parse_camera_calibration(raw: dict[str, Any]) -> CameraIntrinsicsModel:
    """Parse either nested `intrinsics` schema-v1 records or legacy flat records."""
    schema = int(raw.get("schema", CALIBRATION_SCHEMA_VERSION))
    if schema != CALIBRATION_SCHEMA_VERSION:
        raise ValueError(f"camera_calibration.json requires schema={CALIBRATION_SCHEMA_VERSION}, got {schema!r}")
    body = raw["intrinsics"] if isinstance(raw.get("intrinsics"), dict) else raw
    width = int(body["width"])
    height = int(body["height"])
    if width <= 0 or height <= 0:
        raise ValueError(f"Camera resolution must be positive, got ({width}, {height})")
    matrix_key = "camera_matrix" if "camera_matrix" in body else "intrinsic"
    dist_key = "dist_coeffs" if "dist_coeffs" in body else "distortion"
    camera_matrix = np.asarray(body[matrix_key], dtype=float)
    if camera_matrix.shape != (3, 3):
        raise ValueError(f"camera_matrix must have shape (3, 3), got {camera_matrix.shape}")
    dist_coeffs = np.asarray(body[dist_key], dtype=float).reshape(-1)
    return CameraIntrinsicsModel(
        width=width,
        height=height,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        reprojection_rmse_px=float(body.get("reprojection_rmse_px", body.get("reprojection_error_px", 0.0))),
        num_frames=int(body.get("num_frames", 0)),
        focus=body.get("focus"),
        exposure=body.get("exposure"),
        device_name=str(body.get("device_name", body.get("camera_model", ""))),
        schema=schema,
    )
