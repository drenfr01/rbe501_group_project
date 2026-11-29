"""Shared RGB camera contract and optional simulated-camera implementation."""

from dataclasses import dataclass
from typing import Protocol

import mujoco
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    """Provisional fixed camera; world +X forward, -Y robot right, +Z up."""

    name: str = "workspace_camera"
    width: int = 1920
    height: int = 1080
    fovy_deg: float = 45.
    fps: float = 30.
    height_m: float = .55
    horizontal_distance_m: float = .40
    offset_x_m: float = .12

    def __post_init__(self) -> None:
        """Reject invalid projections and impossible default mount distances."""
        if min(self.width, self.height, self.fps, self.height_m) <= 0 or not 0 < self.fovy_deg < 180:
            raise ValueError("Positive resolution/rate/height and 0 < FOV < 180 required")
        if abs(self.offset_x_m) >= self.horizontal_distance_m:
            raise ValueError("Horizontal distance must exceed x offset")


@dataclass(frozen=True)
class CameraFrame:
    """RGB uint8 image and capture timestamp in the source clock, with calibration."""

    image: np.ndarray
    timestamp_s: float
    intrinsic: np.ndarray
    distortion: np.ndarray

    @property
    def resolution(self) -> tuple[int, int]:
        """Width and height in pixels."""
        return self.image.shape[1], self.image.shape[0]


class Camera(Protocol):
    """Physical and simulated sources return the same calibrated RGB frame type."""

    def capture(self) -> CameraFrame:
        """Capture an image without advancing or controlling the robot."""
        ...

    def close(self) -> None:
        """Release camera resources."""
        ...


def intrinsics(width: int, height: int, fovy_deg: float) -> np.ndarray:
    """Square-pixel K in viewport-edge coordinates, matching AprilTag line refinement."""
    focal = height / (2 * np.tan(np.deg2rad(fovy_deg) / 2))
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])


def look_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """MuJoCo camera local axes: +X right, +Y up, -Z viewing direction."""
    back = np.asarray(position) - np.asarray(target)
    if np.linalg.norm(back) < 1e-9:
        raise ValueError("Camera position and target must differ")
    back = back / np.linalg.norm(back)
    up = np.array([0., 0., 1.]) if abs(back[2]) < .99 else np.array([0., 1., 0.])
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    return np.column_stack([right, np.cross(back, right), back])


class MujocoCamera:
    """Render a named fixed camera; never synthesize detections from model poses."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, cfg=CameraConfig()) -> None:
        """Allocate rendering only when vision is explicitly enabled."""
        self.model, self.data, self.cfg = model, data, cfg
        self.camera_id = model.camera(cfg.name).id
        self.renderer = mujoco.Renderer(model, height=cfg.height, width=cfg.width)
        self.intrinsic = intrinsics(cfg.width, cfg.height, model.cam_fovy[self.camera_id])

    def capture(self) -> CameraFrame:
        """Return native MuJoCo RGB and simulation timestamp; callers schedule capture rate."""
        self.renderer.update_scene(self.data, camera=self.camera_id)
        return CameraFrame(self.renderer.render().copy(), float(self.data.time), self.intrinsic.copy(), np.zeros(5))

    def close(self) -> None:
        """Destroy the offscreen rendering context."""
        self.renderer.close()
