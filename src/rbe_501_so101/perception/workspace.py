"""Perception-only polar workspace and reproducible nearby transfer sampling."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from rbe_501_so101.config import SIM_CUBE_SIDE_M, SIM_PAN_AXIS_XY, SIM_TABLE_Z_WORLD_M


@dataclass(frozen=True)
class WorkspaceConfig:
    """World XY around the model's surveyed pan axis; negative bearing faces this camera."""

    axis_xy: tuple[float, float] = SIM_PAN_AXIS_XY
    radius_m: tuple[float, float] = (.175, .205)
    bearing_deg: tuple[float, float] = (-32., -12.)
    transfer_deg: tuple[float, float] = (10., 12.)
    fixed_radius_m: float = .190
    fixed_pickup_deg: float = -28.
    fixed_destination_deg: float = -16.
    center_z_m: float = SIM_TABLE_Z_WORLD_M + SIM_CUBE_SIDE_M / 2
    pickup_radius_m: tuple[float, float] = (.185, .195)
    pickup_bearing_deg: tuple[float, float] = (-30., -26.)
    expanded_transfer_deg: tuple[float, float] = (11., 12.)

    def point(self, radius: float, bearing: float) -> np.ndarray:
        """Convert surveyed polar position to MuJoCo world coordinates."""
        angle = np.deg2rad(bearing)
        xy = np.asarray(self.axis_xy) + radius * np.array([np.cos(angle), np.sin(angle)])
        return np.array([*xy, self.center_z_m])

    def contains(self, point: np.ndarray) -> bool:
        """Check camera experiment region without changing any ground-truth task sampler."""
        offset = np.asarray(point)[:2] - self.axis_xy
        radius = np.linalg.norm(offset)
        angle = np.rad2deg(np.arctan2(offset[1], offset[0]))
        return (self.radius_m[0] - 1e-9 <= radius <= self.radius_m[1] + 1e-9
                and self.bearing_deg[0] - 1e-9 <= angle <= self.bearing_deg[1] + 1e-9)


@dataclass(frozen=True)
class TransferSample:
    """Paired pickup/destination setup, independent of image-derived estimates."""

    pickup: np.ndarray
    destination: np.ndarray
    yaw_rad: float


def sample_transfer(rng: np.random.Generator, cfg: WorkspaceConfig,
                    stage: Literal["fixed", "random_pickup", "random_both", "expanded"]) -> TransferSample:
    """Keep moves at nearby validated scale; fixed-target stage samples near that target radius."""
    yaw = float(rng.uniform(-np.pi / 6, np.pi / 6))
    if stage == "fixed":
        return TransferSample(cfg.point(cfg.fixed_radius_m, cfg.fixed_pickup_deg),
                              cfg.point(cfg.fixed_radius_m, cfg.fixed_destination_deg), yaw)
    if stage == "random_pickup":
        radius = float(rng.uniform(*cfg.pickup_radius_m))
        source = float(rng.uniform(*cfg.pickup_bearing_deg))
        return TransferSample(cfg.point(radius, source), cfg.point(cfg.fixed_radius_m, cfg.fixed_destination_deg), yaw)
    if stage not in ("random_both", "expanded"):
        raise ValueError("Unknown workspace stage")
    region = cfg if stage != "expanded" else WorkspaceConfig(radius_m=(.16, .215), bearing_deg=(-38., -6.))
    delta = float(rng.uniform(*(cfg.expanded_transfer_deg if stage == "expanded" else cfg.transfer_deg)))
    source = float(rng.uniform(region.bearing_deg[0], region.bearing_deg[1] - delta))
    radius = float(rng.uniform(*region.radius_m))
    return TransferSample(region.point(radius, source), region.point(radius, source + delta), yaw)
