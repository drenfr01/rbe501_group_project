"""Pure Cartesian and cylindrical path geometry and workspace validation (no MuJoCo dependency)."""

from __future__ import annotations

import math

import numpy as np

from rbe_501_so101.config import PhysicalEnvironmentConfig, PhysicalPickPlaceConfig
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.planning.types import PlanningError


def base_to_world_rest(base_pose: Pose, env_cfg: PhysicalEnvironmentConfig) -> np.ndarray:
    """Map a `robot_mount`-frame planar pose to MuJoCo world XYZ at the physical cube rest height."""
    mount = np.asarray(env_cfg.robot_mount_pos_m, dtype=float)
    pos = np.asarray(base_pose.position, dtype=float)
    return np.array([mount[0] + pos[0], mount[1] + pos[1], env_cfg.cube_rest_z_world_m], dtype=float)


def polar_around_pan(xyz: np.ndarray, pan_axis_xy: np.ndarray) -> tuple[float, float]:
    """Return `(radius_m, azimuth_rad)` relative to the `shoulder_pan` axis."""
    diff = np.asarray(xyz[:2], dtype=float) - np.asarray(pan_axis_xy, dtype=float)
    return float(np.linalg.norm(diff)), float(np.arctan2(diff[1], diff[0]))


def validate_workspace_point(
    point_world_m: np.ndarray,
    pan_axis_xy: np.ndarray,
    cfg: PhysicalPickPlaceConfig,
    label: str = "point",
) -> tuple[float, float]:
    """Validate `(radius, azimuth_rad)` around `shoulder_pan`; raise `PlanningError` if outside."""
    radius, azimuth = polar_around_pan(point_world_m, pan_axis_xy)
    if not (cfg.radial_min_m <= radius <= cfg.radial_max_m):
        raise PlanningError(
            f"{label} radius {radius * 1000:.1f} mm outside "
            f"[{cfg.radial_min_m * 1000:.0f}, {cfg.radial_max_m * 1000:.0f}] mm"
        )
    if abs(math.degrees(azimuth)) > cfg.azimuth_max_deg:
        raise PlanningError(
            f"{label} azimuth {math.degrees(azimuth):.1f} deg exceeds +/-{cfg.azimuth_max_deg:.0f} deg"
        )
    return radius, azimuth


def linear_points(start_xyz: np.ndarray, end_xyz: np.ndarray, step_m: float) -> tuple[np.ndarray, ...]:
    """Generate evenly spaced Cartesian points from `start_xyz` to `end_xyz` inclusive."""
    start = np.asarray(start_xyz, dtype=float)
    end = np.asarray(end_xyz, dtype=float)
    dist = float(np.linalg.norm(end - start))
    n_steps = max(1, math.ceil(dist / max(step_m, 1e-6)))
    return tuple(start + (end - start) * (k / n_steps) for k in range(n_steps + 1))


def cylindrical_arc_points(
    start_xyz: np.ndarray,
    end_xyz: np.ndarray,
    pan_axis_xy: np.ndarray,
    step_m: float,
) -> tuple[np.ndarray, ...]:
    """Interpolate `(r, theta, z)` smoothly around `shoulder_pan` so wide arcs never dip inside `r_min`."""
    pan = np.asarray(pan_axis_xy, dtype=float)
    r0, t0 = polar_around_pan(start_xyz, pan)
    r1, t1 = polar_around_pan(end_xyz, pan)
    dt = (t1 - t0 + math.pi) % (2.0 * math.pi) - math.pi
    arc_len = math.hypot(r1 - r0, 0.5 * (r0 + r1) * abs(dt))
    total_len = math.hypot(arc_len, float(end_xyz[2] - start_xyz[2]))
    n_steps = max(1, math.ceil(total_len / max(step_m, 1e-6)))
    points: list[np.ndarray] = []
    for k in range(n_steps + 1):
        alpha = k / n_steps
        r = r0 + alpha * (r1 - r0)
        theta = t0 + alpha * dt
        z = float(start_xyz[2] + alpha * (end_xyz[2] - start_xyz[2]))
        points.append(np.array([pan[0] + r * math.cos(theta), pan[1] + r * math.sin(theta), z], dtype=float))
    return tuple(points)
