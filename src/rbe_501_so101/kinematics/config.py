"""Domain configuration for inverse kinematics solvers and MuJoCo model constants (Layer 1)."""

from __future__ import annotations

from dataclasses import dataclass
from math import radians

import numpy as np

PAN_PROBE_RAD: float = 0.5
PARKED_POSITION: np.ndarray = np.array([100.0, 100.0, -1.0, 1.0, 0.0, 0.0, 0.0], dtype=float)
PARKED_POSITION.setflags(write=False)


@dataclass(frozen=True)
class IKConfig:
    """Damped least-squares position IK solver settings."""

    tolerance_m: float = 0.001
    max_iterations: int = 500
    damping: float = 0.05
    step_gain: float = 0.5
    max_step_rad: float = radians(5.0)
    seed_postures_deg: tuple[tuple[float, float, float], ...] = (
        (-20.0, 40.0, 15.0),
        (-75.0, -75.0, -75.0),
        (80.0, 80.0, 30.0),
    )


@dataclass(frozen=True)
class PinchIKConfig:
    """Pinch-point IK tolerances, step size, and restart posture."""

    tolerance_m: float = 0.001
    tilt_tolerance_rad: float = radians(3.0)
    max_iterations: int = 600
    damping: float = 0.03
    step_gain: float = 0.5
    max_step_rad: float = 0.08
    seed_posture_deg: tuple[float, float, float] = (0.0, 0.0, 90.0)


@dataclass(frozen=True)
class JawIKConfig:
    """Top-down jaw-axis IK solver weights, tolerances, and iteration budget."""

    axis_weight_m: float = 0.03
    approach_weight_m: float = 0.001
    damping: float = 0.005
    iterations: int = 200
    axis_tolerance_rad: float = radians(5.0)
    solve_axis_tolerance_rad: float = radians(1.0)
    maximum_tilt_rad: float = radians(25.0)
    planar_axis: bool = False
