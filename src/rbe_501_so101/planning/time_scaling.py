"""Smooth path time-scaling profiles (minimum-jerk, trapezoidal, linear) and joint resampling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from rbe_501_so101.planning.protocols import TimeScaler


def _clamp_tau(tau: float) -> float:
    """Clamp normalized time `tau` into `[0.0, 1.0]`."""
    return float(min(1.0, max(0.0, tau)))


@dataclass(frozen=True)
class LinearTimeScaler:
    """Constant-speed linear time scaling `s(tau) = tau`."""

    @property
    def peak_speed_factor(self) -> float:
        """Unit peak derivative `ds/dtau = 1`."""
        return 1.0

    def scale(self, tau: float) -> float:
        """Linear progress `s(tau) = tau`."""
        return _clamp_tau(tau)

    def speed_factor(self, tau: float) -> float:
        """Constant unit speed `ds/dtau = 1`."""
        _clamp_tau(tau)
        return 1.0


@dataclass(frozen=True)
class MinimumJerkTimeScaler:
    """Quintic minimum-jerk profile `s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5` (C^2 smooth)."""

    @property
    def peak_speed_factor(self) -> float:
        """Peak `ds/dtau = 15/8 = 1.875` at `tau = 0.5`."""
        return 1.875

    def scale(self, tau: float) -> float:
        """Zero-velocity, zero-acceleration endpoint polynomial in `[0, 1]`."""
        t = _clamp_tau(tau)
        return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)

    def speed_factor(self, tau: float) -> float:
        """First derivative `ds/dtau = 30 tau^2 (1 - tau)^2`."""
        t = _clamp_tau(tau)
        return 30.0 * t * t * (1.0 - t) * (1.0 - t)


@dataclass(frozen=True)
class TrapezoidalTimeScaler:
    """Symmetric trapezoidal velocity profile with configurable acceleration fraction."""

    accel_fraction: float = 0.25

    def __post_init__(self) -> None:
        """Require acceleration fraction in `(0, 0.5]` so accel + decel <= 1."""
        if not 0.0 < self.accel_fraction <= 0.5:
            raise ValueError("accel_fraction must be in (0, 0.5]")

    @property
    def peak_speed_factor(self) -> float:
        """Cruise speed `v_max = 1 / (1 - accel_fraction)`."""
        return 1.0 / (1.0 - self.accel_fraction)

    def scale(self, tau: float) -> float:
        """Piecewise quadratic accel, linear cruise, quadratic decel in `[0, 1]`."""
        t = _clamp_tau(tau)
        a = self.accel_fraction
        v = self.peak_speed_factor
        if t < a:
            return 0.5 * (v / a) * t * t
        if t <= 1.0 - a:
            return 0.5 * v * a + v * (t - a)
        rem = 1.0 - t
        return 1.0 - 0.5 * (v / a) * rem * rem

    def speed_factor(self, tau: float) -> float:
        """Piecewise linear ramp up, constant cruise `v_max`, linear ramp down."""
        t = _clamp_tau(tau)
        a = self.accel_fraction
        v = self.peak_speed_factor
        if t < a:
            return (v / a) * t
        if t <= 1.0 - a:
            return v
        return (v / a) * (1.0 - t)


def make_time_scaler(profile: str) -> TimeScaler:
    """Instantiate a configured `TimeScaler` by profile name."""
    if profile == "minimum_jerk":
        return MinimumJerkTimeScaler()
    if profile == "trapezoidal":
        return TrapezoidalTimeScaler()
    if profile == "linear":
        return LinearTimeScaler()
    raise ValueError(f"Unknown time_scaling profile: {profile!r}")


def resample_joint_trajectory(
    waypoints_q: Sequence[np.ndarray],
    max_joint_step_rad: float,
    scaler: TimeScaler = MinimumJerkTimeScaler(),
    n_arm: int = 5,
) -> tuple[np.ndarray, ...]:
    """Resample a polyline in joint space along `scaler` so every arm step <= `max_joint_step_rad`."""
    if len(waypoints_q) <= 1:
        return tuple(np.asarray(q, dtype=float).copy() for q in waypoints_q)
    pts = np.asarray(waypoints_q, dtype=float)
    seg_lens = np.max(np.abs(np.diff(pts[:, :n_arm], axis=0)), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total <= 1e-12:
        return (pts[0].copy(), pts[-1].copy())
    n_steps = max(2, math.ceil((total * scaler.peak_speed_factor) / max(max_joint_step_rad, 1e-6)))
    s_norm = cum / total
    resampled: list[np.ndarray] = []
    for k in range(n_steps + 1):
        s = scaler.scale(k / n_steps)
        resampled.append(_interp_polyline(pts, s_norm, s))
    return tuple(resampled)


def _interp_polyline(pts: np.ndarray, s_norm: np.ndarray, s: float) -> np.ndarray:
    """Linearly interpolate a vector polyline at normalized arc coordinate `s in [0, 1]`."""
    idx = int(np.searchsorted(s_norm, s, side="right")) - 1
    idx = max(0, min(idx, len(pts) - 2))
    span = float(s_norm[idx + 1] - s_norm[idx])
    alpha = 0.0 if span <= 1e-12 else (s - float(s_norm[idx])) / span
    return pts[idx] + alpha * (pts[idx + 1] - pts[idx])
