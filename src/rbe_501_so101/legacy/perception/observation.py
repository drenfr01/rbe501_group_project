"""Explicit camera observation setup; never changes the baseline home pose."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservationConfig:
    """Park arm toward +Y, away from robot-right camera; degrees in model joint order."""

    joint_deg: tuple[float, ...] = (-60., -45., 60., 20., 0., 45.)
    minimum_clearance_m: float = .010


def validate_observation(session, cfg: ObservationConfig = ObservationConfig()) -> float:
    """Require joint limits and sampled-geometry table clearance at the observation pose."""
    q = np.deg2rad(cfg.joint_deg)
    ids = session.physical.ids
    limits = session.backend.model.jnt_range[ids.joint_ids]
    if q.shape != (6,) or np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("Observation pose outside model joint limits")
    clearance = session.env.inner.checker.predict(q).clearance_m
    if clearance < cfg.minimum_clearance_m:
        raise ValueError(f"Observation pose table clearance too small: {clearance}")
    return float(clearance)
