"""Domain configuration for 30 Hz residual tracking and proprioceptive grasp/lowering guards (Layer 2)."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_SAFE_LOAD_FRACTION: float = 0.70


@dataclass(frozen=True)
class ResidualObsScaleConfig:
    """Fixed physical scaling constants keeping the 139D stationary residual observation O(1)."""

    history_len: int = 6
    qpos_scale: float = 2.0
    qvel_scale: float = 2.0
    lag_scale: float = 0.15
    residual_scale: float = 0.15
    ref_err_scale: float = 0.20
    gff_scale: float = 0.15
    cart_err_scale: float = 0.02

    def __post_init__(self) -> None:
        """Require positive history length and strictly positive scaling denominators."""
        if self.history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {self.history_len}")
        scales = (
            self.qpos_scale,
            self.qvel_scale,
            self.lag_scale,
            self.residual_scale,
            self.ref_err_scale,
            self.gff_scale,
            self.cart_err_scale,
        )
        if any(s <= 0.0 for s in scales):
            raise ValueError("All observation scale factors must be strictly positive")
