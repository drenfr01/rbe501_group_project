"""Domain configuration for geometric, path, and runtime anomaly safety (Layer 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from rbe_501_so101.core.config import AnomalyThresholdsConfig, PathCheckConfig

__all__ = ["AnomalyThresholdsConfig", "PathCheckConfig", "SafetyConfig"]


@dataclass(frozen=True)
class SafetyConfig:
    """Abort thresholds checked on every hardware control step."""

    max_temperature_c: float = 55.0
    max_load_fraction: float = 0.8
    max_consecutive_overruns: int = 3
    table_clearance_m: float = 0.02
    obstacle_clearance_m: float = 0.002
    pinch_clearance_m: float = 0.004
    status_check_every_steps: int = 10
    clearance_root_body: str = "upper_arm_link"
    use_geom_clearance: bool = False
    distance_search_m: float = 0.05

    @classmethod
    def for_manipulation(cls, table_clearance_m: float = 0.004) -> Self:
        """Safety thresholds for close-to-table grasping using collision-geom clearance."""
        return cls(table_clearance_m=table_clearance_m, use_geom_clearance=True)
