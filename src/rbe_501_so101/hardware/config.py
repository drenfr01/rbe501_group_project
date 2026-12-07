"""Domain configuration for physical bus scaling and runner loop budgets (Layer 3)."""

from __future__ import annotations

from dataclasses import dataclass

GRIPPER_PERCENT_LIMITS: tuple[float, float] = (0.0, 100.0)
LOAD_FULL_SCALE: float = 1000.0
VOLTAGE_LSB_V: float = 0.1
STAGGER_STATUS_REGISTERS: tuple[str, ...] = ("Present_Load", "Present_Voltage", "Present_Temperature")
SETTINGS_REGISTERS: dict[str, str] = {
    "p": "P_Coefficient",
    "i": "I_Coefficient",
    "d": "D_Coefficient",
    "acceleration": "Acceleration",
    "max_acceleration": "Maximum_Acceleration",
    "max_torque_limit": "Max_Torque_Limit",
    "protection_current": "Protection_Current",
    "overload_torque": "Overload_Torque",
}


@dataclass(frozen=True)
class RunnerExecutionBudgets:
    """Loop step budgets and settle tolerances for `PhysicalPickPlaceRunner`."""

    hover_settle_lag_deg: float = 4.0
    hover_settle_budget_steps: int = 90
    hover_settle_consecutive_frames: int = 3
    close_extra_budget_steps: int = 60
    release_extra_budget_steps: int = 30
    segment_timeout_min_steps: int = 30
    segment_timeout_multiplier: int = 8
    command_sync_tol_rad: float = 1e-3

    def __post_init__(self) -> None:
        """Require positive budgets and tolerances."""
        if self.hover_settle_lag_deg <= 0.0 or self.command_sync_tol_rad <= 0.0:
            raise ValueError("hover_settle_lag_deg and command_sync_tol_rad must be positive")
        counts = (
            self.hover_settle_budget_steps,
            self.hover_settle_consecutive_frames,
            self.close_extra_budget_steps,
            self.release_extra_budget_steps,
            self.segment_timeout_min_steps,
            self.segment_timeout_multiplier,
        )
        if any(c < 1 for c in counts):
            raise ValueError("All runner step counts and multipliers must be >= 1")
