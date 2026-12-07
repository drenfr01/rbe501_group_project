"""Composition-root defaults for physics-backed SIL wiring (`app/wiring.py`)."""

from __future__ import annotations

from dataclasses import dataclass

from rbe_501_so101.core.calibration_models import GripperCalibrationModel
from rbe_501_so101.core.config import NOMINAL_CUBE_MASS_KG, PHYSICAL_CUBE_SIDE_M

SIM_DEFAULT_GRIPPER_CAL = GripperCalibrationModel(
    robot_id="sim_sil",
    cube_width_mm=PHYSICAL_CUBE_SIDE_M * 1000.0,
    empty_closed_pct=0.0,
    cube_contact_pct=30.0,
    full_open_pct=100.0,
    open_cmd_pct=85.0,
    grasp_cmd_pct=0.0,
    held_cube_measured_pct=28.0,
    empty_at_grasp_cmd_pct=0.0,
    jaw_cube_min_pct=8.0,
    jaw_cube_max_pct=38.0,
    max_hold_load_fraction=0.70,
    passive_samples=(),
    powered_steps=(),
)


@dataclass(frozen=True)
class SimSilConfig:
    """Default scene geometry, skill step floors, and retry cap for `--sim` SIL runs."""

    cube_side_m: float = PHYSICAL_CUBE_SIDE_M
    cube_mass_kg: float = NOMINAL_CUBE_MASS_KG
    destination_xy_m: tuple[float, float] = (0.02, -0.09)
    max_retries: int = 2
    min_close_steps: int = 30
    min_open_steps: int = 20
    min_hold_steps: int = 20

    def __post_init__(self) -> None:
        """Require positive geometry and non-negative retry count."""
        if self.cube_side_m <= 0.0 or self.cube_mass_kg <= 0.0:
            raise ValueError("cube_side_m and cube_mass_kg must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
