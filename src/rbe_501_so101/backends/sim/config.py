"""Domain configuration for multi-cube MuJoCo simulation backends (Layer 2)."""

from __future__ import annotations

from dataclasses import dataclass

FIXED_PAD_GEOM: str = "fixed_finger_pad"
MOVING_PAD_GEOM: str = "moving_finger_pad"
COLLISION_ONLY_GROUP: int = 3
INVISIBLE_RGBA: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
DEFAULT_CUBE_FRICTION: tuple[float, float, float] = (1.0, 0.005, 0.0001)
DEFAULT_CUBE_SOLREF: tuple[float, float] = (0.005, 1.0)
DEFAULT_CUBE_SOLIMP: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
FREE_QPOS_DIM: int = 7
FREE_DOF_DIM: int = 6
SOLID_CUBE_INERTIA_DIVISOR: float = 6.0
DEFAULT_MAX_GRIPPER_STEP_RAD: float = 0.030
PARKED_LEGACY_CUBE_POS: tuple[float, float, float] = (0.0, 0.0, -5.0)
SPAWN_ROW_Y_START_M: float = 0.30
SPAWN_ROW_Y_STEP_M: float = 0.06
SIM_DEFAULT_CAMERA_MOUNT_POS_M: tuple[float, float, float] = (0.34, -0.41, 0.35)


@dataclass(frozen=True)
class CubeContactConfig:
    """MuJoCo cube contact friction and solver parameters."""

    friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
    solref: tuple[float, float] = (0.005, 1.0)
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)

    def __post_init__(self) -> None:
        """Require positive friction and solver parameters."""
        if any(v <= 0.0 for v in self.friction) or any(v <= 0.0 for v in self.solref):
            raise ValueError("CubeContactConfig friction and solref values must be positive")
