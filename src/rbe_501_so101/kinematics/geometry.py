"""Single-source-of-truth robot-intrinsic CAD geometry queried from MuJoCo `MjModel` (Layer 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import mujoco
import numpy as np

from rbe_501_so101.core.arrays import freeze_array
from rbe_501_so101.core.config import SimConfig

DEFAULT_TCP_SITE = "gripper_site"
DEFAULT_FIXED_JAW_PAD_SITE = "fixed_jaw_pad_site"
DEFAULT_PINCH_CLEARANCE_M = 0.004
DEFAULT_HELD_JAW_OFFSET_M = 0.0


def _validate_positive_side(side_m: float) -> float:
    """Ensure cube side length `side_m` is finite and strictly positive."""
    value = float(side_m)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"side_m must be finite and positive, got {side_m}")
    return value


@dataclass(frozen=True, slots=True)
class GripperFrameSpec:
    """Gripper local-frame convention anchored to `gripper_site` / `fixed_jaw_pad_site`.

    Local axes:
    - `+X_site`: toward fixed jaw (inner pad surface sits at `x_site = 0`)
    - `-X_site`: into jaw opening toward moving jaw
    - `+Y_site`: moving-jaw hinge axis (parallel to jaw pad faces)
    - `+Z_site`: outward/downward approach vector (`[0, 0, -1]` in world when top-down)
    """

    site_name: str = DEFAULT_TCP_SITE
    pad_site_name: str = DEFAULT_FIXED_JAW_PAD_SITE
    pinch_clearance_m: float = DEFAULT_PINCH_CLEARANCE_M
    held_jaw_offset_m: float = DEFAULT_HELD_JAW_OFFSET_M

    def __post_init__(self) -> None:
        """Reject non-finite offsets or negative pinch clearance."""
        if not np.isfinite(self.pinch_clearance_m) or self.pinch_clearance_m < 0.0:
            raise ValueError(f"pinch_clearance_m must be finite and >= 0, got {self.pinch_clearance_m}")
        if not np.isfinite(self.held_jaw_offset_m):
            raise ValueError(f"held_jaw_offset_m must be finite, got {self.held_jaw_offset_m}")

    def pick_pinch_point_b(self, side_m: float) -> np.ndarray:
        """Open-jaw cube-center offset in `{gripper_site}` (`hover`, `descend`, `retreat`)."""
        side = _validate_positive_side(side_m)
        return np.array([-(side / 2.0 + self.pinch_clearance_m), 0.0, 0.0], dtype=float)

    def held_pinch_point_b(self, side_m: float) -> np.ndarray:
        """Closed-jaw cube-center offset in `{gripper_site}` (`lift`, `carry`, `lower`, `SafetyMonitor`)."""
        side = _validate_positive_side(side_m)
        x_offset = -(side / 2.0 + self.pinch_clearance_m) + self.held_jaw_offset_m
        return np.array([x_offset, 0.0, 0.0], dtype=float)


@dataclass(frozen=True, slots=True)
class RobotGeometry:
    """Robot-intrinsic CAD geometry queried once from `MjModel` (never mixed with desk calibration)."""

    robot_mount_pos_m: np.ndarray
    pan_axis_xy_world_m: np.ndarray
    gripper: GripperFrameSpec = GripperFrameSpec()

    def __post_init__(self) -> None:
        """Freeze mount and pan-axis vectors so robot CAD geometry is immutable."""
        object.__setattr__(self, "robot_mount_pos_m", freeze_array(self.robot_mount_pos_m, shape=(3,)))
        object.__setattr__(self, "pan_axis_xy_world_m", freeze_array(self.pan_axis_xy_world_m, shape=(2,)))

    @property
    def pan_axis_xy_mount_m(self) -> np.ndarray:
        """`shoulder_pan` XY offset expressed in the `robot_mount` frame (m)."""
        return (self.pan_axis_xy_world_m - self.robot_mount_pos_m[:2]).copy()

    @classmethod
    def from_model(
        cls,
        model: mujoco.MjModel,
        sim_cfg: SimConfig,
        *,
        gripper: GripperFrameSpec = GripperFrameSpec(),
    ) -> Self:
        """Query authoritative robot-intrinsic CAD geometry directly from a compiled `MjModel`."""
        mount_pos = model.body(sim_cfg.robot_root_body).pos.copy()
        model.site(gripper.site_name)
        model.site(gripper.pad_site_name)
        pan_joint_id = model.joint(sim_cfg.radial_axis_joint).id
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        pan_axis_xy = data.xanchor[pan_joint_id][:2].copy()
        return cls(
            robot_mount_pos_m=mount_pos,
            pan_axis_xy_world_m=pan_axis_xy,
            gripper=gripper,
        )
