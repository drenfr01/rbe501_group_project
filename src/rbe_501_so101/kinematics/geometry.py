"""Single-source-of-truth robot-intrinsic CAD geometry queried from MuJoCo `MjModel` (Layer 1)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Self

import mujoco
import numpy as np

from rbe_501_so101.core.arrays import freeze_array
from rbe_501_so101.core.config import GripperConfig, SimConfig

DEFAULT_TCP_SITE = "gripper_site"
DEFAULT_FIXED_JAW_PAD_SITE = "fixed_jaw_pad_site"
DEFAULT_HELD_JAW_OFFSET_M = 0.0
_DEFAULT_PINCH_CLEARANCE_M = GripperConfig().pinch_clearance_m


def _validate_positive_side(side_m: float) -> float:
    """Ensure cube side length `side_m` is finite and strictly positive."""
    value = float(side_m)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"side_m must be finite and positive, got {side_m}")
    return value


def pan_axis_xy_from_model(model: mujoco.MjModel, joint_name: str, data: mujoco.MjData | None = None) -> np.ndarray:
    """Return world XY of `joint_name`'s axis anchor at the model's reference pose."""
    work = mujoco.MjData(model) if data is None else data
    mujoco.mj_kinematics(model, work)
    return work.xanchor[model.joint(joint_name).id][:2].copy()


@dataclass(frozen=True, slots=True)
class GripperFrameSpec:
    """Gripper local-frame convention anchored to `gripper_site` / `fixed_jaw_pad_site`.

    Local pad axes (expressed in `pad_site_name`, transformed into `site_name` via `pad_pos_in_tcp_m` / `pad_rot_in_tcp`):
    - `+X_pad`: toward fixed jaw (inner pad surface sits at `x_pad = 0`)
    - `-X_pad`: into jaw opening toward moving jaw
    - `+Y_pad`: moving-jaw hinge axis (parallel to jaw pad faces)
    - `+Z_pad`: outward/downward approach vector (`[0, 0, -1]` in world when top-down)
    """

    site_name: str = DEFAULT_TCP_SITE
    pad_site_name: str = DEFAULT_FIXED_JAW_PAD_SITE
    pinch_clearance_m: float = _DEFAULT_PINCH_CLEARANCE_M
    held_jaw_offset_m: float = DEFAULT_HELD_JAW_OFFSET_M
    pad_pos_in_tcp_m: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    pad_rot_in_tcp: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))

    def __post_init__(self) -> None:
        """Reject non-finite offsets or negative pinch clearance and freeze pad-to-TCP transforms."""
        if not np.isfinite(self.pinch_clearance_m) or self.pinch_clearance_m < 0.0:
            raise ValueError(f"pinch_clearance_m must be finite and >= 0, got {self.pinch_clearance_m}")
        if not np.isfinite(self.held_jaw_offset_m):
            raise ValueError(f"held_jaw_offset_m must be finite, got {self.held_jaw_offset_m}")
        object.__setattr__(self, "pad_pos_in_tcp_m", freeze_array(self.pad_pos_in_tcp_m, shape=(3,)))
        object.__setattr__(self, "pad_rot_in_tcp", freeze_array(self.pad_rot_in_tcp, shape=(3, 3)))

    def _in_tcp(self, x_pad_m: float) -> np.ndarray:
        """Transform a point `(x_pad_m, 0, 0)` in `{fixed_jaw_pad_site}` into `{gripper_site}`."""
        local_pad = np.array([x_pad_m, 0.0, 0.0], dtype=float)
        return self.pad_pos_in_tcp_m + self.pad_rot_in_tcp @ local_pad

    def pick_pinch_point_b(self, side_m: float) -> np.ndarray:
        """Open-jaw cube-center offset in `{gripper_site}` (`hover`, `descend`, `retreat`)."""
        side = _validate_positive_side(side_m)
        return self._in_tcp(-(side / 2.0 + self.pinch_clearance_m))

    def held_pinch_point_b(self, side_m: float) -> np.ndarray:
        """Closed-jaw cube-center offset in `{gripper_site}` (`lift`, `carry`, `lower`, `SafetyMonitor`)."""
        side = _validate_positive_side(side_m)
        return self._in_tcp(-(side / 2.0 + self.pinch_clearance_m) + self.held_jaw_offset_m)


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
        tcp_id = model.site(gripper.site_name).id
        pad_id = model.site(gripper.pad_site_name).id
        data = mujoco.MjData(model)
        pan_axis_xy = pan_axis_xy_from_model(model, sim_cfg.radial_axis_joint, data=data)
        r_tcp = data.site_xmat[tcp_id].reshape(3, 3)
        r_pad = data.site_xmat[pad_id].reshape(3, 3)
        pad_pos_in_tcp = r_tcp.T @ (data.site_xpos[pad_id] - data.site_xpos[tcp_id])
        pad_rot_in_tcp = r_tcp.T @ r_pad
        resolved_gripper = replace(gripper, pad_pos_in_tcp_m=pad_pos_in_tcp, pad_rot_in_tcp=pad_rot_in_tcp)
        return cls(
            robot_mount_pos_m=mount_pos,
            pan_axis_xy_world_m=pan_axis_xy,
            gripper=resolved_gripper,
        )
