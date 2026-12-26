"""Rigid transforms and explicit coordinate-frame conversions (Layer 0, NumPy only)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from rbe_501_so101.core.arrays import freeze_array


@dataclass(frozen=True, slots=True)
class TcpPose:
    """World-frame TCP position (m) and 3x3 rotation matrix."""

    position_m: np.ndarray
    rotation: np.ndarray

    def __post_init__(self) -> None:
        """Store immutable float64 position `(3,)` and rotation `(3, 3)` arrays."""
        object.__setattr__(self, "position_m", freeze_array(self.position_m, shape=(3,)))
        object.__setattr__(self, "rotation", freeze_array(self.rotation, shape=(3, 3)))

    def as_tuple(self) -> tuple[np.ndarray, np.ndarray]:
        """Return `(position_m, rotation)` for interoperability."""
        return (self.position_m, self.rotation)


class FrameId(StrEnum):
    """Canonical coordinate frames used across perception, planning, and control."""

    WORLD = "world"
    ROBOT_MOUNT = "robot_mount"
    CAMERA = "camera"


@dataclass(frozen=True)
class Pose:
    """A homogeneous transform ``A_T_B`` mapping coordinates from frame B into frame A."""

    matrix: np.ndarray

    def __post_init__(self) -> None:
        """Reject malformed or non-SE(3) transforms at construction time."""
        value = np.asarray(self.matrix, dtype=float).copy()
        if value.shape != (4, 4) or not np.all(np.isfinite(value)):
            raise ValueError("Expected finite 4x4 pose")
        if not np.allclose(value[3], [0, 0, 0, 1]):
            raise ValueError("Invalid homogeneous row")
        if not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-6):
            raise ValueError("Rotation must be orthogonal")
        if not np.isclose(np.linalg.det(value[:3, :3]), 1.0):
            raise ValueError("Rotation must have positive determinant")
        value.setflags(write=False)
        object.__setattr__(self, "matrix", value)

    @classmethod
    def identity(cls) -> Pose:
        """Identity SE(3) rigid transform."""
        return cls(np.eye(4, dtype=float))

    @classmethod
    def of(cls, rotation: np.ndarray, translation: np.ndarray | Sequence[float]) -> Pose:
        """Build ``A_T_B`` from rotation matrix ``R_AB`` and origin of B in A."""
        value = np.eye(4, dtype=float)
        value[:3, :3] = np.asarray(rotation, dtype=float)
        value[:3, 3] = np.asarray(translation, dtype=float)
        return cls(value)

    @classmethod
    def euler_z(cls, yaw: float, translation: np.ndarray | Sequence[float]) -> Pose:
        """Build an upright SE(3) pose with Z-axis rotation `yaw` (radians)."""
        c, s = np.cos(yaw), np.sin(yaw)
        return cls.of(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), translation)

    @property
    def position(self) -> np.ndarray:
        """Translation vector (m) in the destination frame."""
        return self.matrix[:3, 3]

    @property
    def yaw(self) -> float:
        """Yaw (rad) of the local X axis projected onto the destination XY plane."""
        return float(np.arctan2(self.matrix[1, 0], self.matrix[0, 0]))

    def inverse(self) -> Pose:
        """Return the rigid inverse ``B_T_A`` without general matrix inversion."""
        rotation = self.matrix[:3, :3].T
        return Pose.of(rotation, -rotation @ self.position)

    def __matmul__(self, other: Pose) -> Pose:
        """Compose ``A_T_B @ B_T_C`` into ``A_T_C``."""
        return Pose(self.matrix @ other.matrix)


@dataclass(frozen=True)
class FramePose:
    """Rigid pose tagged with the coordinate frame in which it is expressed."""

    frame: FrameId
    pose: Pose

    @property
    def position(self) -> np.ndarray:
        """Translation vector (m) in `self.frame`."""
        return self.pose.position

    @property
    def yaw(self) -> float:
        """Planar yaw (rad) in `self.frame`."""
        return self.pose.yaw

    @property
    def matrix(self) -> np.ndarray:
        """Underlying immutable 4x4 homogeneous transform."""
        return self.pose.matrix


class FrameConverter:
    """Explicit converter between `FrameId.WORLD` and `FrameId.ROBOT_MOUNT`."""

    def __init__(self, world_from_mount: Pose) -> None:
        self._world_from_mount = world_from_mount
        self._mount_from_world = world_from_mount.inverse()

    @classmethod
    def from_mount_position(cls, robot_mount_pos_m: tuple[float, float, float]) -> FrameConverter:
        """Create a translation-only converter from the MuJoCo `robot_mount` origin."""
        return cls(Pose.of(np.eye(3), robot_mount_pos_m))

    def to_world(self, frame_pose: FramePose) -> FramePose:
        """Express a `WORLD` or `ROBOT_MOUNT` pose in `FrameId.WORLD`."""
        if frame_pose.frame is FrameId.WORLD:
            return frame_pose
        if frame_pose.frame is FrameId.ROBOT_MOUNT:
            return FramePose(FrameId.WORLD, self._world_from_mount @ frame_pose.pose)
        raise ValueError(f"Cannot convert pose in frame '{frame_pose.frame}' directly to WORLD")

    def to_mount(self, frame_pose: FramePose) -> FramePose:
        """Express a `WORLD` or `ROBOT_MOUNT` pose in `FrameId.ROBOT_MOUNT`."""
        if frame_pose.frame is FrameId.ROBOT_MOUNT:
            return frame_pose
        if frame_pose.frame is FrameId.WORLD:
            return FramePose(FrameId.ROBOT_MOUNT, self._mount_from_world @ frame_pose.pose)
        raise ValueError(f"Cannot convert pose in frame '{frame_pose.frame}' directly to ROBOT_MOUNT")


@dataclass(frozen=True)
class TagSpec:
    """Known fiducial tag mounting; tag +X right, +Y up, +Z outward from the printed face."""

    tag_id: int
    black_size_m: float
    parent_from_tag: Pose


def cube_tags(side_m: float = 0.025) -> tuple[TagSpec, ...]:
    """Return canonical +Z, +X, +Y, -X, -Y cube face tag specs."""
    result = [TagSpec(1, 0.020, Pose.of(np.eye(3), [0.0, 0.0, side_m / 2.0]))]
    for tag_id, normal in zip(range(2, 6), ([1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]), strict=True):
        z = np.asarray(normal, dtype=float)
        y = np.array([0.0, 0.0, 1.0])
        rotation = np.column_stack([np.cross(y, z), y, z])
        result.append(TagSpec(tag_id, 0.020, Pose.of(rotation, z * side_m / 2.0)))
    return tuple(result)


def rotation_error(a: Pose, b: Pose) -> float:
    """Return full SO(3) geodesic rotation discrepancy (radians) between `a` and `b`."""
    cosine = (np.trace(a.matrix[:3, :3].T @ b.matrix[:3, :3]) - 1.0) / 2.0
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def look_at_camera_pose_world(
    cam_pos_world: np.ndarray,
    target_world: np.ndarray,
    up_world: np.ndarray | None = None,
) -> Pose:
    """Build OpenCV camera `world_from_camera` pose (`+Z` forward, `+X` right, `+Y` down)."""
    origin = np.asarray(cam_pos_world, dtype=float)
    target = np.asarray(target_world, dtype=float)
    up = np.array([0.0, 0.0, 1.0], dtype=float) if up_world is None else np.asarray(up_world, dtype=float)
    z_axis = target - origin
    z_norm = float(np.linalg.norm(z_axis))
    if z_norm <= 1e-9:
        raise ValueError("Camera origin and target must be distinct")
    z_axis /= z_norm
    x_axis = np.cross(z_axis, up)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm <= 1e-9:
        x_axis = np.cross(z_axis, np.array([0.0, 1.0, 0.0], dtype=float))
        x_norm = float(np.linalg.norm(x_axis))
    x_axis /= x_norm
    y_axis = np.cross(z_axis, x_axis)
    return Pose.of(np.column_stack([x_axis, y_axis, z_axis]), origin)
