"""Rigid transforms: A_T_B maps B coordinates into A; meters and proper rotations."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pose:
    """A homogeneous transform with column-vector, active rotation convention."""

    matrix: np.ndarray

    def __post_init__(self) -> None:
        """Reject malformed transforms before sending estimates to control."""
        value = np.asarray(self.matrix, dtype=float).copy()
        if value.shape != (4, 4) or not np.all(np.isfinite(value)):
            raise ValueError("Expected finite 4x4 pose")
        if not np.allclose(value[3], [0, 0, 0, 1]):
            raise ValueError("Invalid homogeneous row")
        if not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-6):
            raise ValueError("Rotation must be orthogonal")
        if not np.isclose(np.linalg.det(value[:3, :3]), 1.):
            raise ValueError("Rotation must have positive determinant")
        value.setflags(write=False)
        object.__setattr__(self, "matrix", value)

    @classmethod
    def of(cls, rotation: np.ndarray, translation) -> "Pose":
        """Build A_T_B from R_AB and the origin of B expressed in A."""
        value = np.eye(4)
        value[:3, :3], value[:3, 3] = rotation, translation
        return cls(value)

    @classmethod
    def euler_z(cls, yaw: float, translation) -> "Pose":
        """Build an upright pose with yaw in radians."""
        c, s = np.cos(yaw), np.sin(yaw)
        return cls.of(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), translation)

    @property
    def position(self) -> np.ndarray:
        """Translation, in meters, in the destination frame."""
        return self.matrix[:3, 3]

    @property
    def yaw(self) -> float:
        """Yaw of the local x axis projected into the destination XY plane."""
        return float(np.arctan2(self.matrix[1, 0], self.matrix[0, 0]))

    def inverse(self) -> "Pose":
        """Invert a rigid transform without a general matrix inversion."""
        rotation = self.matrix[:3, :3].T
        return Pose.of(rotation, -rotation @ self.position)

    def __matmul__(self, other: "Pose") -> "Pose":
        """Compose A_T_B @ B_T_C into A_T_C."""
        return Pose(self.matrix @ other.matrix)


@dataclass(frozen=True)
class TagSpec:
    """Known tag mounting; tag x right, y up, z outward from the printed face."""

    tag_id: int
    black_size_m: float
    parent_from_tag: Pose


def cube_tags(side_m: float = .025) -> tuple[TagSpec, ...]:
    """Cube +Z,+X,+Y,-X,-Y tags; side-tag y points up along cube +Z."""
    result = [TagSpec(1, .020, Pose.of(np.eye(3), [0, 0, side_m / 2]))]
    for tag_id, normal in zip(range(2, 6), ([1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]), strict=True):
        z = np.asarray(normal, dtype=float)
        y = np.array([0., 0., 1.])
        rotation = np.column_stack([np.cross(y, z), y, z])
        result.append(TagSpec(tag_id, .020, Pose.of(rotation, z * side_m / 2)))
    return tuple(result)


def rotation_error(a: Pose, b: Pose) -> float:
    """Full rotation discrepancy in radians, not only planar yaw."""
    cosine = (np.trace(a.matrix[:3, :3].T @ b.matrix[:3, :3]) - 1) / 2
    return float(np.arccos(np.clip(cosine, -1, 1)))
