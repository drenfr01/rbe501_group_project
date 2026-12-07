"""Core Layer 0 domain types, exceptions, world-state models, and planning/control DTOs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum

import numpy as np

from rbe_501_so101.core.geometry import FramePose


class SafetyAbortSeverity(StrEnum):
    """Distinguish recoverable soft aborts from hard faults that must hold in place."""

    SOFT = "soft"
    HARD = "hard"


class SafetyAbort(RuntimeError):
    """Raised when a hardware or simulated run must stop; carries the violated rule and severity."""

    def __init__(self, message: str, *, severity: SafetyAbortSeverity = SafetyAbortSeverity.SOFT) -> None:
        super().__init__(message)
        self.severity = severity


class PlanningError(RuntimeError):
    """Raised when workspace bounds, IK convergence, or up-front clearance validation fails."""


@dataclass(frozen=True)
class RobotState:
    """Snapshot of the robot after a control step (arm joints first, then gripper)."""

    qpos: np.ndarray
    qvel: np.ndarray
    q_cmd: np.ndarray
    tcp_pos: np.ndarray


@dataclass(frozen=True)
class JointLimits:
    """Lower and upper position limits (radians) for the arm joints."""

    lower: np.ndarray
    upper: np.ndarray


@dataclass(frozen=True)
class ObjectState:
    """Pose summary of one simulated object: center `p_s` in world frame, resting height, and mass."""

    p_s: np.ndarray
    rest_z: float
    mass_kg: float

    @property
    def lift_m(self) -> float:
        """Height of the object center above where it rested at reset."""
        return float(self.p_s[2] - self.rest_z)


@dataclass(frozen=True)
class GraspState:
    """Robot and object state with two-pad contact status."""

    robot: RobotState
    p_pinch: np.ndarray
    obj: ObjectState
    grasped: bool


@dataclass(frozen=True)
class MotorStatus:
    """Motor telemetry readings affecting actuator capability: temperature, voltage, load."""

    name: str
    temperature_c: float
    voltage_v: float
    load_fraction: float


@dataclass(frozen=True)
class MotorSettings:
    """Servo register values affecting compliance and torque limits."""

    name: str
    p: int
    i: int
    d: int
    acceleration: int
    max_acceleration: int
    max_torque_limit: int
    protection_current: int
    overload_torque: int


@dataclass(frozen=True)
class PlannedSegment:
    """Validated, time-scaled joint-space and Cartesian waypoint sequence for one phase."""

    phase: str
    waypoints_q: tuple[np.ndarray, ...]
    waypoints_xyz: tuple[np.ndarray, ...]
    min_clearance_m: float


@dataclass(frozen=True)
class PlannedPickPlace:
    """Full pre-validated trajectory from hover through retreat, solved before motor motion."""

    cube_world_m: np.ndarray
    dest_world_m: np.ndarray
    cube_yaw_rad: float
    wrist_roll_branch_offset_rad: float
    min_clearance_m: float
    hover_cube: PlannedSegment
    descend: PlannedSegment
    lift: PlannedSegment
    carry: PlannedSegment
    lower_approach: PlannedSegment
    retreat: PlannedSegment


@dataclass(frozen=True)
class TransferPlan:
    """Jointly validated pick + carry + place plan sharing one `wrist_roll` branch."""

    object_id: str
    cube_world_m: np.ndarray
    target_world_m: np.ndarray
    wrist_roll_branch_offset_rad: float
    min_clearance_m: float
    segments: Mapping[str, PlannedSegment]


@dataclass(frozen=True)
class TrackingCommand:
    """Output of one 30 Hz residual tracking control step."""

    delta_arm_rad: np.ndarray
    raw_residual_rad: np.ndarray
    applied_residual_rad: np.ndarray
    shield_alpha: float


@dataclass(frozen=True)
class EpisodeMetrics:
    """Standardized per-episode performance metrics across tasks."""

    success: bool
    grasped: bool
    xy_error_mm: float | None
    steps: int
    total_return: float


@dataclass(frozen=True)
class ObjectSpec:
    """Known physical properties of a manipulable cube or workspace object."""

    object_id: str
    side_m: float
    color_hsv: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
    top_tag_id: int | None = None


@dataclass(frozen=True)
class DetectedObject:
    """One localized 3D object with explicit coordinate-frame provenance."""

    object_id: str
    pose: FramePose
    side_m: float
    source: str
    confidence: float
    yaw_mod90: bool = False
    stack_level: int = 0


@dataclass(frozen=True)
class SceneObservation:
    """Stateless output of one stationary capture (camera or simulated observer)."""

    objects: tuple[DetectedObject, ...]
    zones: Mapping[str, FramePose]
    base_from_camera: FramePose
    anchor_ids: tuple[int, ...]
    timestamp_s: float

    def object(self, object_id: str) -> DetectedObject:
        """Look up a detected object by ID, raising `KeyError` if absent."""
        for obj in self.objects:
            if obj.object_id == object_id:
                return obj
        raise KeyError(f"Object '{object_id}' not present in SceneObservation")


class ObjectStatus(StrEnum):
    """Task-level status of one tracked workspace object."""

    ON_TABLE = "on_table"
    IN_HAND = "in_hand"
    STACKED = "stacked"
    OCCLUDED = "occluded"


@dataclass(frozen=True)
class TrackedObject:
    """Stateful belief record for a single workspace object inside `WorldModel`."""

    object_id: str
    pose: FramePose
    side_m: float
    status: ObjectStatus = ObjectStatus.ON_TABLE
    support_id: str | None = None
    stack_level: int = 0
    confidence: float = 1.0
    source: str = ""


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned (or yaw-oriented) static obstacle bounding box used by `CollisionScene`."""

    object_id: str
    center_world_m: np.ndarray
    half_extents_m: np.ndarray
    yaw_rad: float = 0.0


@dataclass(frozen=True)
class HeldObjectSpec:
    """Geometry of an object currently grasped between the gripper jaws."""

    object_id: str
    half_extents_m: np.ndarray


@dataclass(frozen=True)
class CollisionScene:
    """Live collision state owned by `SafetyMonitor` (static towers + held object + exemptions)."""

    static_obstacles: tuple[ObstacleBox, ...] = ()
    held_object: HeldObjectSpec | None = None
    exempt_ids: frozenset[str] = frozenset()

    def active_obstacles(self) -> tuple[ObstacleBox, ...]:
        """Return static obstacles excluding any IDs currently exempted."""
        return tuple(box for box in self.static_obstacles if box.object_id not in self.exempt_ids)


@dataclass(frozen=True)
class WorldModel:
    """Immutable task-level belief over all objects, updated on Observe, Pick, and Place."""

    objects: Mapping[str, TrackedObject] = field(default_factory=dict)
    held_object_id: str | None = None

    def with_observation(self, obs: SceneObservation) -> WorldModel:
        """Merge a stateless `SceneObservation` into the tracked object map."""
        updated = dict(self.objects)
        for det in obs.objects:
            if det.object_id == self.held_object_id:
                continue
            prev = updated.get(det.object_id)
            status = ObjectStatus.STACKED if det.stack_level > 0 else ObjectStatus.ON_TABLE
            updated[det.object_id] = TrackedObject(
                object_id=det.object_id,
                pose=det.pose,
                side_m=det.side_m,
                status=status,
                support_id=prev.support_id if prev and det.stack_level > 0 else None,
                stack_level=det.stack_level,
                confidence=det.confidence,
                source=det.source,
            )
        return WorldModel(objects=updated, held_object_id=self.held_object_id)

    def mark_picked(self, object_id: str) -> WorldModel:
        """Transition `object_id` to `ObjectStatus.IN_HAND` and set `held_object_id`."""
        if object_id not in self.objects:
            raise KeyError(f"Cannot pick unknown object '{object_id}'")
        updated = dict(self.objects)
        updated[object_id] = replace(updated[object_id], status=ObjectStatus.IN_HAND, support_id=None)
        return WorldModel(objects=updated, held_object_id=object_id)

    def mark_placed(
        self,
        object_id: str,
        pose: FramePose,
        *,
        support_id: str | None,
    ) -> WorldModel:
        """Transition `object_id` from `IN_HAND` to `ON_TABLE` or `STACKED` at `pose`."""
        if object_id not in self.objects:
            raise KeyError(f"Cannot place unknown object '{object_id}'")
        updated = dict(self.objects)
        support_level = updated[support_id].stack_level + 1 if support_id and support_id in updated else 0
        status = ObjectStatus.STACKED if support_id is not None else ObjectStatus.ON_TABLE
        updated[object_id] = replace(
            updated[object_id],
            pose=pose,
            status=status,
            support_id=support_id,
            stack_level=support_level,
        )
        held = None if self.held_object_id == object_id else self.held_object_id
        return WorldModel(objects=updated, held_object_id=held)

    def to_collision_scene(
        self,
        *,
        exempt_object_ids: frozenset[str] = frozenset(),
    ) -> CollisionScene:
        """Build a `CollisionScene` snapshot from currently tracked static and held objects."""
        obstacles: list[ObstacleBox] = []
        held_spec: HeldObjectSpec | None = None
        for obj in self.objects.values():
            half = np.full(3, obj.side_m / 2.0, dtype=float)
            if obj.object_id == self.held_object_id or obj.status is ObjectStatus.IN_HAND:
                held_spec = HeldObjectSpec(object_id=obj.object_id, half_extents_m=half)
                continue
            if obj.status is ObjectStatus.OCCLUDED:
                continue
            obstacles.append(
                ObstacleBox(
                    object_id=obj.object_id,
                    center_world_m=obj.pose.position.copy(),
                    half_extents_m=half,
                    yaw_rad=obj.pose.yaw,
                )
            )
        return CollisionScene(
            static_obstacles=tuple(obstacles),
            held_object=held_spec,
            exempt_ids=exempt_object_ids,
        )
