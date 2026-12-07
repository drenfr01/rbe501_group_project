"""Core Layer 0 domain types, exceptions, world-state models, and planning/control DTOs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

import numpy as np

from rbe_501_so101.core.enums import LoweringStatus, TouchdownTrigger
from rbe_501_so101.core.geometry import FrameConverter, FramePose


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
class PickPlan:
    """Pre-validated hover -> descend -> lift trajectory for picking one object."""

    object_id: str
    cube_world_m: np.ndarray
    cube_yaw_rad: float
    wrist_roll_branch_offset_rad: float
    min_clearance_m: float
    hover: PlannedSegment
    descend: PlannedSegment
    lift: PlannedSegment
    jaw_axis_world: np.ndarray


@dataclass(frozen=True)
class PlacePlan:
    """Pre-validated carry -> lower -> retreat trajectory for placing at an arbitrary 3D pose."""

    target_world_m: np.ndarray
    target_yaw_rad: float | None
    carry_z_world_m: float
    min_clearance_m: float
    carry: PlannedSegment
    lower_approach: PlannedSegment
    lower_full: PlannedSegment
    retreat: PlannedSegment
    jaw_axis_dest: np.ndarray


@dataclass(frozen=True)
class TransferPlan:
    """Jointly validated pick + carry + place plan sharing one `wrist_roll` branch."""

    object_id: str
    cube_world_m: np.ndarray
    target_world_m: np.ndarray
    wrist_roll_branch_offset_rad: float
    min_clearance_m: float
    segments: Mapping[str, PlannedSegment]
    pick: PickPlan | None = None
    place: PlacePlan | None = None


@dataclass(frozen=True)
class TrackingCommand:
    """Output of one 30 Hz residual tracking control step."""

    delta_arm_rad: np.ndarray
    raw_residual_rad: np.ndarray
    applied_residual_rad: np.ndarray
    shield_alpha: float


@dataclass(frozen=True, slots=True)
class LoweringDecision:
    """Output of one `LoweringController.step()` tick."""

    status: LoweringStatus
    next_z_cmd_m: float
    trigger_reason: TouchdownTrigger | str = TouchdownTrigger.NONE


@dataclass(frozen=True, slots=True)
class AnomalyStepInput:
    """Structured per-tick telemetry bundle passed into `AnomalyDetector.record_step()`."""

    q_cmd: np.ndarray
    q_pos: np.ndarray
    q_vel: np.ndarray
    status: tuple[MotorStatus, ...]
    loop_dt_s: float
    phase: str = "run"
    phase_step: int = 0
    phase_budget: int = 0
    jaw_pct: float = 50.0
    jaw_cmd_pct: float = 50.0
    expect_empty_jaw: bool = False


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
    """Known physical and visual properties of a manipulable cube or workspace object."""

    object_id: str
    side_m: float
    color_hsv: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
    top_tag_id: int | None = None
    mass_kg: float = 0.015
    rgba: tuple[float, float, float, float] = (0.15, 0.35, 0.85, 1.0)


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
        converter: FrameConverter | None = None,
        exempt_object_ids: frozenset[str] = frozenset(),
    ) -> CollisionScene:
        """Build a world-frame `CollisionScene` snapshot from tracked static and held objects."""
        obstacles: list[ObstacleBox] = []
        held_spec: HeldObjectSpec | None = None
        for obj in self.objects.values():
            half = np.full(3, obj.side_m / 2.0, dtype=float)
            if obj.object_id == self.held_object_id or obj.status is ObjectStatus.IN_HAND:
                held_spec = HeldObjectSpec(object_id=obj.object_id, half_extents_m=half)
                continue
            if obj.status is ObjectStatus.OCCLUDED:
                continue
            world_fp = converter.to_world(obj.pose) if converter is not None else obj.pose
            obstacles.append(
                ObstacleBox(
                    object_id=obj.object_id,
                    center_world_m=world_fp.position.copy(),
                    half_extents_m=half,
                    yaw_rad=world_fp.yaw,
                )
            )
        return CollisionScene(
            static_obstacles=tuple(obstacles),
            held_object=held_spec,
            exempt_ids=exempt_object_ids,
        )


class RungMode(StrEnum):
    """Hardware-ladder execution stages shared across manipulation tasks."""

    HOVER = "rung_a_hover"
    PICK_LIFT = "rung_b_pick_lift"
    FULL = "rung_c_full"


@dataclass(frozen=True)
class PhaseTransitionRecord:
    """One skill or task state-machine transition emitted to telemetry and trial JSON."""

    step: int
    t_s: float
    from_phase: str
    to_phase: str
    reason: str
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class StepTraceRecord:
    """One 30 Hz control-loop trace sample for sim-vs-real replay and debugging."""

    step: int
    t_s: float
    phase: str
    phase_step: int
    qpos: tuple[float, ...]
    q_cmd: tuple[float, ...]
    qvel: tuple[float, ...]
    pinch_fk_m: tuple[float, float, float]
    jaw_pct: float
    is_cube_grasped: bool
    loop_dt_ms: float
    residual_deg: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SkillConfig:
    """Pure Layer 0 parameter bundle shared by composable manipulation skills."""

    observation_deg: tuple[float, float, float, float, float, float] = (-60.0, -45.0, 60.0, 20.0, 0.0, 45.0)
    park_duration_s: float = 2.0
    table_z_world_m: float = 0.48241
    cube_side_m: float = 0.0254
    open_rad: float = 0.7853981633974483
    grasp_rad: float = -0.17453292519943295
    close_steps: int = 30
    open_steps: int = 20
    settle_steps: int = 12
    hold_steps: int = 30
    max_retries: int = 2
    xy_success_tol_m: float = 0.010
    lift_height_m: float = 0.050
    carry_clearance_m: float = 0.050
    retreat_clearance_m: float = 0.040
    hover_clearance_m: float = 0.040
    arm_step_rad: float = 0.025
    guard_window_m: float = 0.015
    lower_floor_margin_m: float = -0.002
    lower_step_m: float = 0.002
    lower_max_steps: int = 60
    relax_steps: int = 6
    touchdown_speed_rad_s: float = 0.08
    touchdown_stall_z_m: float = 0.003
    touchdown_stall_steps: int = 4
    grasp_confirm_steps: int = 4
    slip_confirm_steps: int = 5
    control_dt_s: float = 1.0 / 30.0


@dataclass(frozen=True)
class PolicyMetadata:
    """Task-tagged RL checkpoint provenance and observation-contract metadata."""

    task: str
    obs_schema: str
    obs_dim: int
    schema: int
    history_len: int
    max_residual_rad: float
    calibration_provenance: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TaskTrialResult:
    """Task-tagged trial outcome, transitions, anomalies, and 30 Hz traces."""

    task: str
    rung: RungMode
    success: bool
    failure_reason: str
    retries_used: int
    final_xy_error_mm: float | None
    observations: tuple[dict[str, Any], ...]
    transitions: tuple[PhaseTransitionRecord, ...]
    anomalies: tuple[dict[str, Any], ...]
    steps: tuple[StepTraceRecord, ...]
    policy_info: dict[str, Any] | None = None
    calibration_provenance: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize trial record to a JSON-compatible dictionary."""
        return {
            "task": self.task,
            "rung": str(self.rung),
            "success": self.success,
            "failure_reason": self.failure_reason,
            "retries_used": self.retries_used,
            "final_xy_error_mm": self.final_xy_error_mm,
            "policy_info": self.policy_info,
            "calibration_provenance": self.calibration_provenance,
            "metrics": dict(self.metrics),
            "observations": list(self.observations),
            "transitions": [
                {
                    "step": t.step,
                    "t_s": t.t_s,
                    "from_phase": t.from_phase,
                    "to_phase": t.to_phase,
                    "reason": t.reason,
                    "metrics": dict(t.metrics),
                }
                for t in self.transitions
            ],
            "anomalies": list(self.anomalies),
            "steps": [
                {
                    "step": s.step,
                    "t_s": s.t_s,
                    "phase": s.phase,
                    "phase_step": s.phase_step,
                    "qpos": list(s.qpos),
                    "q_cmd": list(s.q_cmd),
                    "qvel": list(s.qvel),
                    "pinch_fk_m": list(s.pinch_fk_m),
                    "jaw_pct": s.jaw_pct,
                    "is_cube_grasped": s.is_cube_grasped,
                    "loop_dt_ms": s.loop_dt_ms,
                    "residual_deg": list(s.residual_deg),
                }
                for s in self.steps
            ],
        }
