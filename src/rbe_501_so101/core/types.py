"""Core Layer 0 domain types, exceptions, world-state models, and planning/control DTOs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

import numpy as np

from rbe_501_so101.core.arrays import freeze_array
from rbe_501_so101.core.config import ARM_DOF
from rbe_501_so101.core.config import FeedforwardAndGraspConfig as FeedforwardAndGraspConfig
from rbe_501_so101.core.config import SkillConfig as SkillConfig
from rbe_501_so101.core.enums import (
    ActionMode as ActionMode,
)
from rbe_501_so101.core.enums import (
    AnchorMode as AnchorMode,
)
from rbe_501_so101.core.enums import (
    AprilTagDictionary as AprilTagDictionary,
)
from rbe_501_so101.core.enums import (
    FailureCategory as FailureCategory,
)
from rbe_501_so101.core.enums import (
    LocalizationSource as LocalizationSource,
)
from rbe_501_so101.core.enums import (
    LoweringStatus as LoweringStatus,
)
from rbe_501_so101.core.enums import (
    MassMode as MassMode,
)
from rbe_501_so101.core.enums import (
    ObsSchema as ObsSchema,
)
from rbe_501_so101.core.enums import (
    PhysicalSetupStatus as PhysicalSetupStatus,
)
from rbe_501_so101.core.enums import (
    PlannedSegmentPhase as PlannedSegmentPhase,
)
from rbe_501_so101.core.enums import (
    RenderMode as RenderMode,
)
from rbe_501_so101.core.enums import (
    RlResidualPhase as RlResidualPhase,
)
from rbe_501_so101.core.enums import (
    SkillPhase as SkillPhase,
)
from rbe_501_so101.core.enums import (
    TaskName as TaskName,
)
from rbe_501_so101.core.enums import (
    TimeScalingProfile as TimeScalingProfile,
)
from rbe_501_so101.core.enums import (
    TouchdownTrigger as TouchdownTrigger,
)
from rbe_501_so101.core.enums import (
    WorkspaceZoneId as WorkspaceZoneId,
)
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose


class SafetyAbortSeverity(StrEnum):
    """Distinguish recoverable soft aborts from hard faults that must hold in place."""

    SOFT = "soft"
    HARD = "hard"


class SafetyAbort(RuntimeError):
    """Raised when a hardware or simulated run must stop; carries the violated rule and severity."""

    def __init__(
        self,
        message: str,
        *,
        severity: SafetyAbortSeverity = SafetyAbortSeverity.SOFT,
        category: FailureCategory = FailureCategory.SAFETY_ABORT,
    ) -> None:
        super().__init__(message)
        self.severity = severity
        self.category = category


class PlanningError(RuntimeError):
    """Raised when workspace bounds, IK convergence, or up-front clearance validation fails."""

    def __init__(self, message: str, *, category: FailureCategory = FailureCategory.IK_UNREACHABLE) -> None:
        super().__init__(message)
        self.category = category


class LocalizationError(ValueError):
    """Raised when a required perception measurement is missing, stale, ambiguous, or inconsistent."""

    def __init__(self, message: str, *, category: FailureCategory = FailureCategory.PERCEPTION_MISS) -> None:
        super().__init__(message)
        self.category = category


class RecoverableSkillFailure(RuntimeError):
    """Raised when a skill fails in a retryable way (e.g., missed grasp or carry slip)."""

    def __init__(self, message: str, *, category: FailureCategory = FailureCategory.NONE) -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True, slots=True)
class RobotState:
    """Snapshot of the robot after a control step (arm joints first, then gripper)."""

    qpos: np.ndarray
    qvel: np.ndarray
    q_cmd: np.ndarray
    tcp_pos: np.ndarray

    def __post_init__(self) -> None:
        """Freeze joint and TCP arrays so snapshots cannot be mutated across layers."""
        object.__setattr__(self, "qpos", freeze_array(self.qpos))
        object.__setattr__(self, "qvel", freeze_array(self.qvel))
        object.__setattr__(self, "q_cmd", freeze_array(self.q_cmd))
        object.__setattr__(self, "tcp_pos", freeze_array(self.tcp_pos, shape=(3,)))

    @property
    def arm_qpos(self) -> np.ndarray:
        """Read-only 5-DOF measured arm joint angles (rad)."""
        return self.qpos[:ARM_DOF]

    @property
    def gripper_qpos(self) -> float:
        """Measured gripper joint angle (rad)."""
        return float(self.qpos[ARM_DOF])

    @property
    def arm_qvel(self) -> np.ndarray:
        """Read-only 5-DOF measured arm joint velocities (rad/s)."""
        return self.qvel[:ARM_DOF]

    @property
    def arm_q_cmd(self) -> np.ndarray:
        """Read-only 5-DOF commanded arm joint angles (rad)."""
        return self.q_cmd[:ARM_DOF]

    @property
    def gripper_q_cmd(self) -> float:
        """Commanded gripper joint angle (rad)."""
        return float(self.q_cmd[ARM_DOF])


@dataclass(frozen=True, slots=True)
class JointLimits:
    """Lower and upper position limits (radians) for the arm joints."""

    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self) -> None:
        """Freeze arm limit arrays."""
        object.__setattr__(self, "lower", freeze_array(self.lower))
        object.__setattr__(self, "upper", freeze_array(self.upper))


@dataclass(frozen=True, slots=True)
class ObjectState:
    """Pose summary of one simulated object: center `p_s` in world frame, resting height, and mass."""

    p_s: np.ndarray
    rest_z: float
    mass_kg: float

    def __post_init__(self) -> None:
        """Freeze world-frame object center array."""
        object.__setattr__(self, "p_s", freeze_array(self.p_s, shape=(3,), finite=False))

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

    def __post_init__(self) -> None:
        """Freeze waypoint joint and Cartesian arrays."""
        object.__setattr__(self, "waypoints_q", tuple(freeze_array(q) for q in self.waypoints_q))
        object.__setattr__(self, "waypoints_xyz", tuple(freeze_array(p, shape=(3,)) for p in self.waypoints_xyz))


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


@dataclass(frozen=True, slots=True)
class TrackingCommand:
    """Output of one 30 Hz residual tracking control step."""

    delta_arm_rad: np.ndarray
    raw_residual_rad: np.ndarray
    applied_residual_rad: np.ndarray
    shield_alpha: float

    def __post_init__(self) -> None:
        """Freeze command and residual arrays."""
        object.__setattr__(self, "delta_arm_rad", freeze_array(self.delta_arm_rad))
        object.__setattr__(self, "raw_residual_rad", freeze_array(self.raw_residual_rad))
        object.__setattr__(self, "applied_residual_rad", freeze_array(self.applied_residual_rad))


@dataclass(frozen=True, slots=True)
class BodyVelocity:
    """World-frame linear (m/s) and angular (rad/s) velocity of a rigid body."""

    linear_m_s: np.ndarray
    angular_rad_s: np.ndarray

    def __post_init__(self) -> None:
        """Freeze `(3,)` linear and angular velocity vectors."""
        object.__setattr__(self, "linear_m_s", freeze_array(self.linear_m_s, shape=(3,)))
        object.__setattr__(self, "angular_rad_s", freeze_array(self.angular_rad_s, shape=(3,)))


@dataclass(frozen=True, slots=True)
class ObjectPlacement:
    """World-frame resting placement and mass of one simulated object."""

    xyz_world_m: np.ndarray
    yaw_rad: float
    mass_kg: float

    def __post_init__(self) -> None:
        """Freeze `(3,)` world position and validate positive mass."""
        object.__setattr__(self, "xyz_world_m", freeze_array(self.xyz_world_m, shape=(3,)))
        if self.mass_kg <= 0.0:
            raise ValueError(f"mass_kg must be positive, got {self.mass_kg}")


@dataclass(frozen=True, slots=True)
class ShieldProjection:
    """Safety-shielded 5D arm residual (rad) and scaling factor `alpha in [0, 1]`."""

    residual_rad: np.ndarray
    alpha: float

    def __post_init__(self) -> None:
        """Freeze residual vector and validate `alpha in [0, 1]`."""
        object.__setattr__(self, "residual_rad", freeze_array(self.residual_rad))
        if not (0.0 <= self.alpha <= 1.0):
            raise ValueError(f"Shield alpha must be in [0, 1], got {self.alpha}")


@dataclass(frozen=True, slots=True)
class GraspTelemetrySample:
    """One jaw position (%) and normalized motor load fraction reading for grasp confirmation."""

    measured_pct: float
    load_fraction: float


@dataclass(frozen=True, slots=True)
class ArmObservationPoseDeg:
    """Six-joint observation/park posture in LeRobot degrees/percent."""

    shoulder_pan: float
    shoulder_lift: float
    elbow_flex: float
    wrist_flex: float
    wrist_roll: float
    gripper: float

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        """Return joint angles as a 6-tuple in canonical joint order."""
        return (
            self.shoulder_pan,
            self.shoulder_lift,
            self.elbow_flex,
            self.wrist_flex,
            self.wrist_roll,
            self.gripper,
        )


@dataclass(frozen=True, slots=True)
class StackRunOutcome:
    """Aggregate result of executing all requested stacking levels."""

    success: bool
    failure_reason: str
    stacked_levels: int
    level_errors_mm: tuple[float, ...]
    retries_used: int
    failure_category: FailureCategory = FailureCategory.NONE


@dataclass(frozen=True, slots=True)
class StackLevelOutcome:
    """Result of picking, placing, and verifying one level in a multi-cube stack."""

    success: bool
    failure_reason: str
    xy_error_mm: float | None
    retries_used: int
    failure_category: FailureCategory = FailureCategory.NONE


@dataclass(frozen=True, slots=True)
class LevelStabilityVerdict:
    """Post-placement stability check verdict for one stacked cube."""

    stable: bool
    reason: str
    xy_error_mm: float | None


@dataclass(frozen=True, slots=True)
class RungCOutcome:
    """Result of executing full pick-and-place Rung C."""

    success: bool
    final_xy_error_mm: float | None


@dataclass(frozen=True, slots=True)
class GraspConfirmResult:
    """Outcome of closing the gripper and confirming grasp contact."""

    confirmed: bool
    measured_pct: float


@dataclass(frozen=True, slots=True)
class SceneObservationSummary:
    """Compact JSON-compatible summary of one `SceneObservation` persisted on `TaskTrialResult`."""

    object_ids: tuple[str, ...]
    anchor_ids: tuple[int, ...]
    timestamp_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the canonical trial JSON schema."""
        return {
            "objects": list(self.object_ids),
            "anchors": list(self.anchor_ids),
            "timestamp_s": float(self.timestamp_s),
        }


@dataclass(frozen=True, slots=True)
class AnomalySnapshot:
    """Fallback JSON-compatible anomaly summary when a detector record has no `.to_dict()`."""

    detail: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize anomaly snapshot to a JSON dictionary."""
        if self.payload:
            return dict(self.payload)
        return {"detail": self.detail}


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


@dataclass(frozen=True, slots=True)
class SceneImage:
    """Immutable calibrated RGB frame passed across perception and embodied planner boundaries."""

    rgb: np.ndarray
    intrinsic: np.ndarray
    distortion: np.ndarray
    timestamp_s: float
    camera_id: str = "overhead_c920s"

    def __post_init__(self) -> None:
        """Validate 3-channel uint8 RGB image and intrinsics, freezing all arrays read-only."""
        raw = np.asarray(self.rgb)
        if raw.ndim != 3 or raw.shape[2] != 3:
            raise ValueError(f"Expected RGB image shape (H, W, 3), got {raw.shape}")
        object.__setattr__(self, "rgb", freeze_array(raw, finite=False, dtype=np.uint8))
        object.__setattr__(self, "intrinsic", freeze_array(self.intrinsic, shape=(3, 3)))
        object.__setattr__(self, "distortion", freeze_array(self.distortion))


@dataclass(frozen=True, slots=True)
class RoiTransform:
    """Explicit mapping between full-frame pixels, cropped ROI pixels, and normalized `[y, x]` coordinates."""

    x0: int
    y0: int
    width: int
    height: int
    full_width: int
    full_height: int

    def __post_init__(self) -> None:
        """Validate non-empty crop rectangle strictly inside full-frame dimensions."""
        if self.full_width < 1 or self.full_height < 1:
            raise ValueError("full_width and full_height must be >= 1")
        if self.width < 1 or self.height < 1:
            raise ValueError("ROI width and height must be >= 1")
        if self.x0 < 0 or self.y0 < 0:
            raise ValueError(f"ROI origin must be non-negative, got ({self.x0}, {self.y0})")
        if self.x0 + self.width > self.full_width or self.y0 + self.height > self.full_height:
            raise ValueError("ROI rectangle exceeds full-frame dimensions")

    def to_roi(self, xy_full: np.ndarray | tuple[float, float] | list[float]) -> np.ndarray:
        """Convert full-frame `(x, y)` pixel coordinate(s) into ROI-local coordinates."""
        pts = np.asarray(xy_full, dtype=float)
        return pts - np.array([self.x0, self.y0], dtype=float)

    def to_full_frame(self, xy_roi: np.ndarray | tuple[float, float] | list[float]) -> np.ndarray:
        """Convert ROI-local `(x, y)` pixel coordinate(s) into full-frame coordinates."""
        pts = np.asarray(xy_roi, dtype=float)
        return pts + np.array([self.x0, self.y0], dtype=float)

    def from_norm_1000(
        self,
        yx_norm: np.ndarray | tuple[float, float] | list[float],
        *,
        in_roi: bool = False,
    ) -> np.ndarray:
        """Convert normalized `[y, x]` in `[0, 1000]` to full-frame `(x, y)` pixels."""
        arr = np.asarray(yx_norm, dtype=float)
        y_frac = arr[..., 0] / 1000.0
        x_frac = arr[..., 1] / 1000.0
        if in_roi:
            return np.stack([self.x0 + x_frac * self.width, self.y0 + y_frac * self.height], axis=-1)
        return np.stack([x_frac * self.full_width, y_frac * self.full_height], axis=-1)


@dataclass(frozen=True, slots=True)
class ObjectMask:
    """Single detected instance mask produced by an `ObjectMaskDetector`."""

    mask: np.ndarray
    score: float
    label: str = "cube"
    bbox_xyxy: tuple[int, int, int, int] = (0, 0, 0, 0)

    def __post_init__(self) -> None:
        """Freeze boolean `(H, W)` mask read-only."""
        arr = np.asarray(self.mask)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D mask array (H, W), got {arr.shape}")
        object.__setattr__(self, "mask", freeze_array(arr, finite=False, dtype=np.bool_))


@dataclass(frozen=True)
class ToolSpec:
    """Declarative tool descriptor exposed to embodied planners."""

    name: str
    description: str
    parameters_schema: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SymbolicToolCall:
    """Validated symbolic action emitted by an `EmbodiedPlanner`."""

    name: str
    args: Mapping[str, Any] = field(default_factory=dict)
    rationale: str = ""
    call_id: str = ""


@dataclass(frozen=True)
class PlannerDecision:
    """Planner output wrapping one `SymbolicToolCall` and provenance metadata."""

    tool_call: SymbolicToolCall
    raw_text: str = ""
    latency_ms: float = 0.0
    model_id: str = ""


@dataclass(frozen=True)
class TrackingContext:
    """Optional task-level context passed through `SegmentTracker` and `ObservationBuilder`."""

    support_top_z_m: float | None = None
    target_level: int = 0
    image: SceneImage | None = None
    task_extras: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ObsBuildInput:
    """Structured per-tick inputs passed into `ObservationBuilder.build()`."""

    state: RobotState
    q_ref: np.ndarray
    g_ff: np.ndarray
    cart_err_m: np.ndarray
    last_residual_rad: np.ndarray
    phase: str
    phase_progress: float
    is_grasped: bool
    pinch_z_actual_m: float = 0.0
    context: TrackingContext = field(default_factory=TrackingContext)


@dataclass(frozen=True)
class ObjectSpec:
    """Known physical and visual properties of a manipulable cube or workspace object."""

    object_id: str
    side_m: float
    color_hsv: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
    top_tag_id: int | None = None
    mass_kg: float = 0.015
    rgba: tuple[float, float, float, float] = (0.15, 0.35, 0.85, 1.0)
    extents_m: tuple[float, float, float] | None = None

    @property
    def resolved_extents_m(self) -> tuple[float, float, float]:
        """Full `(dx, dy, dz)` bounding dimensions in meters."""
        return self.extents_m if self.extents_m is not None else (self.side_m, self.side_m, self.side_m)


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
    extents_m: tuple[float, float, float] | None = None

    @property
    def resolved_extents_m(self) -> tuple[float, float, float]:
        """Full `(dx, dy, dz)` bounding dimensions in meters."""
        return self.extents_m if self.extents_m is not None else (self.side_m, self.side_m, self.side_m)


@dataclass(frozen=True, slots=True)
class AssociationOutcome:
    """Result of matching raw detections against tracked `WorldModel` objects."""

    matched: tuple[tuple[str, DetectedObject], ...]
    unmatched_prior_ids: tuple[str, ...]
    unmatched_detections: tuple[DetectedObject, ...]


@dataclass(frozen=True)
class SceneObservation:
    """Stateless output of one stationary capture (camera or simulated observer)."""

    objects: tuple[DetectedObject, ...]
    zones: Mapping[str, FramePose]
    base_from_camera: FramePose
    anchor_ids: tuple[int, ...]
    timestamp_s: float
    image: SceneImage | None = None

    @property
    def world_from_camera(self) -> FramePose:
        """Canonical alias for the registered camera pose (strictly `WORLD` in Phase 0B+ observers)."""
        return self.base_from_camera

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
    is_visible: bool = True
    last_observed_s: float | None = None
    extents_m: tuple[float, float, float] | None = None

    @property
    def resolved_extents_m(self) -> tuple[float, float, float]:
        """Full `(dx, dy, dz)` bounding dimensions in meters."""
        return self.extents_m if self.extents_m is not None else (self.side_m, self.side_m, self.side_m)


@dataclass(frozen=True, slots=True)
class ObstacleBox:
    """Axis-aligned (or yaw-oriented) static obstacle bounding box used by `CollisionScene`."""

    object_id: str
    center_world_m: np.ndarray
    half_extents_m: np.ndarray
    yaw_rad: float = 0.0

    def __post_init__(self) -> None:
        """Freeze center and half-extent vectors."""
        object.__setattr__(self, "center_world_m", freeze_array(self.center_world_m, shape=(3,)))
        object.__setattr__(self, "half_extents_m", freeze_array(self.half_extents_m, shape=(3,)))


@dataclass(frozen=True, slots=True)
class HeldObjectSpec:
    """Geometry of an object currently grasped between the gripper jaws."""

    object_id: str
    half_extents_m: np.ndarray

    def __post_init__(self) -> None:
        """Freeze half-extent vector."""
        object.__setattr__(self, "half_extents_m", freeze_array(self.half_extents_m, shape=(3,)))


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
    """Immutable task-level belief over all objects strictly in `FrameId.WORLD`."""

    objects: Mapping[str, TrackedObject] = field(default_factory=dict)
    held_object_id: str | None = None

    def get(self, object_id: str) -> TrackedObject:
        """Look up a tracked object by ID, raising `KeyError` if absent."""
        return self.objects[object_id]

    def with_observation(
        self,
        obs: SceneObservation,
        *,
        converter: FrameConverter | None = None,
        associator: Any = None,
    ) -> WorldModel:
        """Merge a raw `SceneObservation` into the `WORLD`-only belief via `ObjectAssociator`."""
        from rbe_501_so101.core.matching import Hungarian3DAssociator

        dets = tuple(
            _to_world_detection(det, converter)
            for det in obs.objects
            if not (det.object_id == self.held_object_id and det.source in _UNIQUE_ID_SOURCES)
        )
        updated = dict(self.objects)
        stationary_prior = {
            oid: obj
            for oid, obj in self.objects.items()
            if oid != self.held_object_id and obj.status is not ObjectStatus.IN_HAND
        }
        active_assoc = associator if associator is not None else Hungarian3DAssociator()
        outcome = active_assoc.associate(stationary_prior, dets)

        for prior_id, det in outcome.matched:
            prev = updated[prior_id]
            updated[prior_id] = _tracked_from_detection(prior_id, det, obs.timestamp_s, prev=prev)

        for pid in outcome.unmatched_prior_ids:
            updated[pid] = replace(updated[pid], is_visible=False)
        for det in outcome.unmatched_detections:
            updated[det.object_id] = _tracked_from_detection(det.object_id, det, obs.timestamp_s, prev=None)
        return WorldModel(objects=updated, held_object_id=self.held_object_id)

    def mark_picked(self, object_id: str) -> WorldModel:
        """Transition `object_id` to `ObjectStatus.IN_HAND` and set `held_object_id`."""
        if object_id not in self.objects:
            raise KeyError(f"Cannot pick unknown object '{object_id}'")
        updated = dict(self.objects)
        updated[object_id] = replace(updated[object_id], status=ObjectStatus.IN_HAND, support_id=None)
        return WorldModel(objects=updated, held_object_id=object_id)

    def mark_dropped(self, object_id: str) -> WorldModel:
        """Clear `held_object_id` after encoder-confirmed slip and mark `object_id` hidden until re-observed."""
        if object_id not in self.objects:
            raise KeyError(f"Cannot mark unknown object '{object_id}' dropped")
        updated = dict(self.objects)
        updated[object_id] = replace(
            updated[object_id],
            status=ObjectStatus.OCCLUDED,
            support_id=None,
            is_visible=False,
        )
        held = None if self.held_object_id == object_id else self.held_object_id
        return WorldModel(objects=updated, held_object_id=held)

    def mark_placed(
        self,
        object_id: str,
        pose: FramePose,
        *,
        support_id: str | None,
    ) -> WorldModel:
        """Transition `object_id` from `IN_HAND` to `ON_TABLE` or `STACKED` at `pose` in `WORLD`."""
        if object_id not in self.objects:
            raise KeyError(f"Cannot place unknown object '{object_id}'")
        if pose.frame is not FrameId.WORLD:
            raise ValueError(f"WorldModel.mark_placed requires FrameId.WORLD pose, got {pose.frame}")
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
        """Build a world-frame `CollisionScene` snapshot including occluded/hidden stationary objects."""
        obstacles: list[ObstacleBox] = []
        held_spec: HeldObjectSpec | None = None
        for obj in self.objects.values():
            half = np.asarray(obj.resolved_extents_m, dtype=float) / 2.0
            if obj.object_id == self.held_object_id or obj.status is ObjectStatus.IN_HAND:
                held_spec = HeldObjectSpec(object_id=obj.object_id, half_extents_m=half)
                continue
            world_fp = _resolve_world_pose(obj.pose, converter, obj.object_id)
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


_UNIQUE_ID_SOURCES: frozenset[str] = frozenset(
    {str(LocalizationSource.APRILTAG_PLANAR), str(LocalizationSource.SIM_GROUND_TRUTH), "sim"}
)


def _resolve_world_pose(pose: FramePose, converter: FrameConverter | None, label: str) -> FramePose:
    """Return `pose` in `FrameId.WORLD` using explicit `converter` or fail fast."""
    if pose.frame is FrameId.WORLD:
        return pose
    if converter is not None:
        return converter.to_world(pose)
    raise ValueError(f"WorldModel requires FrameId.WORLD for '{label}', got {pose.frame}")


def _to_world_detection(det: DetectedObject, converter: FrameConverter | None) -> DetectedObject:
    """Ensure detection pose is in `FrameId.WORLD` (converting only when `converter` is explicit)."""
    world_pose = _resolve_world_pose(det.pose, converter, det.object_id)
    return det if world_pose is det.pose else replace(det, pose=world_pose)


def _tracked_from_detection(
    object_id: str,
    det: DetectedObject,
    timestamp_s: float,
    *,
    prev: TrackedObject | None,
) -> TrackedObject:
    """Build a visible `TrackedObject` from a `WORLD`-frame detection and optional prior."""
    status = ObjectStatus.STACKED if det.stack_level > 0 else ObjectStatus.ON_TABLE
    support_id = prev.support_id if (prev is not None and det.stack_level > 0) else None
    return TrackedObject(
        object_id=object_id,
        pose=det.pose,
        side_m=det.side_m,
        status=status,
        support_id=support_id,
        stack_level=det.stack_level,
        confidence=det.confidence,
        source=det.source,
        is_visible=True,
        last_observed_s=float(timestamp_s),
        extents_m=det.extents_m if det.extents_m is not None else (prev.extents_m if prev is not None else None),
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


@dataclass(frozen=True, slots=True)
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
    max_stack_level: int = 1
    downward_ff_scale: float = 1.0
    held_jaw_offset_m: float = 0.0
    control_dt_s: float = 1.0 / 30.0
    vecnormalize_sha256: str | None = None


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
    failure_category: FailureCategory = FailureCategory.NONE

    def to_dict(self) -> dict[str, Any]:
        """Serialize trial record to a JSON-compatible dictionary."""
        return {
            "task": self.task,
            "rung": str(self.rung),
            "success": self.success,
            "failure_reason": self.failure_reason,
            "failure_category": str(self.failure_category),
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
