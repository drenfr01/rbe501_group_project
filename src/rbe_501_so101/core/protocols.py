"""Layer 0 port protocols for Dependency Inversion across sim, hardware, skills, and RL."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from rbe_501_so101.core.geometry import FramePose, Pose
from rbe_501_so101.core.types import (
    AnomalyStepInput,
    AssociationOutcome,
    CollisionScene,
    DetectedObject,
    GraspState,
    JointLimits,
    LoweringDecision,
    MotorSettings,
    MotorStatus,
    ObjectMask,
    ObjectState,
    ObsBuildInput,
    PickPlan,
    PlacePlan,
    PlannedSegment,
    PlannerDecision,
    RobotState,
    RoiTransform,
    RungMode,
    SceneImage,
    SceneObservation,
    TaskTrialResult,
    ToolSpec,
    TrackedObject,
    TrackingCommand,
    TrackingContext,
    TransferPlan,
    WorldModel,
)


@runtime_checkable
class JointBus(Protocol):
    """Low-level motor bus transport in native LeRobot units (`<joint>.pos`, deg / 0-100)."""

    def read_positions(self) -> dict[str, float]:
        """Read current joint positions keyed by `<joint>.pos`."""
        ...

    def read_status(self) -> tuple[MotorStatus, ...]:
        """Read per-motor temperature, voltage, and load telemetry."""
        ...

    def read_settings(self) -> tuple[MotorSettings, ...]:
        """Read servo PID/torque register settings."""
        ...

    def send_positions(self, goal: dict[str, float]) -> dict[str, float]:
        """Send a joint goal keyed by `<joint>.pos`; return what was actually sent (possibly clipped)."""
        ...

    def set_torque(self, enabled: bool) -> None:
        """Enable or disable torque on every motor."""
        ...

    def limits_deg(self) -> dict[str, tuple[float, float]]:
        """Calibrated position range of every joint in LeRobot units."""
        ...

    def close(self) -> None:
        """Disconnect cleanly from the bus."""
        ...


@runtime_checkable
class Clock(Protocol):
    """Wall or simulated time source used by hardware controllers and loops."""

    def monotonic(self) -> float:
        """Monotonic timestamp in seconds."""
        ...

    def sleep(self, seconds: float) -> None:
        """Sleep for `seconds` (no-op or simulation step in test/sim clocks)."""
        ...


@runtime_checkable
class AbortToken(Protocol):
    """Cooperative cancellation handle polled during motion, ramps, and captures."""

    def check(self) -> None:
        """Raise `SafetyAbort` if an operator or OS signal has requested a stop."""
        ...


@runtime_checkable
class ForwardKinematics(Protocol):
    """Maps a full joint vector (arm joints, then gripper) to world-frame TCP XYZ (m)."""

    def forward(self, q: np.ndarray) -> np.ndarray:
        """Return world-frame gripper-site XYZ (m)."""
        ...


@runtime_checkable
class JointGoalSolver(Protocol):
    """Maps a Cartesian target to arm joint angles via inverse kinematics."""

    def joint_goal(self, target: np.ndarray, q_init: np.ndarray) -> np.ndarray:
        """Return arm joint angles (rad) that place the TCP at `target`."""
        ...


@runtime_checkable
class TimeScaler(Protocol):
    """Monotone normalized path schedule ``s(tau) in [0, 1]`` for ``tau in [0, 1]``."""

    @property
    def peak_speed_factor(self) -> float:
        """Maximum derivative ``max ds/dtau`` over ``[0, 1]``."""
        ...

    def scale(self, tau: float) -> float:
        """Normalized path progress ``s(tau)`` in ``[0, 1]``."""
        ...

    def speed_factor(self, tau: float) -> float:
        """Normalized path speed ``ds/dtau >= 0`` at ``tau in [0, 1]``."""
        ...


@runtime_checkable
class RobotBackend(Protocol):
    """Interface for any SO-101 (simulated or physical) driven by joint commands."""

    def reset(self, rng: np.random.Generator) -> RobotState:
        """Return the robot to its home pose and report the resulting state."""
        ...

    def apply_delta(self, delta_arm_rad: np.ndarray) -> None:
        """Add a relative change to the commanded arm joint angles."""
        ...

    def step(self) -> RobotState:
        """Advance one control period under the current command."""
        ...

    def joint_limits(self) -> JointLimits:
        """Return the arm joint position limits."""
        ...

    def close(self) -> None:
        """Release all resources held by the backend."""
        ...


@runtime_checkable
class GraspBackend(RobotBackend, Protocol):
    """Simulated manipulation backend with object placement, gripper control, and grasp sensing."""

    def place_object(self, p_s: np.ndarray, yaw_rad: float, mass_kg: float) -> None:
        """Place the target object at rest at `p_s` with `yaw_rad` and `mass_kg`."""
        ...

    def apply_gripper_delta(self, delta_rad: float) -> None:
        """Add a relative change to the commanded gripper angle."""
        ...

    def grasp_state(self) -> GraspState:
        """Return robot, pinch point, object pose, and contact grasp status."""
        ...


@runtime_checkable
class SimWorldBackend(RobotBackend, Protocol):
    """Multi-object simulation backend interface backing RL training and physics SIL."""

    def sync_to_pose(self, q_full: np.ndarray) -> RobotState:
        """Teleport simulated joints and servo/delay queues cleanly to `q_full`."""
        ...

    def place_objects(self, placements: Mapping[str, tuple[np.ndarray, float, float]]) -> None:
        """Place multiple named objects by `(xyz_world_m, yaw_rad, mass_kg)`."""
        ...

    def object_state(self, object_id: str) -> ObjectState:
        """Return world-frame state of `object_id`."""
        ...

    def object_pose(self, object_id: str) -> FramePose:
        """Return world-frame SE(3) `FramePose` of `object_id`."""
        ...

    def object_poses(self) -> Mapping[str, FramePose]:
        """Return world-frame `FramePose` for all tracked scene objects."""
        ...

    def grasp_state(self, object_id: str = "cube_0") -> GraspState:
        """Return grasp state relative to `object_id`."""
        ...


@runtime_checkable
class HardwareCapabilities(Protocol):
    """Hardware and sim-bus capabilities beyond the base `RobotBackend` loop."""

    @property
    def max_gripper_step_rad(self) -> float:
        """Maximum gripper command change allowed in a single control step (rad)."""
        ...

    @property
    def last_loop_dt_s(self) -> float:
        """Measured elapsed duration of the previous control step (s)."""
        ...

    def apply_gripper_delta(self, delta_rad: float) -> None:
        """Integrate a rate-limited, range-clipped gripper delta (rad)."""
        ...

    def set_gripper_rad(self, target_rad: float) -> None:
        """Advance the gripper command toward `target_rad` within the per-step rate cap."""
        ...

    def gripper_limits_rad(self) -> tuple[float, float]:
        """Safe `(lower, upper)` gripper limits in sim radians."""
        ...

    def gripper_pct_from_rad(self, angle_rad: float) -> float:
        """Convert sim gripper radians to LeRobot percentage (0-100)."""
        ...

    def gripper_rad_from_pct(self, percent: float) -> float:
        """Convert LeRobot percentage (0-100) to sim gripper radians."""
        ...

    def latest_status(self) -> tuple[MotorStatus, ...]:
        """Most recently polled motor status snapshot."""
        ...

    def ramp_to(self, goal_q_rad: np.ndarray, duration_s: float) -> RobotState:
        """Smoothly ramp all joints to `goal_q_rad` under safety checks."""
        ...

    def reset_control_clock(self) -> None:
        """Reset monotonic loop deadline, velocity baseline, and overrun streak after pauses."""
        ...


@runtime_checkable
class GraspHardwareBackend(RobotBackend, HardwareCapabilities, Protocol):
    """Combined protocol for physical or sim-bus manipulation backends."""


@runtime_checkable
class SafetyChecker(Protocol):
    """Geometric and hardware-telemetry safety monitor."""

    def lowest_point_z(self, q: np.ndarray) -> float:
        """Lowest monitored world Z (m) for joint vector `q`."""
        ...

    def geom_clearance_m(self, q: np.ndarray) -> float:
        """Minimum distance (m) from collidable monitored arm/finger geoms to the table."""
        ...

    def clearance_margin(self, q: np.ndarray) -> float:
        """Meters above configured table/obstacle clearance (negative means violation)."""
        ...

    def check_command(self, q: np.ndarray) -> None:
        """Raise `SafetyAbort` if `q` violates table or obstacle clearance."""
        ...

    def check_status(self, status: tuple[MotorStatus, ...]) -> None:
        """Raise `SafetyAbort` on motor overheating or overload."""
        ...

    def record_timing(self, overran: bool) -> None:
        """Track consecutive control-loop overruns and abort at threshold."""
        ...

    def reset_timing(self) -> None:
        """Reset consecutive overrun counter after an intentional stationary pause."""
        ...


@runtime_checkable
class CollisionScenePort(Protocol):
    """Updatable live obstacle & held-object scene owned by a safety monitor."""

    @property
    def collision_scene(self) -> CollisionScene:
        """Currently active `CollisionScene` snapshot."""
        ...

    def set_collision_scene(self, scene: CollisionScene) -> None:
        """Replace the active static obstacles, held object, and exemptions."""
        ...


@runtime_checkable
class ResidualShield(Protocol):
    """Projects a raw joint-space residual into `[0, 1]` so the next command stays safe."""

    def project(
        self,
        q_ff: np.ndarray,
        q_cmd: np.ndarray,
        residual: np.ndarray,
        arm_rate_rad: float,
    ) -> tuple[np.ndarray, float]:
        """Return `(safe_residual, alpha)` where `alpha in [0, 1]`."""
        ...


@runtime_checkable
class AnomalyDetector(Protocol):
    """Runtime anomaly tracker for command/position/load/timing faults."""

    @property
    def records(self) -> Any:
        """Recorded anomalies collected so far."""
        ...

    def reset_continuity(self) -> None:
        """Reset step-to-step jump baseline after a park or ramp."""
        ...

    def record_step(self, step_input: AnomalyStepInput) -> Any:
        """Inspect one control step for command/position/load/timing anomalies."""
        ...


@runtime_checkable
class LoweringController(Protocol):
    """Proprioceptive Guarded Move controller for controlled object lowering."""

    def step(
        self,
        z_cmd_m: float,
        z_actual_m: float,
        max_arm_speed_rad_s: float,
        *,
        z_eff_cmd_m: float | None = None,
    ) -> LoweringDecision:
        """Advance one guarded-lowering tick and return the next lowering decision."""
        ...


@runtime_checkable
class SceneObserver(Protocol):
    """Stationary multi-object observer returning a stateless `SceneObservation`."""

    def capture(self, prior: WorldModel | None = None) -> SceneObservation:
        """Capture and localize workspace objects, optionally guided by `prior`."""
        ...


@runtime_checkable
class MotionPlanner(Protocol):
    """Pre-plans and safety-verifies manipulation trajectories before motion."""

    def pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray:
        """World-frame pinch-point XYZ (m) for joint configuration `q` (`held=True` uses closed-jaw frame)."""
        ...

    def tcp_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World-frame `(position_m, rotation_3x3)` of the TCP site."""
        ...

    def apply_gravity_ff(self, q_ref: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
        """Add bounded static gravity feedforward (`scale * torque / kp`) to arm joints."""
        ...

    def solve_cartesian_q(
        self,
        xyz_world: np.ndarray,
        jaw_axis_world: np.ndarray,
        q_seed: np.ndarray,
        gripper_rad: float,
        *,
        held: bool = False,
    ) -> np.ndarray:
        """Solve one Cartesian top-down pinch target from `q_seed`."""
        ...

    def plan_hover_world(
        self,
        target_world_m: np.ndarray,
        yaw_rad: float,
        q_start: np.ndarray,
        open_rad: float,
        *,
        hover_clearance_m: float | None = None,
    ) -> PlannedSegment:
        """Plan and verify a safe hover segment above an arbitrary 3D world pose."""
        ...

    def plan_pick(
        self,
        cube_world_m: np.ndarray,
        cube_yaw_rad: float,
        q_start: np.ndarray,
        *,
        object_id: str = "cube_0",
        open_rad: float,
        grasp_rad: float,
        placement_hint: np.ndarray | None = None,
    ) -> PickPlan:
        """Plan a standalone `hover -> descend -> lift` sequence."""
        ...

    def plan_place(
        self,
        start_world_m: np.ndarray,
        start_axis: np.ndarray,
        target_world_m: np.ndarray,
        q_start: np.ndarray,
        *,
        grasp_rad: float,
        open_rad: float,
        carry_z_world_m: float | None = None,
        target_yaw_rad: float | None = None,
        support_id: str | None = None,
    ) -> PlacePlan:
        """Plan `carry -> lower -> retreat` to an arbitrary 3D target."""
        ...

    def plan_transfer(
        self,
        cube_pose_world: Pose,
        target_pose_world: Pose,
        q_start: np.ndarray,
        *,
        object_id: str = "cube_0",
        open_rad: float,
        grasp_rad: float,
        carry_z_world_m: float | None = None,
        target_yaw_rad: float | None = None,
        support_id: str | None = None,
    ) -> TransferPlan:
        """Jointly evaluate all 4 `wrist_roll` branches across `pick + carry + place`."""
        ...


@runtime_checkable
class ResidualPolicy(Protocol):
    """Callable policy mapping a hardware-observable 139D observation to a 5D action in `[-1, 1]`."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return a 5-element float array of normalized residual commands."""
        ...


@runtime_checkable
class EvalPolicy(Protocol):
    """Step-callable policy interface shared by evaluation harnesses and operator wrappers."""

    def reset(self) -> None:
        """Reset any internal policy state at the start of an episode."""
        ...

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Return the action vector for `obs`."""
        ...


@runtime_checkable
class SegmentTracker(Protocol):
    """Shared 30 Hz step controller computing safe arm deltas along a planned segment."""

    def reset(self, qpos: np.ndarray | None = None, q_cmd: np.ndarray | None = None) -> None:
        """Reset observation history before starting a new episode or attempt."""
        ...

    def compute_step(
        self,
        *,
        state: RobotState,
        q_ref: np.ndarray,
        phase: str,
        phase_progress: float,
        is_grasped: bool,
        context: TrackingContext | None = None,
        policy: ResidualPolicy | None = None,
    ) -> TrackingCommand:
        """Compute one rate-limited, safety-shielded arm delta command."""
        ...


@runtime_checkable
class ObjectMaskDetector(Protocol):
    """Detects instance segmentation masks on a calibrated `SceneImage`."""

    def detect_masks(self, image: SceneImage, *, roi: RoiTransform | None = None) -> tuple[ObjectMask, ...]:
        """Return detected instance masks in full-frame (or ROI) coordinates."""
        ...


@runtime_checkable
class EmbodiedPlanner(Protocol):
    """System-2 embodied planner emitting validated symbolic tool calls."""

    def next_action(
        self,
        *,
        goal: str,
        world: WorldModel,
        image: SceneImage | None,
        tools: tuple[ToolSpec, ...],
        history: tuple[Mapping[str, Any], ...] = (),
    ) -> PlannerDecision:
        """Select the next symbolic action given goal, world belief, image, and tool specs."""
        ...


@runtime_checkable
class ArtifactStore(Protocol):
    """Storage abstraction for datasets, checkpoints, and trial artifacts (local or GCS)."""

    def upload_file(self, local_path: Path, remote_key: str) -> str:
        """Upload `local_path` to `remote_key` and return its URI."""
        ...

    def download_file(self, remote_key: str, local_path: Path) -> Path:
        """Download `remote_key` into `local_path` and return the local path."""
        ...

    def list_keys(self, prefix: str = "") -> tuple[str, ...]:
        """List stored object keys under `prefix`."""
        ...


@runtime_checkable
class ObservationBuilder(Protocol):
    """Shared RL observation builder used identically by Gym envs and live runners."""

    @property
    def obs_dim(self) -> int:
        """Flat observation vector length."""
        ...

    @property
    def obs_schema(self) -> str:
        """Versioned observation schema identifier."""
        ...

    def reset(self, qpos_arm: np.ndarray, q_cmd_arm: np.ndarray) -> None:
        """Pre-fill internal history buffers at the episode/segment start pose."""
        ...

    def build(self, step: ObsBuildInput) -> np.ndarray:
        """Build the flat `float32` observation vector for one control tick."""
        ...


@runtime_checkable
class LoweringStrategy(Protocol):
    """Injectable lowering phase strategy decoupling `PlaceSkill` from specific controllers."""

    def lower(
        self,
        ctx: Any,
        place_plan: PlacePlan,
        *,
        target_pose_world: Pose,
        support_z_world_m: float,
        context: TrackingContext,
    ) -> str:
        """Execute lowering down to release readiness and return the trigger reason."""
        ...


@runtime_checkable
class ObjectAssociator(Protocol):
    """Across-time detection-to-track associator operating strictly in `FrameId.WORLD`."""

    def associate(
        self,
        prior: Mapping[str, TrackedObject],
        detections: tuple[DetectedObject, ...],
    ) -> AssociationOutcome:
        """Associate `detections` against `prior` tracked objects."""
        ...


@runtime_checkable
class GraspGuard(Protocol):
    """Hardware-observable grasp confirmation and in-carry slip detector."""

    def reset(self) -> None:
        """Reset confirmation and slip debounce counters."""
        ...

    def update_confirm(self, measured_pct: float, gripper_load: float) -> bool:
        """Advance grasp confirmation debounce and return True once confirmed."""
        ...

    def confirm_grasp(self, samples: Any) -> bool:
        """Return True if jaw telemetry confirms the object is firmly grasped."""
        ...

    def check_retained(self, measured_pct: float) -> bool:
        """Return False if sustained jaw closure indicates object slip."""
        ...

    def is_holding(self, measured_pct: float) -> bool:
        """Return True iff `measured_pct` lies inside the calibrated held-object band."""
        ...


@runtime_checkable
class ManipulationTask(Protocol):
    """High-level manipulation task orchestrating composable skills."""

    @property
    def name(self) -> str:
        """Canonical task name (e.g., `pick_place` or `stacking`)."""
        ...

    def run(self, ctx: Any, *, rung: RungMode = RungMode.FULL, policy: ResidualPolicy | None = None) -> TaskTrialResult:
        """Execute `rung` of this task against `ctx` and return a task-tagged trial result."""
        ...


@runtime_checkable
class Skill(Protocol):
    """Composable manipulation primitive operating over shared `SkillContext`."""

    def run(self, ctx: Any) -> Any:
        """Execute this skill against `ctx` and return its typed outcome."""
        ...


@runtime_checkable
class CalibrationSource(Protocol):
    """Repository loading a validated `RobotCalibrationBundle`."""

    def load(self, *, require_live_vision: bool = False, require_gripper: bool = False) -> Any:
        """Load and cross-validate all physical calibration files."""
        ...


@runtime_checkable
class TrialRepository(Protocol):
    """Persistence boundary for per-trial telemetry artifacts."""

    def save(self, trial: Any) -> Path:
        """Persist a trial artifact and return its file path."""
        ...

    def load(self, path: Path) -> Any:
        """Load a persisted trial artifact from `path`."""
        ...


@runtime_checkable
class PolicyRepository(Protocol):
    """Persistence boundary for RL checkpoints and task-tagged metadata."""

    def load_policy(self, tag: str = "best") -> ResidualPolicy:
        """Load a policy artifact by tag."""
        ...


@dataclass(frozen=True)
class TaskPlugin:
    """Self-contained registration for one manipulation task in `TaskRegistry`."""

    name: str
    default_rl_config: Callable[[], Any]
    build_env_factory: Callable[..., Callable[[], Any]]
    build_task: Callable[..., Any]
    default_trials_dir: Path
