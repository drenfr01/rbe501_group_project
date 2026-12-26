"""Shared mutable trial context and typed outcomes for composable manipulation skills."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rbe_501_so101.core.config import ARM_DOF
from rbe_501_so101.core.enums import FailureCategory, SkillPhase
from rbe_501_so101.core.geometry import FrameConverter
from rbe_501_so101.core.protocols import (
    AbortToken,
    AnomalyDetector,
    CollisionScenePort,
    GraspGuard,
    GraspHardwareBackend,
    LoweringController,
    LoweringStrategy,
    MotionPlanner,
    ObjectAssociator,
    ResidualPolicy,
    SceneObserver,
    SegmentTracker,
)
from rbe_501_so101.core.types import (
    AnomalyStepInput,
    PhaseTransitionRecord,
    PlannedSegment,
    RecoverableSkillFailure,
    RobotState,
    SceneObservation,
    SkillConfig,
    StepTraceRecord,
    TrackingContext,
    WorldModel,
)


@dataclass(frozen=True)
class ObserveOutcome:
    """Typed result returned by `ObserveSkill.run()`."""

    observation: SceneObservation
    world: WorldModel


@dataclass(frozen=True)
class PickOutcome:
    """Typed result returned by `PickSkill.run()`."""

    held_object_id: str
    lift_state: RobotState
    jaw_axis_world: np.ndarray


@dataclass(frozen=True)
class PlaceOutcome:
    """Typed result returned by `PlaceSkill.run()`."""

    object_id: str
    retreat_state: RobotState
    released: bool
    trigger_reason: str = ""


@dataclass
class SkillContext:
    """Mutable trial state and injected Layer 0 protocols shared across all skills."""

    backend: GraspHardwareBackend
    planner: MotionPlanner
    tracker: SegmentTracker
    grasp_guard: GraspGuard
    lowering_factory: Callable[[float], LoweringController]
    anomaly: AnomalyDetector
    observer: SceneObserver
    collision_scene: CollisionScenePort
    abort: AbortToken
    converter: FrameConverter
    config: SkillConfig = field(default_factory=SkillConfig)
    world: WorldModel = field(default_factory=WorldModel)
    last_state: RobotState | None = None
    phase: SkillPhase | str = SkillPhase.INIT
    step_count: int = 0
    elapsed_s: float = 0.0
    lowering_strategy: LoweringStrategy | None = None
    associator: ObjectAssociator | None = None
    observations: list[dict[str, Any]] = field(default_factory=list)
    transitions: list[PhaseTransitionRecord] = field(default_factory=list)
    steps: list[StepTraceRecord] = field(default_factory=list)

    def is_parked(self, tol_rad: float = math.radians(5.0)) -> bool:
        """Derived park check comparing measured arm `qpos` against `config.observation_deg`."""
        if self.last_state is None:
            return False
        target = np.deg2rad(np.asarray(self.config.observation_deg[:ARM_DOF], dtype=float))
        return bool(np.max(np.abs(self.last_state.arm_qpos - target)) <= tol_rad)

    def commit_world(
        self,
        new_world: WorldModel,
        *,
        exempt_object_ids: frozenset[str] = frozenset(),
    ) -> WorldModel:
        """Single mutation gateway updating `self.world` and syncing `CollisionScene` atomically."""
        self.world = new_world
        self.sync_collision_scene(exempt_object_ids=exempt_object_ids)
        return self.world

    def resume_control_clock(self) -> None:
        """Reset backend control deadline/velocity baseline and anomaly continuity after pauses."""
        reset_clk = getattr(self.backend, "reset_control_clock", None)
        if callable(reset_clk):
            reset_clk()
        self.anomaly.reset_continuity()

    def transition(self, next_phase: SkillPhase | str, reason: str, metrics: dict[str, float] | None = None) -> None:
        """Record a phase transition with current step and timestamp."""
        self.transitions.append(
            PhaseTransitionRecord(
                step=self.step_count,
                t_s=float(self.elapsed_s),
                from_phase=str(self.phase),
                to_phase=str(next_phase),
                reason=reason,
                metrics=dict(metrics or {}),
            )
        )
        self.phase = next_phase

    def sync_collision_scene(self, *, exempt_object_ids: frozenset[str] = frozenset()) -> None:
        """Push the current `WorldModel` obstacles and held object into `CollisionScenePort`."""
        scene = self.world.to_collision_scene(
            converter=self.converter,
            exempt_object_ids=exempt_object_ids,
        )
        self.collision_scene.set_collision_scene(scene)

    def step_and_trace(
        self,
        *,
        phase_step: int,
        is_grasped: bool,
        residual_rad: np.ndarray | None = None,
        phase_budget: int = 0,
        expect_empty_jaw: bool = False,
    ) -> RobotState:
        """Check abort, advance the backend one tick, log telemetry, and check anomalies."""
        self.abort.check()
        state = self.backend.step()
        self.last_state = state
        self.step_count += 1
        dt_s = float(self.backend.last_loop_dt_s)
        self.elapsed_s += dt_s if dt_s > 0.0 else self.config.control_dt_s
        jaw_pct = float(self.backend.gripper_pct_from_rad(state.gripper_qpos))
        jaw_cmd_pct = float(self.backend.gripper_pct_from_rad(state.gripper_q_cmd))
        self.anomaly.record_step(
            AnomalyStepInput(
                q_cmd=state.q_cmd,
                q_pos=state.qpos,
                q_vel=state.qvel,
                status=self.backend.latest_status(),
                loop_dt_s=dt_s,
                phase=str(self.phase),
                phase_step=phase_step,
                phase_budget=phase_budget,
                jaw_pct=jaw_pct,
                jaw_cmd_pct=jaw_cmd_pct,
                expect_empty_jaw=expect_empty_jaw,
            )
        )
        pinch = self._pinch_forward(state.qpos, held=is_grasped)
        res_deg = (
            tuple(0.0 for _ in range(ARM_DOF))
            if residual_rad is None
            else tuple(float(math.degrees(v)) for v in residual_rad[:ARM_DOF])
        )
        self.steps.append(
            StepTraceRecord(
                step=self.step_count,
                t_s=float(self.elapsed_s),
                phase=str(self.phase),
                phase_step=phase_step,
                qpos=tuple(float(v) for v in state.qpos),
                q_cmd=tuple(float(v) for v in state.q_cmd),
                qvel=tuple(float(v) for v in state.qvel),
                pinch_fk_m=(float(pinch[0]), float(pinch[1]), float(pinch[2])),
                jaw_pct=jaw_pct,
                is_cube_grasped=is_grasped,
                loop_dt_ms=dt_s * 1000.0,
                residual_deg=res_deg,
            )
        )
        return state

    def _pinch_forward(self, q: np.ndarray, *, held: bool) -> np.ndarray:
        """Call `planner.pinch_forward(q, held=...)` with fallback for legacy 1-arg fakes."""
        try:
            return np.asarray(self.planner.pinch_forward(q, held=held), dtype=float)
        except TypeError:
            return np.asarray(self.planner.pinch_forward(q), dtype=float)

    def _compute_tracker_step(
        self,
        *,
        state: RobotState,
        q_ref: np.ndarray,
        phase_name: str,
        progress: float,
        is_grasped: bool,
        policy: ResidualPolicy | None,
        context: TrackingContext | None,
    ) -> Any:
        """Call `tracker.compute_step`, tolerating legacy fakes without `context` kwarg."""
        try:
            return self.tracker.compute_step(
                state=state,
                q_ref=q_ref,
                phase=phase_name,
                phase_progress=progress,
                is_grasped=is_grasped,
                context=context,
                policy=policy,
            )
        except TypeError:
            return self.tracker.compute_step(
                state=state,
                q_ref=q_ref,
                phase=phase_name,
                phase_progress=progress,
                is_grasped=is_grasped,
                policy=policy,
            )

    def track_segment(
        self,
        segment: PlannedSegment,
        *,
        phase_name: SkillPhase | str,
        policy: ResidualPolicy | None = None,
        is_grasped: bool = False,
        check_slip: bool = False,
        context: TrackingContext | None = None,
    ) -> RobotState:
        """Execute every waypoint of `segment` through the shared `SegmentTracker`."""
        self.transition(phase_name, f"start_{segment.phase}")
        n = len(segment.waypoints_q)
        if n == 1:
            self.abort.check()
            goal = self.planner.apply_gravity_ff(segment.waypoints_q[0])
            state = self.backend.ramp_to(goal, self.config.park_duration_s)
            self.anomaly.reset_continuity()
            self.last_state = state
            return state
        state = self.last_state if self.last_state is not None else self.backend.step()
        self.last_state = state
        for idx, q_ref in enumerate(segment.waypoints_q):
            self.abort.check()
            progress = float(idx / max(n - 1, 1))
            cmd = self._compute_tracker_step(
                state=state,
                q_ref=q_ref,
                phase_name=str(phase_name),
                progress=progress,
                is_grasped=is_grasped,
                policy=policy,
                context=context,
            )
            self.backend.apply_delta(cmd.delta_arm_rad)
            self.backend.set_gripper_rad(float(q_ref[ARM_DOF]))
            state = self.step_and_trace(
                phase_step=idx + 1,
                phase_budget=n,
                is_grasped=is_grasped,
                residual_rad=cmd.applied_residual_rad,
            )
            if check_slip:
                jaw_pct = float(self.backend.gripper_pct_from_rad(state.gripper_qpos))
                if not self.grasp_guard.check_retained(jaw_pct):
                    raise RecoverableSkillFailure(
                        f"Carry slip detected during {phase_name} (jaw={jaw_pct:.1f}%)",
                        category=FailureCategory.CARRY_SLIP,
                    )
        return state

    def serialize_anomalies(self) -> tuple[dict[str, Any], ...]:
        """Convert accumulated anomaly records into JSON-serializable dicts."""
        out: list[dict[str, Any]] = []
        for rec in self.anomaly.records:
            to_dict = getattr(rec, "to_dict", None)
            if callable(to_dict):
                raw = to_dict()
                out.append(dict(raw) if isinstance(raw, dict) else {"detail": str(raw)})
            else:
                out.append({"detail": str(rec)})
        return tuple(out)
