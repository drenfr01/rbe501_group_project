"""Staged physical vision-guided pick-and-place runner (Rungs A/B/C) and trial artifact repository."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import StrEnum
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rbe_501_so101.config import (
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceRLConfig,
    SimConfig,
    resolve_project_path,
)
from rbe_501_so101.envs.real_pick_place_obs import (
    ACTIVE_PHASES,
    ARM_DOF,
    RealPickPlaceObservationBuilder,
    ResidualPolicy,
)
from rbe_501_so101.planning import (
    PhysicalTrajectoryPlanner,
    PlannedPickPlace,
    PlannedSegment,
    PlanningError,
)
from rbe_501_so101.envs.types import RobotState
from rbe_501_so101.hardware.gripper_calibration import GripperCalibration
from rbe_501_so101.hardware.pick_place_guards import (
    AnomalyRecord,
    AnomalySeverity,
    GuardedLoweringController,
    LoweringStatus,
    PhysicalGraspGuard,
    RuntimeAnomalyDetector,
)
from rbe_501_so101.hardware.protocols import GraspHardwareBackend
from rbe_501_so101.hardware.safety import SafetyAbort
from rbe_501_so101.perception.localization import LocalizationError
from rbe_501_so101.perception.stationary_capture import StationarySceneCapturer, StationarySceneResult


class RungMode(StrEnum):
    """Hardware-ladder execution stages for the scripted physical baseline."""

    HOVER = "rung_a_hover"
    PICK_LIFT = "rung_b_pick_lift"
    FULL = "rung_c_full"


@dataclass(frozen=True)
class PhaseTransitionRecord:
    """One state-machine transition emitted to console and saved in the trial JSON."""

    step: int
    t_s: float
    from_phase: str
    to_phase: str
    reason: str
    metrics: dict[str, float]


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
class VisionSnapshotSummary:
    """Compact summary of Photo 1 or Photo 2 stationary localization."""

    cube_base_m: tuple[float, float, float]
    dest_base_m: tuple[float, float, float]
    cube_yaw_rad: float
    num_frames: int
    cube_xy_spread_m: float
    dest_xy_spread_m: float
    cube_source: str = "apriltag_planar"
    cube_confidence: float = 1.0

    @classmethod
    def from_capture(cls, result: StationarySceneResult) -> VisionSnapshotSummary:
        """Convert a `StationarySceneResult` into a JSON-serializable summary."""
        est = result.estimate
        return cls(
            cube_base_m=tuple(float(v) for v in est.base_from_cube.position),
            dest_base_m=tuple(float(v) for v in est.base_from_destination.position),
            cube_yaw_rad=float(est.base_from_cube.yaw),
            num_frames=result.num_frames,
            cube_xy_spread_m=result.cube_xy_spread_m,
            dest_xy_spread_m=result.dest_xy_spread_m,
            cube_source=est.cube_source,
            cube_confidence=float(est.cube_confidence),
        )


@dataclass(frozen=True)
class PhysicalTrialResult:
    """Complete outcome, transitions, anomalies, and 30 Hz traces for one hardware trial."""

    rung: RungMode
    success: bool
    failure_reason: str
    retries_used: int
    final_xy_error_mm: float | None
    photo1: VisionSnapshotSummary | None
    photo2: VisionSnapshotSummary | None
    transitions: tuple[PhaseTransitionRecord, ...]
    anomalies: tuple[AnomalyRecord, ...]
    steps: tuple[StepTraceRecord, ...]
    policy_info: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize trial record to a JSON-compatible dictionary."""
        return {
            "rung": str(self.rung),
            "success": self.success,
            "failure_reason": self.failure_reason,
            "retries_used": self.retries_used,
            "final_xy_error_mm": self.final_xy_error_mm,
            "policy_info": self.policy_info,
            "photo1": asdict(self.photo1) if self.photo1 else None,
            "photo2": asdict(self.photo2) if self.photo2 else None,
            "transitions": [asdict(t) for t in self.transitions],
            "anomalies": [a.to_dict() for a in self.anomalies],
            "steps": [asdict(s) for s in self.steps],
        }


class TrialArtifactRepository:
    """Repository saving and loading structured per-trial JSON artifacts."""

    def __init__(self, base_dir: Path | str = PhysicalPickPlaceConfig().trials_dir) -> None:
        self.base_dir = resolve_project_path(base_dir)

    def save(self, result: PhysicalTrialResult, tag: str = "") -> Path:
        """Persist `result` under a timestamped directory and return the JSON path."""
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        suffix = f"_{tag}" if tag else ""
        folder = self.base_dir / f"{stamp}_{result.rung}{suffix}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "trial.json"
        path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path

    def load(self, path: Path) -> dict[str, object]:
        """Load a previously saved trial artifact dictionary."""
        return json.loads(path.read_text(encoding="utf-8"))


class _RecoverableAttemptFailure(RuntimeError):
    """Internal signal for missed grasp or carry slip eligible for retry backtracking."""


class _TrialContext:
    """Mutable per-trial counters and log buffers owned by one `run()` invocation."""

    def __init__(self) -> None:
        self.phase = "init"
        self.step = 0
        self.retries = 0
        self.photo1: VisionSnapshotSummary | None = None
        self.photo2: VisionSnapshotSummary | None = None
        self.final_xy_mm: float | None = None
        self.transitions: list[PhaseTransitionRecord] = []
        self.anomalies: list[AnomalyRecord] = []
        self.steps: list[StepTraceRecord] = []


class PhysicalPickPlaceRunner:
    """Executes Rung A (hover), Rung B (pick-lift), and Rung C (full transfer) with real-sensor guards."""

    def __init__(
        self,
        backend: GraspHardwareBackend,
        capturer: StationarySceneCapturer,
        planner: PhysicalTrajectoryPlanner,
        gripper_cal: GripperCalibration,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
        sim_cfg: SimConfig = SimConfig(),
        on_transition: Callable[[PhaseTransitionRecord], None] | None = None,
        residual_policy: ResidualPolicy | None = None,
        residual_rl_cfg: RealPickPlaceRLConfig = RealPickPlaceRLConfig(),
        policy_info: dict[str, Any] | None = None,
    ) -> None:
        self._backend = backend
        self._capturer = capturer
        self._planner = planner
        self._cal = gripper_cal
        self._env_cfg = env_cfg
        self._cfg = cfg
        self._dt = sim_cfg.control_dt
        self.on_transition = on_transition
        self._policy = residual_policy
        self._rl_cfg = residual_rl_cfg
        self._policy_info = policy_info
        self._obs_builder = RealPickPlaceObservationBuilder(residual_rl_cfg.history_len)
        self._last_residual = np.zeros(ARM_DOF, dtype=float)
        self._guard = PhysicalGraspGuard(gripper_cal, cfg)
        self._anomalies = RuntimeAnomalyDetector(cfg.anomalies, self._dt)
        self._open_rad = backend.gripper_rad_from_pct(gripper_cal.open_cmd_pct)
        self._grasp_rad = backend.gripper_rad_from_pct(gripper_cal.grasp_cmd_pct)
        self._obs_q = self._observation_pose_rad()

    def run(self, rung: RungMode, *, max_retries: int = 0) -> PhysicalTrialResult:
        """Run one complete trial for `rung` with up to `max_retries` recovery backtracks."""
        ctx = _TrialContext()
        self._anomalies.reset()
        self._guard.reset()
        try:
            self._backend.reset(np.random.default_rng(0))
            return self._execute_with_retries(rung, max_retries, ctx)
        except (LocalizationError, PlanningError, SafetyAbort) as exc:
            metrics = {"final_xy_error_mm": ctx.final_xy_mm} if ctx.final_xy_mm is not None else {}
            self._transition(ctx, "abort", str(exc), metrics)
            return self._build_result(rung, False, str(exc), ctx)

    def _execute_with_retries(
        self,
        rung: RungMode,
        max_retries: int,
        ctx: _TrialContext,
    ) -> PhysicalTrialResult:
        """Run attempts, backtracking to Photo 1 on recoverable grasp failures when allowed."""
        while True:
            try:
                self._run_attempt(rung, ctx)
                return self._build_result(rung, True, "", ctx)
            except _RecoverableAttemptFailure as exc:
                if ctx.retries >= max_retries:
                    return self._build_result(rung, False, str(exc), ctx)
                ctx.retries += 1
                self._recover_to_observation(ctx, str(exc))

    def _run_attempt(self, rung: RungMode, ctx: _TrialContext) -> None:
        """Execute one full attempt of Rung A, B, or C starting from the observation pose."""
        state = self._park_observation(ctx, "photo1_park")
        photo1 = self._capturer.capture()
        ctx.photo1 = VisionSnapshotSummary.from_capture(photo1)
        if rung is RungMode.HOVER:
            self._run_hover_rung(photo1, state, ctx)
            return
        plan = self._planner.plan_full(
            photo1.estimate.base_from_cube,
            photo1.estimate.base_from_destination,
            state.qpos,
            open_rad=self._open_rad,
            grasp_rad=self._grasp_rad,
        )
        state = self._run_acquire_and_lift(plan, state, ctx)
        if rung is RungMode.PICK_LIFT:
            self._run_pick_lift_setdown(plan, state, ctx)
            return
        self._run_carry_place_verify(plan, state, ctx)

    def _run_hover_rung(self, photo1: StationarySceneResult, state: RobotState, ctx: _TrialContext) -> None:
        """Rung A: hover +6 cm above cube with open jaw, hold briefly, then return to observation."""
        seg = self._planner.plan_hover(photo1.estimate.base_from_cube, state.qpos, self._open_rad)
        self._transition(ctx, "hover", "planned_hover", {"clearance_mm": seg.min_clearance_m * 1000.0})
        self._ramp_and_sync(self._planner.apply_gravity_ff(seg.waypoints_q[-1]))
        self._hold_steps(ctx, "hover", max(1, math.ceil(self._cfg.hold_duration_s / self._dt)), check_grasp=False)
        self._park_observation(ctx, "hover_complete")

    def _run_acquire_and_lift(self, plan: PlannedPickPlace, state: RobotState, ctx: _TrialContext) -> RobotState:
        """Move to hover, descend, close jaw, verify cube held via encoder, and lift +5 cm."""
        self._transition(ctx, "hover", "planned_full", {"clearance_mm": plan.min_clearance_m * 1000.0})
        hover_q_ff = self._planner.apply_gravity_ff(plan.hover_cube.waypoints_q[-1])
        state = self._ramp_and_sync(hover_q_ff)
        if self._policy is not None:
            state = self._settle_at_hover(hover_q_ff, state, ctx)
            self._reset_residual_state(state)
        self._transition(ctx, "descend", "hover_reached", {})
        state = self._follow_segment(plan.descend, state, ctx, "descend", check_grasp=False)
        state = self._close_and_verify_grasp(state, ctx)
        self._transition(ctx, "lift", "grasp_confirmed", {"jaw_pct": self._backend.gripper_pct_from_rad(state.qpos[-1])})
        return self._follow_segment(plan.lift, state, ctx, "lift", check_grasp=True)

    def _settle_at_hover(self, hover_q_ff: np.ndarray, state: RobotState, ctx: _TrialContext) -> RobotState:
        """Hold hover command until the real arm finishes catching up after `ramp_to` before RL starts."""
        tol_rad = min(self._cfg.lag_gate_rad, math.radians(4.0))
        settled = 0
        budget = 90
        for k in range(budget):
            if float(np.max(np.abs(hover_q_ff[:ARM_DOF] - state.qpos[:ARM_DOF]))) <= tol_rad:
                settled += 1
                if settled >= 3:
                    return state
            else:
                settled = 0
            delta = np.clip(hover_q_ff[:ARM_DOF] - state.q_cmd[:ARM_DOF], -self._cfg.arm_rate_rad, self._cfg.arm_rate_rad)
            self._backend.apply_delta(delta)
            state = self._step_and_record(ctx, "hover_settle", k, budget, expect_empty_jaw=True)
        return state

    def _run_pick_lift_setdown(self, plan: PlannedPickPlace, state: RobotState, ctx: _TrialContext) -> None:
        """Rung B: hold lifted cube, gently lower back to start, relax, release, retreat, and park."""
        self._hold_steps(ctx, "hold_lift", max(1, math.ceil(self._cfg.hold_duration_s / self._dt)), check_grasp=True)
        reverse_lower = PlannedSegment(
            "lower_return", tuple(reversed(plan.lift.waypoints_q)), tuple(reversed(plan.lift.waypoints_xyz)), plan.lift.min_clearance_m
        )
        state = self._follow_segment(reverse_lower, state, ctx, "lower", check_grasp=True)
        state = self._relax_and_release(state, ctx)
        self._transition(ctx, "retreat", "released", {})
        self._follow_segment(plan.lift, state, ctx, "retreat", check_grasp=False, override_gripper=self._open_rad)
        self._park_observation(ctx, "pick_lift_complete")

    def _run_carry_place_verify(self, plan: PlannedPickPlace, state: RobotState, ctx: _TrialContext) -> None:
        """Rung C: cylindrical carry, lower + zero-stress relax, release, retreat, park, and Photo 2 verify."""
        self._transition(ctx, "carry", "lifted", {"waypoints": float(len(plan.carry.waypoints_q))})
        state = self._follow_segment(plan.carry, state, ctx, "carry", check_grasp=True)
        self._transition(ctx, "lower", "carry_reached", {})
        if self._policy is not None:
            lower_full = self._planner.plan_lower_full(plan, self._grasp_rad)
            state = self._follow_segment(lower_full, state, ctx, "lower", check_grasp=True)
            for relax_k in range(self._cfg.relax_steps):
                state = self._relax_one_tick(state, ctx, relax_k)
            pinch = self._planner.pinch_forward(state.qpos)
            self._transition(ctx, "lower_relaxed", "rl_lower_complete", {"z_actual_mm": float(pinch[2] * 1000)})
        else:
            state = self._follow_segment(plan.lower_approach, state, ctx, "lower", check_grasp=True)
            state = self._run_guarded_lowering(plan, state, ctx)
        state = self._relax_and_release(state, ctx)
        self._transition(ctx, "retreat", "released", {})
        self._follow_segment(plan.retreat, state, ctx, "retreat", check_grasp=False, override_gripper=self._open_rad)
        self._park_observation(ctx, "retreat_complete")
        self._verify_photo2(ctx)

    def _close_and_verify_grasp(self, state: RobotState, ctx: _TrialContext) -> RobotState:
        """Close jaw smoothly to `grasp_cmd_pct`, wait to settle, then require grasp confirmation."""
        self._transition(ctx, "close", "descend_complete", {"grasp_cmd_pct": self._cal.grasp_cmd_pct})
        self._guard.reset()
        settle_ticks = 0
        budget = self._cfg.grasp_settle_steps + self._cfg.grasp_confirm_steps + 60
        for k in range(budget):
            self._backend.set_gripper_rad(self._grasp_rad)
            state = self._step_and_record(ctx, "close", k, budget, expect_empty_jaw=False)
            if abs(state.q_cmd[-1] - self._grasp_rad) > 1e-3:
                continue
            settle_ticks += 1
            if settle_ticks <= self._cfg.grasp_settle_steps:
                continue
            jaw_pct = self._backend.gripper_pct_from_rad(state.qpos[-1])
            if self._guard.update_confirm(jaw_pct, self._gripper_load()):
                return state
        raise _RecoverableAttemptFailure("grasp_not_confirmed")

    def _run_guarded_lowering(self, plan: PlannedPickPlace, state: RobotState, ctx: _TrialContext) -> RobotState:
        """Execute Guarded Move lowering inside the 8 mm guard window until touchdown or floor + relax."""
        ctrl = GuardedLoweringController(plan.dest_world_m[2], self._cfg)
        q_wp = plan.lower_approach.waypoints_q[-1].copy()
        _, rot = self._planner._solver.tcp_pose(q_wp)
        jaw_axis = np.array([rot[0, 0], rot[1, 0], 0.0], dtype=float)
        jaw_axis /= max(float(np.linalg.norm(jaw_axis)), 1e-9)
        z_cmd = float(plan.lower_approach.waypoints_xyz[-1][2])
        last_solved_z = z_cmd
        relax_step = 0
        for k in range(self._cfg.lower_max_steps + self._cfg.relax_steps):
            pinch = self._planner.pinch_forward(state.qpos)
            z_eff_cmd = float(self._planner.pinch_forward(self._planner.apply_gravity_ff(q_wp))[2])
            dec = ctrl.step(z_cmd, float(pinch[2]), float(np.max(np.abs(state.qvel[:5]))), z_eff_cmd_m=z_eff_cmd)
            if dec.status is LoweringStatus.TIMEOUT:
                raise PlanningError("guarded_lower_timeout")
            if dec.status in (LoweringStatus.RELAXING, LoweringStatus.READY_TO_RELEASE):
                state = self._relax_one_tick(state, ctx, relax_step)
                relax_step += 1
                if dec.status is LoweringStatus.READY_TO_RELEASE:
                    self._transition(ctx, "lower_relaxed", dec.trigger_reason, {"z_actual_mm": float(pinch[2] * 1000)})
                    return state
                continue
            z_cmd = dec.next_z_cmd_m
            if abs(z_cmd - last_solved_z) > 1e-9:
                target_xyz = np.array([plan.dest_world_m[0], plan.dest_world_m[1], z_cmd], dtype=float)
                q_wp, _ = self._planner.solve_guarded_waypoint(target_xyz, q_wp, jaw_axis, self._grasp_rad)
                last_solved_z = z_cmd
            state = self._command_arm_toward(q_wp, state, ctx, "lower", k, self._cfg.lower_max_steps, check_grasp=True)
        raise PlanningError("guarded_lower_timeout")

    def _relax_one_tick(self, state: RobotState, ctx: _TrialContext, phase_step: int) -> RobotState:
        """Zero-stress relax: pull `q_cmd` onto `qpos` so stored spring tension does not flick the cube."""
        delta = np.clip(state.qpos[:5] - state.q_cmd[:5], -self._cfg.arm_rate_rad, self._cfg.arm_rate_rad)
        self._backend.apply_delta(delta)
        return self._step_and_record(ctx, "lower_relax", phase_step, self._cfg.relax_steps, expect_empty_jaw=False)

    def _relax_and_release(self, state: RobotState, ctx: _TrialContext) -> RobotState:
        """Open jaw smoothly to `open_cmd_pct` and settle before retreating."""
        self._transition(ctx, "release", "supported_relaxed", {"open_cmd_pct": self._cal.open_cmd_pct})
        budget = self._cfg.release_settle_steps + 30
        for k in range(budget):
            self._backend.set_gripper_rad(self._open_rad)
            state = self._step_and_record(ctx, "release", k, budget, expect_empty_jaw=False)
            if abs(state.q_cmd[-1] - self._open_rad) < 1e-3 and k >= self._cfg.release_settle_steps:
                return state
        return state

    def _verify_photo2(self, ctx: _TrialContext) -> None:
        """Capture post-retreat Photo 2 and fail if physical XY error exceeds 10 mm."""
        self._transition(ctx, "verify", "photo2_capture", {})
        photo2 = self._capturer.capture()
        ctx.photo2 = VisionSnapshotSummary.from_capture(photo2)
        cube_xy = photo2.estimate.base_from_cube.position[:2]
        dest_xy = photo2.estimate.base_from_destination.position[:2]
        err_m = float(np.linalg.norm(cube_xy - dest_xy))
        ctx.final_xy_mm = err_m * 1000.0
        if err_m > self._cfg.final_xy_tolerance_m:
            raise PlanningError("final_placement_error_exceeded")

    def _follow_segment(
        self,
        segment: PlannedSegment,
        state: RobotState,
        ctx: _TrialContext,
        phase: str,
        *,
        check_grasp: bool,
        override_gripper: float | None = None,
    ) -> RobotState:
        """Track pre-planned joint waypoints via classical lag-gate or bounded RL residual control."""
        if self._policy is not None and phase in ACTIVE_PHASES:
            return self._follow_segment_rl(segment, state, ctx, phase, check_grasp=check_grasp, override_gripper=override_gripper)
        idx = 0
        budget = max(30, len(segment.waypoints_q) * 8)
        for k in range(budget):
            q_ref = segment.waypoints_q[idx]
            if override_gripper is not None:
                self._backend.set_gripper_rad(override_gripper)
            state = self._command_arm_toward(q_ref, state, ctx, phase, k, budget, check_grasp=check_grasp)
            q_ff = self._planner.apply_gravity_ff(q_ref)
            if float(np.max(np.abs(q_ff[:5] - state.qpos[:5]))) <= self._cfg.lag_gate_rad:
                if idx + 1 < len(segment.waypoints_q):
                    idx += 1
                elif float(np.max(np.abs(q_ff[:5] - state.q_cmd[:5]))) <= 1e-3:
                    return state
        raise PlanningError(f"{phase}_timeout")

    def _follow_segment_rl(
        self,
        segment: PlannedSegment,
        state: RobotState,
        ctx: _TrialContext,
        phase: str,
        *,
        check_grasp: bool,
        override_gripper: float | None = None,
    ) -> RobotState:
        """Step 1 waypoint/tick (+ settle on descend/lower) adding bounded 5D RL residuals to `q_ref + g_ff`."""
        settle = self._rl_cfg.end_settle_steps if phase in ("descend", "lower") else 0
        n_wp = len(segment.waypoints_q)
        total = n_wp + settle
        for k in range(total):
            wp_idx = min(k, n_wp - 1)
            q_ref = segment.waypoints_q[wp_idx]
            progress = wp_idx / max(n_wp - 1, 1)
            if override_gripper is not None:
                self._backend.set_gripper_rad(override_gripper)
            residual = self._compute_residual_rad(state, q_ref, phase, progress, is_grasped=check_grasp)
            state = self._command_arm_toward(
                q_ref, state, ctx, phase, k, total, check_grasp=check_grasp, residual_rad=residual
            )
        return state

    def _reset_residual_state(self, state: RobotState) -> None:
        """Reset policy internals, last residual, and 6-frame encoder buffer at hover before descend."""
        self._last_residual = np.zeros(ARM_DOF, dtype=float)
        self._obs_builder.reset(state.qpos, state.q_cmd)
        if self._policy is not None:
            self._policy.reset()

    def _compute_residual_rad(
        self, state: RobotState, q_ref: np.ndarray, phase: str, progress: float, *, is_grasped: bool
    ) -> np.ndarray:
        """Build 139D hardware-observable obs, query `ResidualPolicy`, validate finiteness, and clamp."""
        assert self._policy is not None
        g_ff = self._planner.apply_gravity_ff(q_ref)[:ARM_DOF] - q_ref[:ARM_DOF]
        cart_err_m = self._planner.pinch_forward(q_ref) - self._planner.pinch_forward(state.qpos)
        obs = self._obs_builder.build(
            qpos=state.qpos, qvel=state.qvel, q_cmd=state.q_cmd, last_residual_rad=self._last_residual,
            q_ref=q_ref, g_ff=g_ff, cart_err_m=cart_err_m, phase=phase,
            phase_progress=progress, is_cube_grasped=is_grasped,
        )
        raw = np.asarray(self._policy.predict(obs), dtype=float).reshape(ARM_DOF)
        if not np.all(np.isfinite(raw)):
            raise SafetyAbort(f"Residual policy returned non-finite action in phase '{phase}': {raw}")
        return np.clip(raw, -1.0, 1.0) * self._rl_cfg.max_residual_rad

    def _project_safe_residual(self, q_ff: np.ndarray, q_cmd: np.ndarray, residual: np.ndarray) -> np.ndarray:
        """Scale `residual` by the largest `alpha in [0, 1]` whose rate-limited next command clears the table shield."""
        if not np.any(residual) or self._is_candidate_safe(q_ff, q_cmd, residual):
            return residual
        lo, hi = 0.0, 1.0
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            if self._is_candidate_safe(q_ff, q_cmd, residual * mid):
                lo = mid
            else:
                hi = mid
        return residual * lo

    def _is_candidate_safe(self, q_ff: np.ndarray, q_cmd: np.ndarray, residual: np.ndarray) -> bool:
        """Check whether the rate-limited next command passes joint-limit and shifted-table clearance shields."""
        delta = np.clip(q_ff[:ARM_DOF] + residual - q_cmd[:ARM_DOF], -self._cfg.arm_rate_rad, self._cfg.arm_rate_rad)
        cand = q_cmd.copy()
        cand[:ARM_DOF] = q_cmd[:ARM_DOF] + delta
        return self._planner.is_command_safe(cand)

    def _command_arm_toward(
        self,
        q_ref: np.ndarray,
        state: RobotState,
        ctx: _TrialContext,
        phase: str,
        phase_step: int,
        phase_budget: int,
        *,
        check_grasp: bool,
        residual_rad: np.ndarray | None = None,
    ) -> RobotState:
        """Apply rate-limited arm step toward `q_ref + g_ff (+ safe residual)` and check grasp retention."""
        q_ff = self._planner.apply_gravity_ff(q_ref)
        res = np.zeros(ARM_DOF, dtype=float) if residual_rad is None else self._project_safe_residual(q_ff, state.q_cmd, residual_rad)
        self._last_residual = res
        delta = np.clip(q_ff[:ARM_DOF] + res - state.q_cmd[:ARM_DOF], -self._cfg.arm_rate_rad, self._cfg.arm_rate_rad)
        self._backend.apply_delta(delta)
        next_state = self._step_and_record(
            ctx, phase, phase_step, phase_budget, expect_empty_jaw=not check_grasp, residual_rad=res
        )
        if check_grasp and not self._guard.check_retained(self._backend.gripper_pct_from_rad(next_state.qpos[-1])):
            raise _RecoverableAttemptFailure("grasp_lost_during_transport")
        return next_state

    def _hold_steps(self, ctx: _TrialContext, phase: str, n_steps: int, *, check_grasp: bool) -> RobotState:
        """Hold current command for `n_steps` ticks while monitoring anomalies and grasp retention."""
        state = self._step_and_record(ctx, phase, 0, 0, expect_empty_jaw=not check_grasp)
        for k in range(1, n_steps):
            state = self._step_and_record(ctx, phase, k, 0, expect_empty_jaw=not check_grasp)
            if check_grasp and not self._guard.check_retained(self._backend.gripper_pct_from_rad(state.qpos[-1])):
                raise _RecoverableAttemptFailure("grasp_lost_during_hold")
        return state

    def _step_and_record(
        self,
        ctx: _TrialContext,
        phase: str,
        phase_step: int,
        phase_budget: int,
        *,
        expect_empty_jaw: bool,
        residual_rad: np.ndarray | None = None,
    ) -> RobotState:
        """Advance hardware one tick, run anomaly checks, and append a `StepTraceRecord`."""
        state = self._backend.step()
        t_s = ctx.step * self._dt
        jaw_pct = self._backend.gripper_pct_from_rad(state.qpos[-1])
        jaw_cmd_pct = self._backend.gripper_pct_from_rad(state.q_cmd[-1])
        events = self._anomalies.observe(
            ctx.step, t_s, phase, phase_step, phase_budget,
            state.qpos, state.q_cmd, state.qvel, jaw_pct, jaw_cmd_pct,
            self._backend.last_loop_dt_s, self._backend.latest_status(),
            expect_empty_jaw=expect_empty_jaw,
        )
        ctx.anomalies.extend(events)
        for ev in events:
            if ev.severity is AnomalySeverity.SOFT_ABORT:
                raise SafetyAbort(f"Runtime anomaly ({ev.kind}): {ev.detail}")
        pinch = self._planner.pinch_forward(state.qpos)
        res_deg = (
            (0.0, 0.0, 0.0, 0.0, 0.0)
            if residual_rad is None
            else tuple(float(math.degrees(v)) for v in residual_rad[:ARM_DOF])
        )
        ctx.steps.append(
            StepTraceRecord(
                ctx.step, t_s, phase, phase_step,
                tuple(float(v) for v in state.qpos),
                tuple(float(v) for v in state.q_cmd),
                tuple(float(v) for v in state.qvel),
                tuple(float(v) for v in pinch),
                jaw_pct, self._cal.is_cube_grasped(jaw_pct),
                self._backend.last_loop_dt_s * 1000.0,
                residual_deg=res_deg,
            )
        )
        ctx.step += 1
        return state

    def _recover_to_observation(self, ctx: _TrialContext, reason: str) -> None:
        """Open jaw and return cleanly to observation pose before retrying Photo 1."""
        self._transition(ctx, "retry_recover", reason, {"retry": float(ctx.retries)})
        self._park_observation(ctx, "retry_park")

    def _park_observation(self, ctx: _TrialContext, reason: str) -> RobotState:
        """Ramp smoothly to unobstructed observation pose with open jaw."""
        self._transition(ctx, "observation", reason, {})
        return self._ramp_and_sync(self._obs_q)

    def _ramp_and_sync(self, goal_q_rad: np.ndarray) -> RobotState:
        """Ramp smoothly to `goal_q_rad` and reset anomaly continuity baseline across the ramp."""
        state = self._backend.ramp_to(goal_q_rad, self._cfg.ramp_duration_s)
        self._anomalies.reset()
        return state

    def _observation_pose_rad(self) -> np.ndarray:
        """Observation joint vector (rad) with the calibrated open jaw target."""
        q = np.deg2rad(self._cfg.observation_deg)
        q[-1] = self._open_rad
        return q

    def _gripper_load(self) -> float:
        """Latest measured gripper load fraction, or NaN if no status polled yet."""
        for motor in self._backend.latest_status():
            if motor.name == "gripper":
                return float(motor.load_fraction)
        return float("nan")

    def _transition(self, ctx: _TrialContext, to_phase: str, reason: str, metrics: dict[str, float]) -> None:
        """Record a phase transition and invoke the live console callback when configured."""
        rec = PhaseTransitionRecord(ctx.step, ctx.step * self._dt, ctx.phase, to_phase, reason, metrics)
        ctx.phase = to_phase
        ctx.transitions.append(rec)
        if self.on_transition is not None:
            self.on_transition(rec)

    def _build_result(
        self, rung: RungMode, success: bool, failure_reason: str, ctx: _TrialContext
    ) -> PhysicalTrialResult:
        """Assemble the immutable `PhysicalTrialResult` from accumulated trial logs."""
        return PhysicalTrialResult(
            rung=rung,
            success=success,
            failure_reason=failure_reason,
            retries_used=ctx.retries,
            final_xy_error_mm=ctx.final_xy_mm,
            photo1=ctx.photo1,
            photo2=ctx.photo2,
            transitions=tuple(ctx.transitions),
            anomalies=tuple(ctx.anomalies),
            steps=tuple(ctx.steps),
            policy_info=self._policy_info,
        )
