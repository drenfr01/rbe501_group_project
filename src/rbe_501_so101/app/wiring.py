"""Composition Root wiring helpers constructing concrete adapters and injecting protocols."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from rbe_501_so101.app.config import SIM_DEFAULT_GRIPPER_CAL as SIM_DEFAULT_GRIPPER_CAL
from rbe_501_so101.app.registries import (
    ControllerBundle,
    ControllerRegistry,
    PerceptionRegistry,
    PlannerRegistry,
    default_controller_registry,
    default_perception_registry,
    default_planner_registry,
)
from rbe_501_so101.app.registry import TaskRegistry, default_task_registry
from rbe_501_so101.backends.sim.realistic_scene import RealisticSceneBackend
from rbe_501_so101.calibration.bundle import CalibrationBundlePaths, CalibrationBundleRepository
from rbe_501_so101.config import (
    DEFAULT_CALIBRATION_FILE,
    DEFAULT_CAMERA_CALIBRATION_FILE,
    DEFAULT_GRIPPER_CALIBRATION_FILE,
    DEFAULT_JOINT_MAPPING_FILE,
    DEFAULT_PHYSICAL_SETUP_FILE,
    CubeCvConfig,
    GripperConfig,
    HardwareConfig,
    IKConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceDynamicsConfig,
    RealPickPlaceRLConfig,
    resolve_project_path,
)
from rbe_501_so101.control.guards import GuardedLoweringController, PhysicalGraspGuard
from rbe_501_so101.core.calibration_models import RobotCalibrationBundle
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.protocols import AbortToken, JointBus, ManipulationTask, ResidualPolicy, TimeScaler
from rbe_501_so101.core.types import JointLimits, ObjectSpec, RungMode, SkillConfig, TaskTrialResult
from rbe_501_so101.hardware.joint_mapping import JointMap
from rbe_501_so101.hardware.preflight import PreflightConfig, run_preflight_check
from rbe_501_so101.hardware.real_backend import LeRobotSo101Backend
from rbe_501_so101.hardware.sim_bus import SimJointBus
from rbe_501_so101.kinematics.geometry import GripperFrameSpec, RobotGeometry
from rbe_501_so101.kinematics.ik import PositionIKSolver
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.perception.sim_observer import SimSceneObserver
from rbe_501_so101.planning.planner import PhysicalTrajectoryPlanner
from rbe_501_so101.rl.policy_repo import TaskPolicyRepository
from rbe_501_so101.safety.abort import (
    CompositeAbortToken,
    KeyAbortToken,
    KeyPoller,
    NoOpAbortToken,
    SignalAbortToken,
)
from rbe_501_so101.safety.anomalies import RuntimeAnomalyDetector
from rbe_501_so101.safety.config import validate_safety_invariants
from rbe_501_so101.safety.monitor import SafetyMonitor
from rbe_501_so101.safety.shield import ResidualSafetyShield
from rbe_501_so101.tasks.skills.context import SkillContext
from rbe_501_so101.tasks.skills.kit import SkillKit


@dataclass(frozen=True, slots=True)
class _PlannerStack:
    """Shared planner, safety monitor, compiled MuJoCo model, and model indices."""

    planner: PhysicalTrajectoryPlanner
    safety: SafetyMonitor
    model: mujoco.MjModel
    ids: ModelIndices


@dataclass(frozen=True, slots=True)
class SimSceneLayout:
    """Default object specs, initial world placements, and drop zones for one task."""

    specs: tuple[ObjectSpec, ...]
    placements: Mapping[str, tuple[np.ndarray, float, float]]
    zones_world: Mapping[str, FramePose]


@dataclass(frozen=True, slots=True)
class _MotorReadback:
    """Compact servo register summary recorded into live trial provenance."""

    name: str
    p: int
    max_torque_limit: int

    def to_dict(self) -> dict[str, int | str]:
        """Serialize to JSON-compatible dict."""
        return {"name": self.name, "p": self.p, "max_torque_limit": self.max_torque_limit}


@dataclass(frozen=True, slots=True)
class _LiveBackendBundle:
    """Constructed live/shadow backend along with optional pre-flight readback."""

    backend: LeRobotSo101Backend
    camera_readback: Mapping[str, float | int | str] = field(default_factory=dict)
    motor_readback: tuple[_MotorReadback, ...] = ()


@dataclass(frozen=True, slots=True)
class _LiveSkillWiring:
    """Assembled live `SkillContext` paired with its resolved `ControllerBundle`."""

    ctx: SkillContext
    ctrl: ControllerBundle


def load_calibration_bundle(
    *,
    setup_path: Path | str = DEFAULT_PHYSICAL_SETUP_FILE,
    joint_mapping_path: Path | str = DEFAULT_JOINT_MAPPING_FILE,
    actuator_path: Path | str = DEFAULT_CALIBRATION_FILE,
    gripper_path: Path | str | None = DEFAULT_GRIPPER_CALIBRATION_FILE,
    camera_path: Path | str | None = DEFAULT_CAMERA_CALIBRATION_FILE,
    require_live_vision: bool = False,
    require_gripper: bool = False,
) -> RobotCalibrationBundle:
    """Load, hash, and cross-validate the full `RobotCalibrationBundle` before startup."""
    paths = CalibrationBundlePaths(
        setup=resolve_project_path(setup_path),
        joint_mapping=resolve_project_path(joint_mapping_path),
        actuator=resolve_project_path(actuator_path),
        gripper=None if gripper_path is None else resolve_project_path(gripper_path),
        camera=None if camera_path is None else resolve_project_path(camera_path),
    )
    return CalibrationBundleRepository(paths).load(
        require_live_vision=require_live_vision,
        require_gripper=require_gripper,
    )


def _build_planner_stack(
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    calibration_path: str | None = DEFAULT_CALIBRATION_FILE,
    joint_limits: JointLimits | None = None,
    scaler: TimeScaler | None = None,
    gripper_cfg: GripperConfig = GripperConfig(),
) -> _PlannerStack:
    """Build shared `_PlannerStack` from one compiled `MjModel`."""
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    geom = RobotGeometry.from_model(
        model,
        sim_cfg,
        gripper=GripperFrameSpec(
            site_name=sim_cfg.tcp_site,
            pinch_clearance_m=gripper_cfg.pinch_clearance_m,
            held_jaw_offset_m=cfg.feedforward_grasp.held_jaw_offset_m,
        ),
    )
    safety = SafetyMonitor(model, ids, sim_cfg, env_cfg.safety_config(manipulation=True), geometry=geom)
    planner = PhysicalTrajectoryPlanner.from_environment(
        env_cfg,
        cfg,
        calibration_path=calibration_path,
        joint_limits=joint_limits,
        scaler=scaler,
        safety=safety,
        geometry=geom,
        model=model,
        ids=ids,
    )
    return _PlannerStack(planner=planner, safety=safety, model=model, ids=ids)


def build_physical_planner(
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    calibration_path: str | None = DEFAULT_CALIBRATION_FILE,
    joint_limits: JointLimits | None = None,
    scaler: TimeScaler | None = None,
    gripper_cfg: GripperConfig = GripperConfig(),
) -> PhysicalTrajectoryPlanner:
    """Wire a `PhysicalTrajectoryPlanner` and `SafetyMonitor` sharing one `MjModel` and `RobotGeometry`."""
    return _build_planner_stack(
        env_cfg, cfg, calibration_path=calibration_path, joint_limits=joint_limits, scaler=scaler, gripper_cfg=gripper_cfg
    ).planner


def build_sim_abort_token() -> AbortToken:
    """Return a no-op abort token for simulated dry runs and unit tests."""
    return NoOpAbortToken()


def build_live_abort_token(keys: KeyPoller | None = None) -> tuple[AbortToken, SignalAbortToken]:
    """Build a cooperative live abort token combining OS signals with optional keyboard polling."""
    sig_token = SignalAbortToken()
    sig_token.__enter__()
    tokens: list[AbortToken] = [sig_token]
    if keys is not None:
        tokens.append(KeyAbortToken(keys))
    return CompositeAbortToken(tuple(tokens)), sig_token


def confirm_live_hardware(port: str) -> None:
    """Require an explicit `YES` before opening the physical motor bus."""
    prompt = f"READY FOR LIVE PHYSICAL MOTION on {port}? Type 'YES' to proceed: "
    if input(prompt).strip() != "YES":
        raise SystemExit("Aborted by operator before opening physical motor bus.")


def _connect_live_bus(hw_cfg: HardwareConfig) -> JointBus:
    """Connect to the physical follower with staggered status reads."""
    from rbe_501_so101.hardware.bus import LeRobotJointBus

    return LeRobotJointBus.connect(hw_cfg, stagger_status_reads=True)


def _build_live_observer(
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    *,
    task_name: str = "pick_place",
    perception: str = "hybrid",
    pan_world_xy: np.ndarray | None = None,
    converter: FrameConverter | None = None,
    artifacts_dir: Path | None = None,
) -> Any:
    """Wire USB camera into the canonical `WORLD`-everywhere `UsbObservationSource` for all live tasks."""
    from rbe_501_so101.core.config import StationaryCaptureConfig
    from rbe_501_so101.perception.object_localizer import (
        AprilTagMultiObjectLocalizer,
        MultiColorCubeLocalizer,
        MultiObjectLocalizer,
    )
    from rbe_501_so101.perception.physical_setup import PhysicalSetup
    from rbe_501_so101.perception.stationary_capture import (
        StationaryObservationCapturer,
        UsbObservationSource,
    )

    setup_path = resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE)
    cap_cfg = StationaryCaptureConfig.from_pick_place(pp_cfg)
    setup = PhysicalSetup.load(setup_path, "joint")
    # Note: When adding a 3rd task, move `build_scene_layout` & `require_destination` onto
    # `TaskPlugin` (app/registry.py) and `stages_map` into `PerceptionRegistry` (app/registries.py)
    # so `wiring.py` remains free of task-name and detector branching.
    layout = _default_sim_scene_layout(task_name, env_cfg, pp_cfg.cube_cv)
    at_stage = AprilTagMultiObjectLocalizer(setup.plane)
    cv_stage = MultiColorCubeLocalizer(pp_cfg.cube_cv, env_cfg, pan_world_xy=pan_world_xy)
    stages_map = {
        "apriltag": (at_stage,),
        "apriltag_only": (at_stage,),
        "cv": (cv_stage,),
        "cv_only": (cv_stage,),
        "hybrid": (at_stage, cv_stage),
    }
    multi_loc = MultiObjectLocalizer(stages_map.get(perception, (at_stage, cv_stage)))
    source = UsbObservationSource(
        setup_path,
        env_cfg,
        object_specs=layout.specs,
        multi_localizer=multi_loc,
        require_destination=(task_name == "pick_place"),
        converter=converter,
        artifacts_dir=artifacts_dir,
    )
    return StationaryObservationCapturer(source, cap_cfg)


def _close_live_handles(observer: Any, sig_token: SignalAbortToken) -> None:
    """Release the live camera and restore prior OS signal handlers."""
    closer = getattr(observer, "close", None)
    if callable(closer):
        closer()
    sig_token.__exit__(None, None, None)


def _provenance_dict(bundle: RobotCalibrationBundle) -> dict[str, Any]:
    """Serialize calibration hashes into the trial JSON provenance mapping."""
    return {
        "git_commit": bundle.provenance.git_commit,
        "file_sha256": dict(bundle.provenance.file_sha256),
    }


@dataclass
class TaskRunnerHandle:
    """Wired task + `SkillContext` handle returned by `build_task_runner()`."""

    task: ManipulationTask
    ctx: SkillContext
    policy: ResidualPolicy | None = None
    _cleanup: Any = None

    def run(self, *, rung: RungMode = RungMode.FULL) -> TaskTrialResult:
        """Execute `rung` of the wired manipulation task."""
        return self.task.run(self.ctx, rung=rung, policy=self.policy)

    def close(self) -> None:
        """Shut down backend and any live signal/camera handles cleanly."""
        try:
            self.ctx.backend.close()
        finally:
            if callable(self._cleanup):
                self._cleanup()


def _skill_config_from_pp(
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    *,
    open_rad: float,
    grasp_rad: float,
) -> SkillConfig:
    """Translate `PhysicalEnvironmentConfig` + `PhysicalPickPlaceConfig` into pure Layer 0 `SkillConfig`."""
    sim_cfg = env_cfg.sim_config()
    hold_steps = max(1, int(round(pp_cfg.hold_duration_s / sim_cfg.control_dt)))
    jaw_travel_steps = math.ceil(abs(open_rad - grasp_rad) / max(pp_cfg.gripper_rate_rad, 1e-6))
    obs_deg = tuple(float(v) for v in pp_cfg.observation_deg)
    return SkillConfig(
        observation_deg=obs_deg,  # type: ignore[arg-type]
        park_duration_s=pp_cfg.ramp_duration_s,
        table_z_world_m=env_cfg.table_z_world_m,
        cube_side_m=env_cfg.cube_side_m,
        open_rad=open_rad,
        grasp_rad=grasp_rad,
        close_steps=max(30, jaw_travel_steps + pp_cfg.grasp_settle_steps),
        open_steps=max(20, jaw_travel_steps + pp_cfg.release_settle_steps),
        settle_steps=pp_cfg.grasp_settle_steps,
        hold_steps=hold_steps,
        max_retries=2,
        xy_success_tol_m=pp_cfg.final_xy_tolerance_m,
        lift_height_m=pp_cfg.lift_height_m,
        carry_clearance_m=pp_cfg.lift_height_m,
        retreat_clearance_m=pp_cfg.retreat_height_m,
        hover_clearance_m=pp_cfg.hover_height_m,
        arm_step_rad=pp_cfg.arm_rate_rad,
        guard_window_m=pp_cfg.guard_window_m,
        lower_floor_margin_m=pp_cfg.lower_floor_margin_m,
        lower_step_m=pp_cfg.lower_step_m,
        lower_max_steps=pp_cfg.lower_max_steps,
        relax_steps=pp_cfg.relax_steps,
        touchdown_speed_rad_s=pp_cfg.touchdown_speed_rad_s,
        touchdown_stall_z_m=pp_cfg.touchdown_stall_z_m,
        touchdown_stall_steps=pp_cfg.touchdown_stall_steps,
        grasp_confirm_steps=pp_cfg.grasp_confirm_steps,
        slip_confirm_steps=pp_cfg.slip_confirm_steps,
        control_dt_s=sim_cfg.control_dt,
        feedforward_grasp=pp_cfg.feedforward_grasp,
    )


def _default_sim_scene_layout(
    task_name: str,
    env_cfg: PhysicalEnvironmentConfig,
    cube_cv: CubeCvConfig = CubeCvConfig(),
) -> SimSceneLayout:
    """Return `SimSceneLayout` (specs, initial world placements, drop zones) for physics SIL and live runs.

    Note: Kept here while only `pick_place` and `stacking` exist; move to `TaskPlugin.build_scene_layout`
    in `app/registry.py` when a 3rd task is introduced.
    """
    side = env_cfg.cube_side_m
    z0 = env_cfg.table_z_world_m + side / 2.0
    blue = (0.15, 0.35, 0.85, 1.0)
    blue_hsv = (cube_cv.hsv_lower, cube_cv.hsv_upper)
    if task_name == "stacking":
        specs = (
            ObjectSpec(object_id="cube_0", side_m=side, mass_kg=0.015, rgba=blue, top_tag_id=1, color_hsv=blue_hsv),
            ObjectSpec(object_id="cube_1", side_m=side, mass_kg=0.015, rgba=blue, top_tag_id=2, color_hsv=blue_hsv),
            ObjectSpec(object_id="cube_2", side_m=side, mass_kg=0.015, rgba=blue, top_tag_id=3, color_hsv=blue_hsv),
        )
        placements = {
            "cube_0": (np.array([0.02, 0.00, z0]), 0.0, 0.015),
            "cube_1": (np.array([0.02, -0.09, z0]), 0.0, 0.015),
            "cube_2": (np.array([0.02, 0.09, z0]), 0.0, 0.015),
        }
        return SimSceneLayout(specs=specs, placements=placements, zones_world={})
    specs = (ObjectSpec(object_id="cube_0", side_m=side, mass_kg=0.015, rgba=blue, top_tag_id=1, color_hsv=blue_hsv),)
    placements = {"cube_0": (np.array([0.02, -0.06, z0]), 0.0, 0.015)}
    zones = {"destination": FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.06, env_cfg.table_z_world_m]))}
    return SimSceneLayout(specs=specs, placements=placements, zones_world=zones)


class RunnerMode(StrEnum):
    """Execution mode for `build_task_runner()` (`sim` physics SIL vs. `live` hardware)."""

    SIM = "sim"
    LIVE = "live"


def _resolve_controller_name(controller: str | None, policy_dir: Path | str | None) -> str:
    """Auto-infer `residual_sac` when `--policy` is supplied without explicit `--controller`."""
    if controller is not None:
        return controller
    return "residual_sac" if policy_dir is not None else "classical"


def _compute_config_overrides(pp_cfg: PhysicalPickPlaceConfig, downward_ff_scale: float | None, lowering: str) -> dict[str, Any]:
    """Capture explicit non-default run overrides for trial provenance logging."""
    overrides: dict[str, Any] = {}
    if downward_ff_scale is not None:
        overrides["downward_ff_scale"] = float(downward_ff_scale)
    if lowering != "auto":
        overrides["lowering"] = lowering
    if pp_cfg.feedforward_grasp.held_jaw_offset_m != 0.0:
        overrides["held_jaw_offset_m"] = float(pp_cfg.feedforward_grasp.held_jaw_offset_m)
    return overrides


def _validate_axes(
    perception: str,
    planner_name: str,
    perception_registry: PerceptionRegistry | None,
    planner_registry: PlannerRegistry | None,
) -> tuple[str, str]:
    """Validate selected perception and planner keys against open-ended Layer-4 registries."""
    p_reg = perception_registry or default_perception_registry()
    pl_reg = planner_registry or default_planner_registry()
    p_mode = p_reg.get(perception)()
    pl_mode = pl_reg.get(planner_name)()
    return str(p_mode), str(pl_mode)


def _attach_stage_latencies(result: TaskTrialResult, *, capture_ms: float, plan_ms: float) -> TaskTrialResult:
    """Populate `metrics['stage_latencies_ms']` from real observe/plan timings and step traces."""
    dts = [float(s.loop_dt_ms) for s in result.steps if s.loop_dt_ms > 0.0]
    p99_ms = float(np.percentile(dts, 99)) if dts else 0.0
    result.metrics.setdefault(
        "stage_latencies_ms",
        {"capture_ms": float(capture_ms), "plan_ms": float(plan_ms), "control_p99_ms": p99_ms},
    )
    return result


class _TelemetryTaskRunnerHandle(TaskRunnerHandle):
    """`TaskRunnerHandle` recording `stage_latencies_ms` on trial completion."""

    def run(self, *, rung: RungMode = RungMode.FULL) -> TaskTrialResult:
        res = super().run(rung=rung)
        return _attach_stage_latencies(res, capture_ms=self.ctx.capture_ms, plan_ms=self.ctx.plan_ms)


def _apply_policy_contract_to_pp(
    pp_cfg: PhysicalPickPlaceConfig,
    *,
    resolved_ctrl: str,
    policy_dir: Path | str | None,
    downward_ff_scale: float | None,
) -> PhysicalPickPlaceConfig:
    """Fold checkpoint `PolicyMetadata` (and explicit CLI overrides) into `pp_cfg.feedforward_grasp`."""
    ff_cfg = pp_cfg.feedforward_grasp
    if policy_dir is not None and resolved_ctrl != "classical":
        meta = TaskPolicyRepository(Path(policy_dir)).load_metadata()
        ff_cfg = replace(
            ff_cfg,
            held_jaw_offset_m=float(meta.held_jaw_offset_m),
            downward_gravity_ff_scale=float(meta.downward_ff_scale),
        )
    if downward_ff_scale is not None:
        ff_cfg = replace(ff_cfg, downward_gravity_ff_scale=float(downward_ff_scale))
    return replace(pp_cfg, feedforward_grasp=ff_cfg)


def build_task_runner(
    task_name: str,
    *,
    mode: RunnerMode | str = RunnerMode.SIM,
    seed: int = 0,
    policy_dir: Path | str | None = None,
    allow_transfer: bool = False,
    registry: TaskRegistry | None = None,
    perception: str = "hybrid",
    planner_name: str = "fsm",
    controller: str | None = None,
    lowering: str = "auto",
    downward_ff_scale: float | None = None,
    dry_run: bool = False,
    skip_preflight: bool = False,
    perception_registry: PerceptionRegistry | None = None,
    planner_registry: PlannerRegistry | None = None,
    controller_registry: ControllerRegistry | None = None,
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    pp_cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    rl_cfg: RealPickPlaceRLConfig = RealPickPlaceRLConfig(),
    gripper_cfg: GripperConfig = GripperConfig(),
) -> TaskRunnerHandle:
    """Wire any registered `ManipulationTask` across Perception, Planner, and Controller axes."""
    reg = registry or default_task_registry()
    plugin = reg.get(task_name)
    resolved_ctrl = _resolve_controller_name(controller, policy_dir)
    pp_cfg = _apply_policy_contract_to_pp(
        pp_cfg,
        resolved_ctrl=resolved_ctrl,
        policy_dir=policy_dir,
        downward_ff_scale=downward_ff_scale,
    )
    _validate_axes(perception, planner_name, perception_registry, planner_registry)
    c_reg = controller_registry or default_controller_registry()
    c_factory = c_reg.get(resolved_ctrl)
    axes = {"perception": perception, "planner": planner_name, "controller": resolved_ctrl, "lowering": lowering}
    overrides = _compute_config_overrides(pp_cfg, downward_ff_scale, lowering)
    resolved_mode = RunnerMode(mode) if isinstance(mode, str) and mode in ("sim", "live") else mode
    if resolved_mode is RunnerMode.SIM:
        return _build_sim_task_runner(
            plugin,
            seed=seed,
            controller_factory=c_factory,
            policy_dir=policy_dir,
            allow_transfer=allow_transfer,
            lowering=lowering,
            downward_ff_scale=downward_ff_scale,
            axes=axes,
            overrides=overrides,
            env_cfg=env_cfg,
            pp_cfg=pp_cfg,
            rl_cfg=rl_cfg,
            gripper_cfg=gripper_cfg,
        )
    if resolved_mode is RunnerMode.LIVE:
        return _build_live_task_runner(
            plugin,
            controller_factory=c_factory,
            policy_dir=policy_dir,
            allow_transfer=allow_transfer,
            perception=perception,
            lowering=lowering,
            downward_ff_scale=downward_ff_scale,
            dry_run=dry_run,
            skip_preflight=skip_preflight,
            axes=axes,
            overrides=overrides,
            env_cfg=env_cfg,
            pp_cfg=pp_cfg,
            rl_cfg=rl_cfg,
            gripper_cfg=gripper_cfg,
        )
    raise ValueError(f"Unsupported mode '{mode}'. Expected 'sim' or 'live'.")


def _build_sim_task_runner(
    plugin: Any,
    *,
    seed: int,
    controller_factory: Any,
    policy_dir: Path | str | None,
    allow_transfer: bool,
    lowering: str,
    downward_ff_scale: float | None,
    axes: dict[str, str],
    overrides: dict[str, Any],
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    rl_cfg: RealPickPlaceRLConfig,
    gripper_cfg: GripperConfig,
) -> TaskRunnerHandle:
    """Build closed-loop physics SIL (`RealisticSceneBackend` + `SimJointBus` + `LeRobotSo101Backend` + `SimSceneObserver`)."""
    sim_cfg = env_cfg.sim_config()
    hw_cfg = HardwareConfig(port="sim")
    validate_safety_invariants(
        safety_cfg=env_cfg.safety_config(manipulation=True),
        anomaly_cfg=pp_cfg.anomalies,
        pp_cfg=pp_cfg,
        hw_cfg=hw_cfg,
        control_dt_s=sim_cfg.control_dt,
        cube_side_m=env_cfg.cube_side_m,
    )
    stack = _build_planner_stack(env_cfg, pp_cfg, calibration_path=None, gripper_cfg=gripper_cfg)
    fk = PositionIKSolver(stack.model, stack.ids, sim_cfg, IKConfig())
    joint_map = JointMap.from_model(stack.model, sim_cfg, hw_cfg)
    abort = build_sim_abort_token()

    layout = _default_sim_scene_layout(plugin.name, env_cfg, pp_cfg.cube_cv)
    dyn_cfg = RealPickPlaceDynamicsConfig(table_z_jitter_m=0.0, use_actuator_calibration=False)
    sim_scene = RealisticSceneBackend(env_cfg, dyn_cfg, object_specs=layout.specs, gripper_cfg=gripper_cfg)
    sim_bus = SimJointBus(sim_scene, joint_map, sim_cfg=sim_cfg)
    sim_scene.place_objects(layout.placements)
    for _ in range(5):
        sim_scene.step()

    backend = LeRobotSo101Backend(
        bus=sim_bus,
        joint_map=joint_map,
        safety=stack.safety,
        kinematics=fk,
        model=stack.model,
        sim_cfg=sim_cfg,
        hw_cfg=hw_cfg,
        clock=sim_bus,
        home_deg=pp_cfg.observation_deg,
        abort=abort,
    )
    backend.reset(np.random.default_rng(seed))
    sim_scene.place_objects(layout.placements)
    for _ in range(5):
        sim_scene.step()

    converter = FrameConverter(world_from_mount=Pose.euler_z(0.0, stack.planner.geometry.robot_mount_pos_m.tolist()))
    observer = SimSceneObserver(
        sim_scene,
        converter=converter,
        table_z_world_m=env_cfg.table_z_world_m,
        object_specs=layout.specs,
        zones_world=layout.zones_world,
    )
    open_rad = math.radians(gripper_cfg.open_deg)
    grasp_rad = math.radians(gripper_cfg.close_deg)
    skill_cfg = _skill_config_from_pp(env_cfg, pp_cfg, open_rad=open_rad, grasp_rad=grasp_rad)
    shield = ResidualSafetyShield(stack.safety, joint_limits=backend.joint_limits())
    ctrl: ControllerBundle = controller_factory(
        planner=stack.planner,
        shield=shield,
        arm_rate_rad=pp_cfg.arm_rate_rad,
        max_residual_rad=rl_cfg.max_residual_rad,
        history_len=rl_cfg.history_len,
        task_name=plugin.name,
        policy_dir=policy_dir,
        allow_transfer=allow_transfer,
        lowering=lowering,
        downward_ff_scale=downward_ff_scale,
        held_jaw_offset_m=pp_cfg.feedforward_grasp.held_jaw_offset_m,
        ff_blend_steps=pp_cfg.feedforward_grasp.ff_blend_steps,
        expected_control_dt_s=sim_cfg.control_dt,
    )
    ctx = SkillContext(
        backend=backend,
        planner=stack.planner,
        tracker=ctrl.tracker,
        grasp_guard=PhysicalGraspGuard(SIM_DEFAULT_GRIPPER_CAL, pp_cfg),
        lowering_factory=lambda rest_z: GuardedLoweringController(rest_z, pp_cfg),
        anomaly=RuntimeAnomalyDetector(pp_cfg.anomalies, sim_cfg.control_dt),
        observer=observer,
        collision_scene=stack.safety,
        abort=abort,
        converter=converter,
        config=skill_cfg,
        lowering_strategy=ctrl.lowering_strategy,
    )
    provenance = {"mode": "physics_sil", "seed": seed, "axes": axes, "config_overrides": overrides}
    task = plugin.build_task(
        skills=SkillKit.default(),
        calibration_provenance=provenance,
        policy_info=ctrl.policy_info,
    )
    return _TelemetryTaskRunnerHandle(task=task, ctx=ctx, policy=ctrl.policy)


def _construct_live_backend(
    *,
    hw_cfg: HardwareConfig,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    stack: _PlannerStack,
    abort: AbortToken,
) -> LeRobotSo101Backend:
    """Connect the follower bus and wrap it in a guarded backend without enabling torque yet."""
    sim_cfg = env_cfg.sim_config()
    return LeRobotSo101Backend(
        bus=_connect_live_bus(hw_cfg),
        joint_map=JointMap.from_model(stack.model, sim_cfg, hw_cfg),
        safety=stack.safety,
        kinematics=PositionIKSolver(stack.model, stack.ids, sim_cfg, IKConfig()),
        model=stack.model,
        sim_cfg=sim_cfg,
        hw_cfg=hw_cfg,
        home_deg=pp_cfg.observation_deg,
        abort=abort,
    )


def _read_observer_camera_settings(observer: Any) -> dict[str, Any] | None:
    """Read V4L2 camera settings from `observer` if supported."""
    cam_read = getattr(observer, "read_camera_settings", None)
    raw_cam = cam_read() if callable(cam_read) else None
    return dict(raw_cam) if isinstance(raw_cam, dict) else None


def _build_preflight_config(
    *,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    hw_cfg: HardwareConfig,
    bundle: RobotCalibrationBundle,
    include_servos: bool,
) -> PreflightConfig:
    """Build `PreflightConfig` for full live hardware or camera-only dry-run checks."""
    sim_cfg = env_cfg.sim_config()
    exposure = float(env_cfg.camera_exposure) if env_cfg.camera_exposure is not None else None
    return PreflightConfig(
        expected_joints=sim_cfg.joints if include_servos else (),
        min_voltage_v=pp_cfg.anomalies.warn_voltage_min_v,
        expected_p_gain=bundle.joint_mapping.position_p_gain if include_servos else None,
        expected_max_torque_limit=hw_cfg.expected_max_torque_limit if include_servos else None,
        expected_focus=env_cfg.camera_focus,
        expected_exposure=exposure,
    )


def _build_live_skill_context(
    *,
    backend: LeRobotSo101Backend,
    stack: _PlannerStack,
    observer: Any,
    abort: AbortToken,
    bundle: RobotCalibrationBundle,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    rl_cfg: RealPickPlaceRLConfig,
    controller_factory: Any,
    task_name: str = "pick_place",
    policy_dir: Path | str | None = None,
    allow_transfer: bool = False,
    lowering: str = "auto",
    downward_ff_scale: float | None = None,
) -> _LiveSkillWiring:
    """Assemble the live `SkillContext` and resolved `ControllerBundle` from backend and observer."""
    assert bundle.gripper is not None
    sim_cfg = env_cfg.sim_config()
    open_rad = backend.gripper_rad_from_pct(bundle.gripper.open_cmd_pct)
    grasp_rad = backend.gripper_rad_from_pct(bundle.gripper.grasp_cmd_pct)
    shield = ResidualSafetyShield(stack.safety, joint_limits=backend.joint_limits())
    ctrl: ControllerBundle = controller_factory(
        planner=stack.planner,
        shield=shield,
        arm_rate_rad=pp_cfg.arm_rate_rad,
        max_residual_rad=rl_cfg.max_residual_rad,
        history_len=rl_cfg.history_len,
        task_name=task_name,
        policy_dir=policy_dir,
        allow_transfer=allow_transfer,
        lowering=lowering,
        downward_ff_scale=downward_ff_scale,
        held_jaw_offset_m=pp_cfg.feedforward_grasp.held_jaw_offset_m,
        ff_blend_steps=pp_cfg.feedforward_grasp.ff_blend_steps,
        expected_control_dt_s=sim_cfg.control_dt,
    )
    ctx = SkillContext(
        backend=backend,
        planner=stack.planner,
        tracker=ctrl.tracker,
        grasp_guard=PhysicalGraspGuard(bundle.gripper, pp_cfg),
        lowering_factory=lambda rest_z: GuardedLoweringController(rest_z, pp_cfg),
        anomaly=RuntimeAnomalyDetector(pp_cfg.anomalies, sim_cfg.control_dt),
        observer=observer,
        collision_scene=stack.safety,
        abort=abort,
        converter=FrameConverter(world_from_mount=Pose.euler_z(0.0, stack.planner.geometry.robot_mount_pos_m.tolist())),
        config=_skill_config_from_pp(env_cfg, pp_cfg, open_rad=open_rad, grasp_rad=grasp_rad),
        lowering_strategy=ctrl.lowering_strategy,
    )
    return _LiveSkillWiring(ctx=ctx, ctrl=ctrl)


def _build_dry_run_backend(
    *,
    skip_preflight: bool,
    hw_cfg: HardwareConfig,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    bundle: RobotCalibrationBundle,
    stack: _PlannerStack,
    observer: Any,
    abort: AbortToken,
) -> _LiveBackendBundle:
    """Build shadow `FakeJointBus` backend while still verifying V4L2 camera locks when enabled."""
    from rbe_501_so101.hardware.bus import FakeJointBus
    from rbe_501_so101.hardware.clock import FakeClock

    cam_readback: dict[str, Any] = {}
    if not skip_preflight:
        cam_settings = _read_observer_camera_settings(observer)
        if cam_settings is not None:
            cfg = _build_preflight_config(
                env_cfg=env_cfg, pp_cfg=pp_cfg, hw_cfg=hw_cfg, bundle=bundle, include_servos=False
            )
            cam_readback = dict(run_preflight_check(None, cfg, camera_settings=cam_settings).camera_settings)
    sim_cfg = env_cfg.sim_config()
    joint_map = JointMap.from_model(stack.model, sim_cfg, hw_cfg)
    start_lerobot = joint_map.to_lerobot(np.deg2rad(pp_cfg.observation_deg))
    limits = {**{j: (-120.0, 120.0) for j in sim_cfg.arm_joints}, sim_cfg.gripper_joint: (0.0, 100.0)}
    bus = FakeJointBus(
        sim_cfg.joints,
        start_deg={k.removesuffix(".pos"): v for k, v in start_lerobot.items()},
        limits=limits,
    )
    backend = LeRobotSo101Backend(
        bus=bus,
        joint_map=joint_map,
        safety=stack.safety,
        kinematics=PositionIKSolver(stack.model, stack.ids, sim_cfg, IKConfig()),
        model=stack.model,
        sim_cfg=sim_cfg,
        hw_cfg=hw_cfg,
        clock=FakeClock(),
        home_deg=pp_cfg.observation_deg,
        abort=abort,
    )
    backend.reset(np.random.default_rng(0))
    return _LiveBackendBundle(backend=backend, camera_readback=cam_readback)


def _open_live_or_dry_run_backend(
    *,
    dry_run: bool,
    skip_preflight: bool,
    hw_cfg: HardwareConfig,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    bundle: RobotCalibrationBundle,
    stack: _PlannerStack,
    observer: Any,
    abort: AbortToken,
) -> _LiveBackendBundle:
    """Build either a shadow backend or a preflight-verified live backend (checking BEFORE enabling torque)."""
    if dry_run:
        return _build_dry_run_backend(
            skip_preflight=skip_preflight,
            hw_cfg=hw_cfg,
            env_cfg=env_cfg,
            pp_cfg=pp_cfg,
            bundle=bundle,
            stack=stack,
            observer=observer,
            abort=abort,
        )

    backend = _construct_live_backend(
        hw_cfg=hw_cfg, env_cfg=env_cfg, pp_cfg=pp_cfg, stack=stack, abort=abort
    )
    try:
        cam_readback: dict[str, Any] = {}
        motor_readback: tuple[_MotorReadback, ...] = ()
        if not skip_preflight:
            cam_settings = _read_observer_camera_settings(observer)
            cfg = _build_preflight_config(
                env_cfg=env_cfg, pp_cfg=pp_cfg, hw_cfg=hw_cfg, bundle=bundle, include_servos=True
            )
            report = run_preflight_check(backend.bus, cfg, camera_settings=cam_settings)
            cam_readback = dict(report.camera_settings)
            motor_readback = tuple(
                _MotorReadback(name=s.name, p=s.p, max_torque_limit=s.max_torque_limit)
                for s in report.motor_settings
            )
        backend.reset(np.random.default_rng(0))
    except Exception:
        backend.close()
        raise
    return _LiveBackendBundle(
        backend=backend,
        camera_readback=cam_readback,
        motor_readback=motor_readback,
    )


def _attach_live_overlay_provider(observer: Any, ctx: SkillContext) -> None:
    """Connect `observer` debug snapshots to live TCP axes, pinch markers, and `CollisionScene`."""
    setter = getattr(observer, "set_overlay_state_fn", None)
    if not callable(setter):
        return

    def _state_fn() -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, Any]:
        q = (
            ctx.last_state.qpos
            if ctx.last_state is not None
            else np.deg2rad(ctx.config.observation_deg)
        )
        tcp_pos, tcp_rot = ctx.planner.tcp_pose(q)
        pick_pt = ctx.planner.pinch_forward(q, held=False)
        held_pt = ctx.planner.pinch_forward(q, held=True)
        return tcp_pos, tcp_rot, pick_pt, held_pt, ctx.collision_scene.collision_scene

    setter(_state_fn)


def _build_live_task_runner(
    plugin: Any,
    *,
    controller_factory: Any,
    policy_dir: Path | str | None,
    allow_transfer: bool,
    perception: str,
    lowering: str,
    downward_ff_scale: float | None,
    dry_run: bool,
    skip_preflight: bool,
    axes: dict[str, str],
    overrides: dict[str, Any],
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    rl_cfg: RealPickPlaceRLConfig,
    gripper_cfg: GripperConfig = GripperConfig(),
) -> TaskRunnerHandle:
    """Build supervised live hardware runner (or `--dry-run` shadow runner without motor bus)."""
    bundle = load_calibration_bundle(require_live_vision=True, require_gripper=True)
    hw_cfg = env_cfg.hardware_config(manipulation=True)
    sim_cfg = env_cfg.sim_config()
    validate_safety_invariants(
        safety_cfg=env_cfg.safety_config(manipulation=True),
        anomaly_cfg=pp_cfg.anomalies,
        pp_cfg=pp_cfg,
        hw_cfg=hw_cfg,
        control_dt_s=sim_cfg.control_dt,
        cube_side_m=env_cfg.cube_side_m,
    )
    if not dry_run:
        confirm_live_hardware(hw_cfg.port)
    stack = _build_planner_stack(env_cfg, pp_cfg, gripper_cfg=gripper_cfg)
    converter = FrameConverter(world_from_mount=Pose.euler_z(0.0, stack.planner.geometry.robot_mount_pos_m.tolist()))
    abort, sig_token = build_live_abort_token()
    run_stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    artifacts_dir = pp_cfg.trials_dir / "live_observations" / run_stamp
    observer = _build_live_observer(
        env_cfg,
        pp_cfg,
        task_name=plugin.name,
        perception=perception,
        pan_world_xy=stack.planner.geometry.pan_axis_xy_world_m,
        converter=converter,
        artifacts_dir=artifacts_dir,
    )
    try:
        live_bundle = _open_live_or_dry_run_backend(
            dry_run=dry_run,
            skip_preflight=skip_preflight,
            hw_cfg=hw_cfg,
            env_cfg=env_cfg,
            pp_cfg=pp_cfg,
            bundle=bundle,
            stack=stack,
            observer=observer,
            abort=abort,
        )
    except Exception:
        _close_live_handles(observer, sig_token)
        raise
    wiring = _build_live_skill_context(
        backend=live_bundle.backend,
        stack=stack,
        observer=observer,
        abort=abort,
        bundle=bundle,
        env_cfg=env_cfg,
        pp_cfg=pp_cfg,
        rl_cfg=rl_cfg,
        controller_factory=controller_factory,
        task_name=plugin.name,
        policy_dir=policy_dir,
        allow_transfer=allow_transfer,
        lowering=lowering,
        downward_ff_scale=downward_ff_scale,
    )
    _attach_live_overlay_provider(observer, wiring.ctx)
    provenance = {
        **_provenance_dict(bundle),
        "axes": axes,
        "config_overrides": overrides,
        "dry_run": dry_run,
        "camera_settings_readback": dict(live_bundle.camera_readback),
        "motor_settings_readback": [m.to_dict() for m in live_bundle.motor_readback],
    }
    task = plugin.build_task(
        skills=SkillKit.default(),
        calibration_provenance=provenance,
        policy_info=wiring.ctrl.policy_info,
    )
    return _TelemetryTaskRunnerHandle(
        task=task,
        ctx=wiring.ctx,
        policy=wiring.ctrl.policy,
        _cleanup=lambda: _close_live_handles(observer, sig_token),
    )
