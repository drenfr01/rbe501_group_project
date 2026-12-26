"""Composition Root wiring helpers constructing concrete adapters and injecting protocols."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from rbe_501_so101.app.config import SIM_DEFAULT_GRIPPER_CAL as SIM_DEFAULT_GRIPPER_CAL
from rbe_501_so101.app.registries import (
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
from rbe_501_so101.control.lowering_strategies import GuardedLoweringStrategy
from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder
from rbe_501_so101.control.residual_tracker import ResidualSegmentTracker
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


def build_physical_planner(
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    calibration_path: str | None = DEFAULT_CALIBRATION_FILE,
    joint_limits: JointLimits | None = None,
    scaler: TimeScaler | None = None,
    gripper_cfg: GripperConfig = GripperConfig(),
) -> PhysicalTrajectoryPlanner:
    """Wire a `PhysicalTrajectoryPlanner` and `SafetyMonitor` sharing one `MjModel` and `RobotGeometry`."""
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
    return PhysicalTrajectoryPlanner.from_environment(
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
    pan_base_xy: np.ndarray | None = None,
    pan_world_xy: np.ndarray | None = None,
    converter: FrameConverter | None = None,
    artifacts_dir: Path | None = None,
) -> Any:
    """Wire USB camera into legacy single-cube observer (`pick_place`) or `WORLD` multi-object observer."""
    from rbe_501_so101.core.config import StationaryCaptureConfig
    from rbe_501_so101.perception.object_localizer import (
        AprilTagMultiObjectLocalizer,
        MultiColorCubeLocalizer,
        MultiObjectLocalizer,
    )
    from rbe_501_so101.perception.physical_setup import PhysicalSetup
    from rbe_501_so101.perception.stationary_capture import (
        StationaryEstimateObserver,
        StationaryObservationCapturer,
        StationarySceneCapturer,
        UsbEstimateSource,
        UsbObservationSource,
    )

    setup_path = resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE)
    cap_cfg = StationaryCaptureConfig.from_pick_place(pp_cfg)
    if task_name == "stacking":
        setup = PhysicalSetup.load(setup_path, "joint")
        specs, _, _ = _default_sim_scene_layout(task_name, env_cfg)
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
            object_specs=specs,
            multi_localizer=multi_loc,
            require_destination=False,
            converter=converter,
            artifacts_dir=artifacts_dir,
        )
        return StationaryObservationCapturer(source, cap_cfg)

    source = UsbEstimateSource(
        setup_path,
        env_cfg,
        snapshot_path=pp_cfg.trials_dir / pp_cfg.debug_capture_filename,
        cube_detector_mode=pp_cfg.cube_detector_mode,
        cube_cv_cfg=pp_cfg.cube_cv,
        pan_base_xy=pan_base_xy,
    )
    capturer = StationarySceneCapturer(source, cap_cfg)
    return StationaryEstimateObserver(capturer, source)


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
    )


def _default_sim_scene_layout(
    task_name: str,
    env_cfg: PhysicalEnvironmentConfig,
) -> tuple[tuple[ObjectSpec, ...], dict[str, tuple[np.ndarray, float, float]], dict[str, FramePose]]:
    """Return `(object_specs, initial_placements_world, zones_world)` for physics SIL."""
    side = env_cfg.cube_side_m
    z0 = env_cfg.table_z_world_m + side / 2.0
    if task_name == "stacking":
        blue = (0.15, 0.35, 0.85, 1.0)
        specs = (
            ObjectSpec(object_id="cube_0", side_m=side, mass_kg=0.015, rgba=blue, top_tag_id=1),
            ObjectSpec(object_id="cube_1", side_m=side, mass_kg=0.015, rgba=blue, top_tag_id=2),
            ObjectSpec(object_id="cube_2", side_m=side, mass_kg=0.015, rgba=blue, top_tag_id=3),
        )
        placements = {
            "cube_0": (np.array([0.02, 0.00, z0]), 0.0, 0.015),
            "cube_1": (np.array([0.02, -0.09, z0]), 0.0, 0.015),
            "cube_2": (np.array([0.02, 0.09, z0]), 0.0, 0.015),
        }
        return specs, placements, {}
    specs = (ObjectSpec(object_id="cube_0", side_m=side, mass_kg=0.015, rgba=(0.15, 0.35, 0.85, 1.0)),)
    placements = {"cube_0": (np.array([0.02, -0.06, z0]), 0.0, 0.015)}
    zones = {"destination": FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.02, 0.06, env_cfg.table_z_world_m]))}
    return specs, placements, zones


def _load_optional_policy(
    policy_dir: Path | str | None,
    *,
    task_name: str,
    allow_transfer: bool,
) -> tuple[ResidualPolicy | None, dict[str, Any] | None]:
    """Load an optional task-tagged policy checkpoint with compatibility enforcement."""
    if policy_dir is None:
        return None, None
    repo = TaskPolicyRepository(resolve_project_path(policy_dir))
    policy = repo.load_policy(
        tag="best",
        expected_task=task_name,
        expected_obs_schema="real_pick_place_v1",
        expected_obs_dim=139,
        allow_transfer=allow_transfer,
    )
    info = {
        "run_dir": str(repo.run_dir),
        "task": policy.metadata.task,
        "obs_schema": policy.metadata.obs_schema,
        "obs_dim": policy.metadata.obs_dim,
    }
    return policy, info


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


def _attach_stage_latencies(result: TaskTrialResult) -> TaskTrialResult:
    """Populate `metrics['stage_latencies_ms']` from step traces for benchmark provenance."""
    capture_ms = 0.0
    plan_ms = 0.0
    dts = [float(s.loop_dt_ms) for s in result.steps if s.loop_dt_ms > 0.0]
    p99_ms = float(np.percentile(dts, 99)) if dts else 0.0
    result.metrics.setdefault(
        "stage_latencies_ms",
        {"capture_ms": capture_ms, "plan_ms": plan_ms, "control_p99_ms": p99_ms},
    )
    return result


class _TelemetryTaskRunnerHandle(TaskRunnerHandle):
    """`TaskRunnerHandle` recording `stage_latencies_ms` on trial completion."""

    def run(self, *, rung: RungMode = RungMode.FULL) -> TaskTrialResult:
        return _attach_stage_latencies(super().run(rung=rung))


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
    from dataclasses import replace

    reg = registry or default_task_registry()
    plugin = reg.get(task_name)
    resolved_ctrl = _resolve_controller_name(controller, policy_dir)
    if downward_ff_scale is not None:
        pp_cfg = replace(
            pp_cfg,
            feedforward_grasp=replace(pp_cfg.feedforward_grasp, downward_gravity_ff_scale=float(downward_ff_scale)),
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
    planner = build_physical_planner(env_cfg, pp_cfg, calibration_path=None, gripper_cfg=gripper_cfg)
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    fk = PositionIKSolver(model, ids, sim_cfg, IKConfig())
    joint_map = JointMap.from_model(model, sim_cfg, hw_cfg)
    abort = build_sim_abort_token()

    specs, placements, zones_world = _default_sim_scene_layout(plugin.name, env_cfg)
    dyn_cfg = RealPickPlaceDynamicsConfig(table_z_jitter_m=0.0, use_actuator_calibration=False)
    sim_scene = RealisticSceneBackend(env_cfg, dyn_cfg, object_specs=specs, gripper_cfg=gripper_cfg)
    sim_bus = SimJointBus(sim_scene, joint_map, sim_cfg=sim_cfg)
    sim_scene.place_objects(placements)
    for _ in range(5):
        sim_scene.step()

    backend = LeRobotSo101Backend(
        bus=sim_bus,
        joint_map=joint_map,
        safety=planner.safety,
        kinematics=fk,
        model=model,
        sim_cfg=sim_cfg,
        hw_cfg=hw_cfg,
        clock=sim_bus,
        home_deg=pp_cfg.observation_deg,
        abort=abort,
    )
    backend.reset(np.random.default_rng(seed))
    sim_scene.place_objects(placements)
    for _ in range(5):
        sim_scene.step()

    converter = FrameConverter(world_from_mount=Pose.euler_z(0.0, planner.geometry.robot_mount_pos_m.tolist()))
    observer = SimSceneObserver(
        sim_scene,
        converter=converter,
        table_z_world_m=env_cfg.table_z_world_m,
        object_specs=specs,
        zones_world=zones_world,
    )
    open_rad = math.radians(gripper_cfg.open_deg)
    grasp_rad = math.radians(gripper_cfg.close_deg)
    skill_cfg = _skill_config_from_pp(env_cfg, pp_cfg, open_rad=open_rad, grasp_rad=grasp_rad)
    shield = ResidualSafetyShield(planner.safety, joint_limits=backend.joint_limits())
    ctrl = controller_factory(
        planner=planner,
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
    )
    ctx = SkillContext(
        backend=backend,
        planner=planner,
        tracker=ctrl.tracker,
        grasp_guard=PhysicalGraspGuard(SIM_DEFAULT_GRIPPER_CAL, pp_cfg),
        lowering_factory=lambda rest_z: GuardedLoweringController(rest_z, pp_cfg),
        anomaly=RuntimeAnomalyDetector(pp_cfg.anomalies, sim_cfg.control_dt),
        observer=observer,
        collision_scene=planner.safety,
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


def _open_live_backend(
    *,
    hw_cfg: HardwareConfig,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    planner: PhysicalTrajectoryPlanner,
    abort: AbortToken,
) -> LeRobotSo101Backend:
    """Connect the follower bus, construct the guarded backend, and ramp to the observation pose."""
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    backend = LeRobotSo101Backend(
        bus=_connect_live_bus(hw_cfg),
        joint_map=JointMap.from_model(model, sim_cfg, hw_cfg),
        safety=planner.safety,
        kinematics=PositionIKSolver(model, ids, sim_cfg, IKConfig()),
        model=model,
        sim_cfg=sim_cfg,
        hw_cfg=hw_cfg,
        home_deg=pp_cfg.observation_deg,
        abort=abort,
    )
    backend.reset(np.random.default_rng(0))
    return backend


def _build_live_skill_context(
    *,
    backend: LeRobotSo101Backend,
    planner: PhysicalTrajectoryPlanner,
    observer: Any,
    abort: AbortToken,
    bundle: RobotCalibrationBundle,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    rl_cfg: RealPickPlaceRLConfig,
    controller_factory: Any = None,
    task_name: str = "pick_place",
    policy_dir: Path | str | None = None,
    allow_transfer: bool = False,
    lowering: str = "auto",
    downward_ff_scale: float | None = None,
) -> tuple[SkillContext, Any]:
    """Assemble the live `SkillContext` and resolved controller bundle from backend and observer."""
    assert bundle.gripper is not None
    sim_cfg = env_cfg.sim_config()
    open_rad = backend.gripper_rad_from_pct(bundle.gripper.open_cmd_pct)
    grasp_rad = backend.gripper_rad_from_pct(bundle.gripper.grasp_cmd_pct)
    shield = ResidualSafetyShield(planner.safety, joint_limits=backend.joint_limits())
    if controller_factory is not None:
        ctrl = controller_factory(
            planner=planner,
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
        )
        tracker = ctrl.tracker
        lowering_strategy = ctrl.lowering_strategy
    else:
        ctrl = None
        tracker = ResidualSegmentTracker(
            pinch_fk=planner.pinch_forward,
            gravity_ff=planner.apply_gravity_ff,
            shield=shield,
            obs_builder=PickPlaceObsBuilder(rl_cfg.history_len),
            arm_rate_rad=pp_cfg.arm_rate_rad,
            max_residual_rad=rl_cfg.max_residual_rad,
        )
        lowering_strategy = GuardedLoweringStrategy()
    ctx = SkillContext(
        backend=backend,
        planner=planner,
        tracker=tracker,
        grasp_guard=PhysicalGraspGuard(bundle.gripper, pp_cfg),
        lowering_factory=lambda rest_z: GuardedLoweringController(rest_z, pp_cfg),
        anomaly=RuntimeAnomalyDetector(pp_cfg.anomalies, sim_cfg.control_dt),
        observer=observer,
        collision_scene=planner.safety,
        abort=abort,
        converter=FrameConverter(world_from_mount=Pose.euler_z(0.0, planner.geometry.robot_mount_pos_m.tolist())),
        config=_skill_config_from_pp(env_cfg, pp_cfg, open_rad=open_rad, grasp_rad=grasp_rad),
        lowering_strategy=lowering_strategy,
    )
    return ctx, ctrl


def _open_live_or_dry_run_backend(
    *,
    dry_run: bool,
    skip_preflight: bool,
    hw_cfg: HardwareConfig,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    bundle: RobotCalibrationBundle,
    planner: PhysicalTrajectoryPlanner,
    observer: Any,
    abort: AbortToken,
) -> tuple[LeRobotSo101Backend, dict[str, Any], list[dict[str, Any]]]:
    """Build either a shadow `FakeJointBus` backend or a preflight-verified live backend."""
    sim_cfg = env_cfg.sim_config()
    if dry_run:
        from rbe_501_so101.hardware.bus import FakeJointBus
        from rbe_501_so101.hardware.clock import FakeClock

        model = load_sim_model(sim_cfg)
        ids = ModelIndices.from_model(model, sim_cfg)
        backend = LeRobotSo101Backend(
            bus=FakeJointBus(sim_cfg.joints),
            joint_map=JointMap.from_model(model, sim_cfg, hw_cfg),
            safety=planner.safety,
            kinematics=PositionIKSolver(model, ids, sim_cfg, IKConfig()),
            model=model,
            sim_cfg=sim_cfg,
            hw_cfg=hw_cfg,
            clock=FakeClock(),
            home_deg=pp_cfg.observation_deg,
            abort=abort,
        )
        return backend, {}, []

    backend = _open_live_backend(hw_cfg=hw_cfg, env_cfg=env_cfg, pp_cfg=pp_cfg, planner=planner, abort=abort)
    if skip_preflight:
        return backend, {}, []
    src_read = getattr(getattr(observer, "_source", None), "read_camera_settings", None)
    cam_settings = src_read() if callable(src_read) else None
    report = run_preflight_check(
        backend._bus,
        PreflightConfig(
            expected_joints=sim_cfg.joints,
            min_voltage_v=pp_cfg.anomalies.warn_voltage_min_v,
            expected_p_gain=bundle.joint_mapping.position_p_gain,
            expected_focus=env_cfg.camera_focus,
            expected_exposure=float(env_cfg.camera_exposure) if env_cfg.camera_exposure is not None else None,
        ),
        camera_settings=cam_settings,
    )
    motor_readback = [
        {"name": s.name, "p": s.p, "max_torque_limit": s.max_torque_limit} for s in report.motor_settings
    ]
    return backend, dict(report.camera_settings), motor_readback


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
    planner = build_physical_planner(env_cfg, pp_cfg)
    converter = FrameConverter(world_from_mount=Pose.euler_z(0.0, planner.geometry.robot_mount_pos_m.tolist()))
    abort, sig_token = build_live_abort_token()
    artifacts_dir = pp_cfg.trials_dir / "live_observations"
    observer = _build_live_observer(
        env_cfg,
        pp_cfg,
        task_name=plugin.name,
        perception=perception,
        pan_base_xy=planner.geometry.pan_axis_xy_mount_m,
        pan_world_xy=planner.geometry.pan_axis_xy_world_m,
        converter=converter,
        artifacts_dir=artifacts_dir,
    )
    try:
        backend, cam_readback, motor_readback = _open_live_or_dry_run_backend(
            dry_run=dry_run,
            skip_preflight=skip_preflight,
            hw_cfg=hw_cfg,
            env_cfg=env_cfg,
            pp_cfg=pp_cfg,
            bundle=bundle,
            planner=planner,
            observer=observer,
            abort=abort,
        )
    except Exception:
        _close_live_handles(observer, sig_token)
        raise
    ctx, ctrl = _build_live_skill_context(
        backend=backend,
        planner=planner,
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
    provenance = {
        **_provenance_dict(bundle),
        "axes": axes,
        "config_overrides": overrides,
        "dry_run": dry_run,
        "camera_settings_readback": cam_readback,
        "motor_settings_readback": motor_readback,
    }
    task = plugin.build_task(
        skills=SkillKit.default(),
        calibration_provenance=provenance,
        policy_info=None if ctrl is None else ctrl.policy_info,
    )
    return _TelemetryTaskRunnerHandle(
        task=task,
        ctx=ctx,
        policy=None if ctrl is None else ctrl.policy,
        _cleanup=lambda: _close_live_handles(observer, sig_token),
    )
