"""Composition Root wiring helpers constructing concrete adapters and injecting protocols."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from rbe_501_so101.app.config import SIM_DEFAULT_GRIPPER_CAL as SIM_DEFAULT_GRIPPER_CAL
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
from rbe_501_so101.control.residual_tracker import RealPickPlaceObservationBuilder, ResidualSegmentTracker
from rbe_501_so101.core.calibration_models import RobotCalibrationBundle
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.protocols import AbortToken, JointBus, ManipulationTask, ResidualPolicy, TimeScaler
from rbe_501_so101.core.types import JointLimits, ObjectSpec, RungMode, SkillConfig, TaskTrialResult
from rbe_501_so101.hardware.joint_mapping import JointMap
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
        gripper=GripperFrameSpec(site_name=sim_cfg.tcp_site, pinch_clearance_m=gripper_cfg.pinch_clearance_m),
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
    pan_base_xy: np.ndarray | None = None,
) -> Any:
    """Wire the USB camera estimate source into a stationary `SceneObserver`."""
    from rbe_501_so101.core.config import StationaryCaptureConfig
    from rbe_501_so101.perception.stationary_capture import (
        StationaryEstimateObserver,
        StationarySceneCapturer,
        UsbEstimateSource,
    )

    source = UsbEstimateSource(
        resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE),
        env_cfg,
        snapshot_path=pp_cfg.trials_dir / pp_cfg.debug_capture_filename,
        cube_detector_mode=pp_cfg.cube_detector_mode,
        cube_cv_cfg=pp_cfg.cube_cv,
        pan_base_xy=pan_base_xy,
    )
    capturer = StationarySceneCapturer(source, StationaryCaptureConfig.from_pick_place(pp_cfg))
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
    obs_deg = tuple(float(v) for v in pp_cfg.observation_deg)
    return SkillConfig(
        observation_deg=obs_deg,  # type: ignore[arg-type]
        park_duration_s=pp_cfg.ramp_duration_s,
        table_z_world_m=env_cfg.table_z_world_m,
        cube_side_m=env_cfg.cube_side_m,
        open_rad=open_rad,
        grasp_rad=grasp_rad,
        close_steps=max(30, pp_cfg.grasp_settle_steps + 20),
        open_steps=max(20, pp_cfg.release_settle_steps + 10),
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
) -> tuple[tuple[ObjectSpec, ...], dict[str, tuple[np.ndarray, float, float]], dict[str, Pose]]:
    """Return `(object_specs, initial_placements_world, zones_world)` for physics SIL."""
    side = env_cfg.cube_side_m
    z0 = env_cfg.table_z_world_m + side / 2.0
    if task_name == "stacking":
        specs = (
            ObjectSpec(object_id="cube_0", side_m=side, mass_kg=0.015, rgba=(0.15, 0.45, 0.85, 1.0)),
            ObjectSpec(object_id="cube_1", side_m=side, mass_kg=0.015, rgba=(0.85, 0.25, 0.20, 1.0)),
            ObjectSpec(object_id="cube_2", side_m=side, mass_kg=0.015, rgba=(0.20, 0.75, 0.30, 1.0)),
        )
        placements = {
            "cube_0": (np.array([0.02, 0.00, z0]), 0.0, 0.015),
            "cube_1": (np.array([0.02, -0.09, z0]), 0.0, 0.015),
            "cube_2": (np.array([0.02, 0.09, z0]), 0.0, 0.015),
        }
        return specs, placements, {}
    specs = (ObjectSpec(object_id="cube_0", side_m=side, mass_kg=0.015, rgba=(0.15, 0.45, 0.85, 1.0)),)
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


def build_task_runner(
    task_name: str,
    *,
    mode: RunnerMode | str = RunnerMode.SIM,
    seed: int = 0,
    policy_dir: Path | str | None = None,
    allow_transfer: bool = False,
    registry: TaskRegistry | None = None,
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    pp_cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
    rl_cfg: RealPickPlaceRLConfig = RealPickPlaceRLConfig(),
    gripper_cfg: GripperConfig = GripperConfig(),
) -> TaskRunnerHandle:
    """Wire any registered `ManipulationTask` in closed-loop physics SIL (`sim`) or `live` mode."""
    reg = registry or default_task_registry()
    plugin = reg.get(task_name)
    policy, policy_info = _load_optional_policy(policy_dir, task_name=task_name, allow_transfer=allow_transfer)
    resolved_mode = RunnerMode(mode) if isinstance(mode, str) and mode in ("sim", "live") else mode
    if resolved_mode is RunnerMode.SIM:
        return _build_sim_task_runner(
            plugin,
            seed=seed,
            policy=policy,
            policy_info=policy_info,
            env_cfg=env_cfg,
            pp_cfg=pp_cfg,
            rl_cfg=rl_cfg,
            gripper_cfg=gripper_cfg,
        )
    if resolved_mode is RunnerMode.LIVE:
        return _build_live_task_runner(
            plugin,
            policy=policy,
            policy_info=policy_info,
            env_cfg=env_cfg,
            pp_cfg=pp_cfg,
            rl_cfg=rl_cfg,
        )
    raise ValueError(f"Unsupported mode '{mode}'. Expected 'sim' or 'live'.")


def _build_sim_task_runner(
    plugin: Any,
    *,
    seed: int,
    policy: ResidualPolicy | None,
    policy_info: dict[str, Any] | None,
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
    # Re-seat cubes cleanly after reset ramp settles arm at park pose.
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
    tracker = ResidualSegmentTracker(
        pinch_fk=planner.pinch_forward,
        gravity_ff=planner.apply_gravity_ff,
        shield=shield,
        obs_builder=RealPickPlaceObservationBuilder(rl_cfg.history_len),
        arm_rate_rad=pp_cfg.arm_rate_rad,
        max_residual_rad=rl_cfg.max_residual_rad,
    )
    ctx = SkillContext(
        backend=backend,
        planner=planner,
        tracker=tracker,
        grasp_guard=PhysicalGraspGuard(SIM_DEFAULT_GRIPPER_CAL, pp_cfg),
        lowering_factory=lambda rest_z: GuardedLoweringController(rest_z, pp_cfg),
        anomaly=RuntimeAnomalyDetector(pp_cfg.anomalies, sim_cfg.control_dt),
        observer=observer,
        collision_scene=planner.safety,
        abort=abort,
        converter=converter,
        config=skill_cfg,
    )
    task = plugin.build_task(
        skills=SkillKit.default(),
        calibration_provenance={"mode": "physics_sil", "seed": seed},
        policy_info=policy_info,
    )
    return TaskRunnerHandle(task=task, ctx=ctx, policy=policy)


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
) -> SkillContext:
    """Assemble the live `SkillContext` from the connected backend and USB observer."""
    assert bundle.gripper is not None
    sim_cfg = env_cfg.sim_config()
    open_rad = backend.gripper_rad_from_pct(bundle.gripper.open_cmd_pct)
    grasp_rad = backend.gripper_rad_from_pct(bundle.gripper.grasp_cmd_pct)
    shield = ResidualSafetyShield(planner.safety, joint_limits=backend.joint_limits())
    tracker = ResidualSegmentTracker(
        pinch_fk=planner.pinch_forward,
        gravity_ff=planner.apply_gravity_ff,
        shield=shield,
        obs_builder=RealPickPlaceObservationBuilder(rl_cfg.history_len),
        arm_rate_rad=pp_cfg.arm_rate_rad,
        max_residual_rad=rl_cfg.max_residual_rad,
    )
    return SkillContext(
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
    )


def _build_live_task_runner(
    plugin: Any,
    *,
    policy: ResidualPolicy | None,
    policy_info: dict[str, Any] | None,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    rl_cfg: RealPickPlaceRLConfig,
) -> TaskRunnerHandle:
    """Build supervised live hardware runner using validated `RobotCalibrationBundle` and `SignalAbortToken`."""
    bundle = load_calibration_bundle(require_live_vision=True, require_gripper=True)
    hw_cfg = env_cfg.hardware_config(manipulation=True)
    validate_safety_invariants(
        safety_cfg=env_cfg.safety_config(manipulation=True),
        anomaly_cfg=pp_cfg.anomalies,
        pp_cfg=pp_cfg,
        hw_cfg=hw_cfg,
        control_dt_s=env_cfg.sim_config().control_dt,
        cube_side_m=env_cfg.cube_side_m,
    )
    confirm_live_hardware(hw_cfg.port)
    planner = build_physical_planner(env_cfg, pp_cfg)
    abort, sig_token = build_live_abort_token()
    observer = _build_live_observer(env_cfg, pp_cfg, pan_base_xy=planner.geometry.pan_axis_xy_mount_m)
    try:
        backend = _open_live_backend(hw_cfg=hw_cfg, env_cfg=env_cfg, pp_cfg=pp_cfg, planner=planner, abort=abort)
    except Exception:
        _close_live_handles(observer, sig_token)
        raise
    ctx = _build_live_skill_context(
        backend=backend,
        planner=planner,
        observer=observer,
        abort=abort,
        bundle=bundle,
        env_cfg=env_cfg,
        pp_cfg=pp_cfg,
        rl_cfg=rl_cfg,
    )
    task = plugin.build_task(
        skills=SkillKit.default(),
        calibration_provenance=_provenance_dict(bundle),
        policy_info=policy_info,
    )
    return TaskRunnerHandle(task=task, ctx=ctx, policy=policy, _cleanup=lambda: _close_live_handles(observer, sig_token))
