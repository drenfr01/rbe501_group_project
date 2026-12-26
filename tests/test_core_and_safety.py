"""TDD tests for PR 2: core/ geometry & domain models, safety/, encapsulation fixes, and app/."""

from __future__ import annotations

import math
import pickle
import signal

import numpy as np
import pytest


def test_frame_pose_and_converter_round_trip_and_frame_safety() -> None:
    """`FrameConverter` converts WORLD <-> ROBOT_MOUNT and rejects wrong-frame inputs."""
    from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose

    world_from_mount = Pose.of(np.eye(3), [-0.20, 0.0, 0.4775])
    conv = FrameConverter(world_from_mount)

    cube_mount = FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.5, [0.22, -0.05, 0.017]))
    cube_world = conv.to_world(cube_mount)
    assert cube_world.frame is FrameId.WORLD
    assert cube_world.position == pytest.approx([0.02, -0.05, 0.4945])
    assert cube_world.yaw == pytest.approx(0.5)

    back = conv.to_mount(cube_world)
    assert back.frame is FrameId.ROBOT_MOUNT
    assert back.position == pytest.approx(cube_mount.position)
    assert back.yaw == pytest.approx(cube_mount.yaw)

    # Idempotent when already in target frame
    assert conv.to_world(cube_world).position == pytest.approx(cube_world.position)
    assert conv.to_mount(cube_mount).position == pytest.approx(cube_mount.position)

    # Camera frame cannot be implicitly treated as world or mount
    cam_pose = FramePose(FrameId.CAMERA, Pose.of(np.eye(3), [0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="frame"):
        conv.to_world(cam_pose)
    with pytest.raises(ValueError, match="frame"):
        conv.to_mount(cam_pose)


def test_world_model_lifecycle_and_collision_scene_generation() -> None:
    """`WorldModel` tracks observe -> pick -> place transitions and builds `CollisionScene`."""
    from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
    from rbe_501_so101.core.types import (
        DetectedObject,
        ObjectStatus,
        SceneObservation,
        WorldModel,
    )

    c0 = DetectedObject(
        object_id="cube_0",
        pose=FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.0, [0.20, 0.0, 0.0176])),
        side_m=0.0254,
        source="apriltag_planar",
        confidence=0.98,
    )
    c1 = DetectedObject(
        object_id="cube_1",
        pose=FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.3, [0.25, 0.08, 0.0176])),
        side_m=0.0254,
        source="cv_3d_silhouette",
        confidence=0.91,
    )
    obs = SceneObservation(
        objects=(c0, c1),
        zones={"destination": FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.0, [0.20, 0.12, 0.0176]))},
        base_from_camera=FramePose(FrameId.ROBOT_MOUNT, Pose.of(np.eye(3), [0.34, -0.41, 0.35])),
        anchor_ids=(0, 6),
        timestamp_s=1.25,
    )
    assert obs.object("cube_0").object_id == "cube_0"
    with pytest.raises(KeyError):
        obs.object("missing_cube")

    world = WorldModel().with_observation(obs, converter=FrameConverter.from_mount_position((-0.20, 0.0, 0.4775)))
    assert set(world.objects) == {"cube_0", "cube_1"}
    assert world.objects["cube_0"].status is ObjectStatus.ON_TABLE
    assert world.held_object_id is None

    # Pick cube_1 -> held_object set, excluded from static obstacles
    world_picked = world.mark_picked("cube_1")
    assert world_picked.held_object_id == "cube_1"
    assert world_picked.objects["cube_1"].status is ObjectStatus.IN_HAND
    scene = world_picked.to_collision_scene()
    assert scene.held_object is not None and scene.held_object.object_id == "cube_1"
    assert tuple(o.object_id for o in scene.static_obstacles) == ("cube_0",)

    # Exempting support cube removes it from active static collision checks
    scene_exempt = world_picked.to_collision_scene(exempt_object_ids=frozenset({"cube_0"}))
    assert scene_exempt.active_obstacles() == ()

    # Place cube_1 onto cube_0 -> stacked status, no held object
    stacked_pose = FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.0, 0.0, 0.52]))
    world_placed = world_picked.mark_placed("cube_1", stacked_pose, support_id="cube_0")
    assert world_placed.held_object_id is None
    assert world_placed.objects["cube_1"].status is ObjectStatus.STACKED
    assert world_placed.objects["cube_1"].support_id == "cube_0"
    assert world_placed.objects["cube_1"].stack_level == 1


def test_cooperative_abort_tokens() -> None:
    """`NoOpAbortToken`, `KeyAbortToken`, `SignalAbortToken`, and `CompositeAbortToken` enforce cooperative stops."""
    from rbe_501_so101.core.protocols import AbortToken
    from rbe_501_so101.core.types import SafetyAbort
    from rbe_501_so101.hardware.operator import ScriptedKeys
    from rbe_501_so101.safety.abort import CompositeAbortToken, KeyAbortToken, NoOpAbortToken, SignalAbortToken

    noop = NoOpAbortToken()
    assert isinstance(noop, AbortToken)
    noop.check()

    key_token = KeyAbortToken(ScriptedKeys([None, "x", "q"]))
    key_token.check()
    key_token.check()
    with pytest.raises(SafetyAbort, match="operator"):
        key_token.check()

    # SignalAbortToken triggers cleanly when handler is invoked
    with SignalAbortToken(signals=(signal.SIGUSR1,)) as sig_token:
        sig_token.check()
        sig_token._handle(signal.SIGUSR1, None)
        assert sig_token.triggered
        with pytest.raises(SafetyAbort, match="signal"):
            sig_token.check()

    # Composite delegates in order
    comp = CompositeAbortToken((NoOpAbortToken(), KeyAbortToken(ScriptedKeys(["q"]))))
    with pytest.raises(SafetyAbort):
        comp.check()


def test_safety_monitor_collision_scene_port_and_protocol() -> None:
    """`SafetyMonitor` in `safety.monitor` implements `SafetyChecker` and `CollisionScenePort`."""
    from rbe_501_so101.config import SafetyConfig, SimConfig
    from rbe_501_so101.core.protocols import CollisionScenePort, SafetyChecker
    from rbe_501_so101.core.types import CollisionScene, ObstacleBox
    from rbe_501_so101.kinematics.model_indices import load_sim_model
    from rbe_501_so101.safety.monitor import SafetyMonitor

    sim_cfg = SimConfig()
    model = load_sim_model(sim_cfg)
    monitor = SafetyMonitor.from_model(model, sim_cfg, SafetyConfig())
    assert isinstance(monitor, SafetyChecker)
    assert isinstance(monitor, CollisionScenePort)
    assert monitor.collision_scene.static_obstacles == ()

    box = ObstacleBox(object_id="cube_0", center_world_m=np.array([0.0, 0.0, 0.49]), half_extents_m=np.full(3, 0.0127))
    scene = CollisionScene(static_obstacles=(box,))
    monitor.set_collision_scene(scene)
    assert monitor.collision_scene == scene


def test_jaw_ik_encapsulation_and_planner_tcp_pose() -> None:
    """`JawIKSolver` accepts `joint_limits` + exposes `solve_nominal`, and planner exposes `tcp_pose`."""
    from rbe_501_so101.app.wiring import build_physical_planner
    from rbe_501_so101.config import PhysicalEnvironmentConfig, PhysicalPickPlaceConfig
    from rbe_501_so101.core.types import JointLimits

    env_cfg = PhysicalEnvironmentConfig()
    pp_cfg = PhysicalPickPlaceConfig()
    custom_limits = JointLimits(
        lower=np.array([-1.5, -1.5, -1.5, -1.5, -2.0]),
        upper=np.array([1.5, 1.5, 1.5, 1.5, 2.0]),
    )
    planner = build_physical_planner(env_cfg, pp_cfg, calibration_path=None, joint_limits=custom_limits)
    q_home = np.deg2rad(np.asarray(env_cfg.sim_config().initial_deg, dtype=float))
    pos, rot = planner.tcp_pose(q_home)
    assert pos.shape == (3,)
    assert rot.shape == (3, 3)
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)


def test_backend_sync_to_pose_encapsulation() -> None:
    """`sync_to_pose` works cleanly through `RealisticPickPlaceBackend` -> `PerturbedBackend` -> `ServoEffectsBackend`."""
    from rbe_501_so101.config import PhysicalEnvironmentConfig, RealPickPlaceDynamicsConfig
    from rbe_501_so101.envs.real_pick_place_backend import RealisticPickPlaceBackend

    backend = RealisticPickPlaceBackend(
        PhysicalEnvironmentConfig(),
        RealPickPlaceDynamicsConfig().for_nominal(),
    )
    try:
        rng = np.random.default_rng(0)
        backend.reset(rng)
        q_target = np.array([0.1, -0.25, 0.45, 0.3, -0.15, math.radians(35.0)])
        state = backend.sync_to_pose(q_target)
        assert state.qpos == pytest.approx(q_target, abs=1e-2)
        assert state.qvel == pytest.approx(np.zeros(6))
        assert state.q_cmd == pytest.approx(q_target)
    finally:
        backend.close()


def test_app_registry_and_picklable_env_factory() -> None:
    """`TaskRegistry` registers plugins safely and `app.envs.make_pick_place_env` is picklable for SubprocVecEnv."""
    from pathlib import Path

    from rbe_501_so101.app.envs import make_pick_place_env
    from rbe_501_so101.app.registry import TaskRegistry
    from rbe_501_so101.core.protocols import TaskPlugin

    registry = TaskRegistry()
    plugin = TaskPlugin(
        name="dummy_task",
        default_rl_config=lambda: None,
        build_env_factory=lambda **_: make_pick_place_env,
        build_task=lambda **_: None,
        default_trials_dir=Path("data/trials/dummy"),
    )
    registry.register(plugin)
    assert registry.get("dummy_task") is plugin
    assert "dummy_task" in registry.list_tasks()
    with pytest.raises(ValueError, match="already registered"):
        registry.register(plugin)
    with pytest.raises(KeyError):
        registry.get("nonexistent")

    factory = make_pick_place_env(seed=7)
    unpickled = pickle.loads(pickle.dumps(factory))
    assert callable(unpickled)


def test_world_model_error_and_occlusion_edge_cases() -> None:
    """`WorldModel` rejects unknown picks/places and keeps occluded objects in `CollisionScene`."""
    from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
    from rbe_501_so101.core.types import ObjectState, ObjectStatus, TrackedObject, WorldModel

    conv = FrameConverter.from_mount_position((-0.20, 0.0, 0.4775))
    fp_mount = FramePose(FrameId.ROBOT_MOUNT, Pose.of(np.eye(3), [0.20, 0.0, 0.0]))
    fp_world = conv.to_world(fp_mount)
    assert fp_world.position == pytest.approx([0.0, 0.0, 0.4775])

    obj_state = ObjectState(p_s=np.array([0.0, 0.0, 0.55]), rest_z=0.49, mass_kg=0.05)
    assert obj_state.lift_m == pytest.approx(0.06)

    world = WorldModel(
        objects={
            "hidden": TrackedObject(
                object_id="hidden",
                pose=fp_world,
                side_m=0.0254,
                status=ObjectStatus.OCCLUDED,
            )
        }
    )
    assert tuple(o.object_id for o in world.to_collision_scene().static_obstacles) == ("hidden",)
    with pytest.raises(KeyError):
        world.mark_picked("ghost")
    with pytest.raises(KeyError):
        world.mark_placed("ghost", fp_world, support_id=None)


def test_robot_calibration_bundle_validate_consistency_checks() -> None:
    """`RobotCalibrationBundle.validate_consistency()` catches P-gain, cube-width, camera, and schema mismatches."""
    from dataclasses import replace
    from pathlib import Path

    from rbe_501_so101.core.calibration_models import (
        ActuatorCalibrationModel,
        CalibrationProvenance,
        CameraIntrinsicsModel,
        GripperCalibrationModel,
        JointActuatorCalibration,
        JointMappingCalibration,
        PhysicalSetupConfig,
        RobotCalibrationBundle,
    )
    from rbe_501_so101.core.geometry import Pose

    setup = PhysicalSetupConfig(
        status="MEASURED_FOR_LOCALIZATION_VALIDATION",
        measurements_verified=True,
        camera_model="Logitech C920s",
        resolution_width_height=(1920, 1080),
        fps=30,
        calibration_file=Path("data/calibration/camera_calibration.json"),
        robot_mount_pos_m=(-0.20, 0.0, 0.4775),
        table_z_base_m=0.00491,
        cube_dimensions_m=(0.0254, 0.0254, 0.0254),
        base_from_anchor_a=Pose.of(np.eye(3), [0.1, -0.1, 0.00491]),
        base_from_anchor_b=Pose.of(np.eye(3), [0.3, 0.2, 0.00491]),
        destination_tag_from_cube_center=Pose.of(np.eye(3), [-0.085, 0.0, 0.0127]),
        tag_dictionary="DICT_APRILTAG_36h11",
        black_square_sizes_m={0: 0.07, 6: 0.07, 1: 0.02},
    )
    assert setup.table_z_world_m == pytest.approx(0.48241)
    assert setup.cube_side_m == pytest.approx(0.0254)

    jm = JointMappingCalibration(
        schema=1,
        robot_id="rbe501_follower",
        position_p_gain=24,
        real_half_range_deg=(118.7, 87.8, 97.0, 104.9, 180.0),
        rest_deg=(0.0, -90.0, 90.0, 60.0, 0.0, 10.0),
        joint_map={"shoulder_pan": (1.0, 0.0)},
    )
    act = ActuatorCalibrationModel(
        joints=(JointActuatorCalibration(joint="shoulder_pan", kp_nm_per_rad=11.0),),
        schema=1,
        position_p_gain=24,
    )
    grip = GripperCalibrationModel(
        robot_id="rbe501_follower",
        cube_width_mm=25.4,
        empty_closed_pct=0.2,
        cube_contact_pct=14.2,
        full_open_pct=60.9,
        open_cmd_pct=29.2,
        grasp_cmd_pct=8.2,
        held_cube_measured_pct=13.1,
        empty_at_grasp_cmd_pct=8.9,
        jaw_cube_min_pct=11.1,
        jaw_cube_max_pct=16.2,
        max_hold_load_fraction=0.45,
        passive_samples=(),
        powered_steps=(),
    )
    cam = CameraIntrinsicsModel(
        width=1920,
        height=1080,
        camera_matrix=np.eye(3),
        dist_coeffs=np.zeros(5),
        reprojection_rmse_px=0.5,
        num_frames=20,
    )
    prov = CalibrationProvenance(git_commit="abc123", file_sha256={"setup": "deadbeef"})
    bundle = RobotCalibrationBundle(setup=setup, joint_mapping=jm, actuator=act, gripper=grip, camera=cam, provenance=prov)
    bundle.validate_consistency(require_live_vision=True, require_gripper=True)

    with pytest.raises(ValueError, match="P-gain mismatch"):
        replace(bundle, actuator=replace(act, position_p_gain=16)).validate_consistency(
            require_live_vision=False, require_gripper=False
        )
    with pytest.raises(ValueError, match="Cube width mismatch"):
        replace(bundle, gripper=replace(grip, cube_width_mm=30.0)).validate_consistency(
            require_live_vision=False, require_gripper=True
        )
    with pytest.raises(ValueError, match="Camera resolution mismatch"):
        replace(bundle, camera=replace(cam, width=1280, height=720)).validate_consistency(
            require_live_vision=True, require_gripper=False
        )
    with pytest.raises(ValueError, match="Gripper calibration is required"):
        replace(bundle, gripper=None).validate_consistency(require_live_vision=False, require_gripper=True)
    with pytest.raises(ValueError, match="Camera intrinsics calibration is required"):
        replace(bundle, camera=None).validate_consistency(require_live_vision=True, require_gripper=False)

