"""TDD tests for PR 5: CollisionScene, multi-cube sim, multi-object perception, and obstacle/yaw planning."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from rbe_501_so101.app.wiring import build_physical_planner
from rbe_501_so101.backends.sim.grasp_model import build_multi_cube_grasp_model
from rbe_501_so101.backends.sim.realistic_scene import RealisticSceneBackend
from rbe_501_so101.backends.sim.scene_backend import MujocoSceneBackend
from rbe_501_so101.config import (
    GripperConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceDynamicsConfig,
)
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.protocols import SceneObserver, SimWorldBackend
from rbe_501_so101.core.types import (
    CollisionScene,
    DetectedObject,
    HeldObjectSpec,
    ObjectSpec,
    ObstacleBox,
    PlanningError,
    SafetyAbort,
    SceneObservation,
    WorldModel,
)
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.perception.camera import CameraFrame
from rbe_501_so101.perception.detection import Detection, square_corners
from rbe_501_so101.perception.localization import LocalizationConfig
from rbe_501_so101.perception.object_localizer import (
    AprilTagMultiObjectLocalizer,
    MultiColorCubeLocalizer,
    MultiObjectLocalizationContext,
    MultiObjectLocalizer,
)
from rbe_501_so101.perception.planar import PlanarLocalizer, PlaneConfig
from rbe_501_so101.perception.sim_observer import SimSceneObserver
from rbe_501_so101.perception.stationary_capture import StationaryCaptureConfig, StationaryObservationCapturer
from rbe_501_so101.safety.monitor import SafetyMonitor


def _project_square_detection(
    tag_id: int,
    base_from_tag: Pose,
    base_from_camera: Pose,
    intrinsic: np.ndarray,
    size_m: float,
    timestamp_s: float = 1.0,
) -> Detection:
    """Synthesize a clean projected AprilTag detection from ground-truth pose."""
    corners_tag = square_corners(size_m)
    corners_base = corners_tag @ base_from_tag.matrix[:3, :3].T + base_from_tag.position
    cam_from_base = base_from_camera.inverse()
    rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]
    pts, _ = cv2.projectPoints(corners_base, rvec, cam_from_base.position, intrinsic, np.zeros(5))
    corners_px = pts.reshape(4, 2)
    camera_from_tag = cam_from_base @ base_from_tag
    return Detection(
        tag_id=tag_id,
        corners=corners_px,
        camera_from_tag=camera_from_tag,
        reprojection_px=0.1,
        timestamp_s=timestamp_s,
        ambiguity_gap_px=1.0,
    )


def test_safety_monitor_enforces_live_collision_scene_obstacles_and_held_cube() -> None:
    """`SafetyMonitor` blocks arm and held-cube collisions with active `ObstacleBox`es and respects exemptions."""
    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    safety = SafetyMonitor(model, ids, sim_cfg, env_cfg.safety_config(manipulation=True))
    planner = build_physical_planner(env_cfg, PhysicalPickPlaceConfig(), calibration_path=None)

    q_obs = np.deg2rad(PhysicalPickPlaceConfig().observation_deg)
    safety.check_command(q_obs)
    tcp_pos, _ = planner.tcp_pose(q_obs)
    pinch_pos = planner.pinch_forward(q_obs)

    # Placing an obstacle overlapping the gripper TCP must trigger SafetyAbort.
    blocking_box = ObstacleBox(
        object_id="tower_0",
        center_world_m=tcp_pos.copy(),
        half_extents_m=np.array([0.015, 0.015, 0.015]),
    )
    safety.set_collision_scene(CollisionScene(static_obstacles=(blocking_box,)))
    assert safety.clearance_margin(q_obs) < 0.0
    with pytest.raises(SafetyAbort, match="obstacle"):
        safety.check_command(q_obs)

    # Exempting `tower_0` restores clearance.
    safety.set_collision_scene(
        CollisionScene(static_obstacles=(blocking_box,), exempt_ids=frozenset({"tower_0"}))
    )
    safety.check_command(q_obs)

    # A held cube at the pinch point colliding with a nearby obstacle triggers SafetyAbort even if arm clears.
    held_half = np.array([0.0127, 0.0127, 0.0127])
    obstacle_at_pinch = ObstacleBox(
        object_id="cube_base",
        center_world_m=pinch_pos + np.array([0.0, 0.0, -0.018]),
        half_extents_m=held_half,
    )
    safety.set_collision_scene(
        CollisionScene(
            static_obstacles=(obstacle_at_pinch,),
            held_object=HeldObjectSpec(object_id="cube_top", half_extents_m=held_half),
        )
    )
    with pytest.raises(SafetyAbort, match="obstacle"):
        safety.check_command(q_obs)


def test_multi_cube_grasp_model_and_scene_backend_stacking_stability() -> None:
    """`MujocoSceneBackend` spawns N cubes, places them, detects grasp per ID, and verifies stable stacking."""
    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config(parked_bodies=())
    side = env_cfg.cube_side_m
    specs = (
        ObjectSpec("cube_0", side_m=side, mass_kg=0.015, rgba=(0.15, 0.35, 0.85, 1.0)),
        ObjectSpec("cube_1", side_m=side, mass_kg=0.015, rgba=(0.85, 0.20, 0.20, 1.0)),
        ObjectSpec("cube_2", side_m=side, mass_kg=0.015, rgba=(0.20, 0.75, 0.25, 1.0)),
    )
    model = build_multi_cube_grasp_model(sim_cfg, GripperConfig(), specs)
    for spec in specs:
        assert model.body(spec.object_id).id >= 0
        assert model.geom(f"{spec.object_id}_geom").id >= 0

    backend = MujocoSceneBackend(sim_cfg, GripperConfig(), object_specs=specs)
    try:
        assert isinstance(backend, SimWorldBackend)
        backend.reset(np.random.default_rng(0))
        z0 = backend.rest_z_for("cube_0")
        z1 = z0 + side
        base_xy = np.array([0.02, 0.02])
        backend.place_objects(
            {
                "cube_0": (np.array([base_xy[0], base_xy[1], z0]), 0.1, 0.015),
                "cube_1": (np.array([base_xy[0], base_xy[1], z1 + 0.0005]), 0.1, 0.015),
                "cube_2": (np.array([0.05, -0.08, z0]), 0.0, 0.015),
            }
        )
        for _ in range(15):
            backend.step()

        assert backend.is_stacked_stable("cube_1", "cube_0") is True
        assert backend.is_stacked_stable("cube_2", "cube_0") is False
        poses = backend.object_poses()
        assert set(poses) == {"cube_0", "cube_1", "cube_2"}
        assert all(p.frame is FrameId.WORLD for p in poses.values())
        gs = backend.grasp_state("cube_1")
        assert gs.grasped is False
        assert abs(gs.obj.p_s[2] - z1) < 0.003
    finally:
        backend.close()


def test_realistic_scene_backend_and_sim_scene_observer() -> None:
    """`RealisticSceneBackend` + `SimSceneObserver` track multi-cube world poses and stack levels."""
    env_cfg = PhysicalEnvironmentConfig()
    side = env_cfg.cube_side_m
    specs = (
        ObjectSpec("cube_0", side_m=side),
        ObjectSpec("cube_1", side_m=side),
    )
    backend = RealisticSceneBackend(
        env_cfg=env_cfg,
        dyn_cfg=RealPickPlaceDynamicsConfig(use_actuator_calibration=False).for_nominal(),
        object_specs=specs,
    )
    try:
        backend.reset(np.random.default_rng(0))
        z0 = backend.rest_z_for("cube_0")
        backend.place_objects(
            {
                "cube_0": (np.array([0.02, -0.05, z0]), 0.25, 0.015),
                "cube_1": (np.array([0.02, -0.05, z0 + side]), 0.25, 0.015),
            }
        )
        converter = FrameConverter.from_mount_position(env_cfg.robot_mount_pos_m)
        dest_world = FramePose(FrameId.WORLD, Pose.euler_z(0.0, [0.01, 0.07, z0]))
        observer = SimSceneObserver(
            sim_world=backend,
            converter=converter,
            object_specs=specs,
            table_z_world_m=env_cfg.table_z_world_m,
            zones_world={"destination": dest_world},
        )
        assert isinstance(observer, SceneObserver)
        obs = observer.capture()
        assert len(obs.objects) == 2
        assert obs.object("cube_0").pose.frame is FrameId.WORLD
        assert obs.object("cube_0").stack_level == 0
        assert obs.object("cube_1").stack_level == 1
        assert "destination" in obs.zones
        assert obs.zones["destination"].frame is FrameId.WORLD
    finally:
        backend.close()


def test_multi_object_apriltag_perception_with_world_model_prior_and_optional_dest() -> None:
    """`PlanarLocalizer(require_destination=False)` + `MultiObjectLocalizer` localize tabletop & level-1 cubes."""
    side = 0.0254
    table_z = -0.0025
    intrinsic = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)
    frame = CameraFrame(
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
        intrinsic=intrinsic,
        distortion=np.zeros(5, dtype=float),
        timestamp_s=1.0,
    )
    # Camera above and slightly in front, looking down at the desk.
    rot_cam = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
    base_from_cam = Pose.of(rot_cam, [0.22, 0.0, 0.45])
    anchor_a = Pose.euler_z(0.0, [0.15, -0.10, table_z])
    anchor_b = Pose.euler_z(0.0, [0.15, 0.10, table_z])

    loc_cfg = LocalizationConfig(
        base_from_anchor={0: anchor_a, 6: anchor_b},
        destination_id=7,
        cube_side_m=side,
        anchor_black_sizes_m={0: 0.050, 6: 0.050},
    )
    plane_cfg = PlaneConfig(table_z_base_m=table_z, tag_black_m=0.020, destination_black_m=0.050, anchor_mode="primary")

    # Place cube_1 stacked on cube_0 (top tag 2 at table_z + 2*side) with cube_0 occluded below.
    cube1_top = Pose.euler_z(0.15, [0.22, -0.04, table_z + 2.0 * side])
    specs = (
        ObjectSpec("cube_0", side_m=side, top_tag_id=1),
        ObjectSpec("cube_1", side_m=side, top_tag_id=2),
    )

    detections = [
        _project_square_detection(0, anchor_a, base_from_cam, intrinsic, 0.050),
        _project_square_detection(6, anchor_b, base_from_cam, intrinsic, 0.050),
        _project_square_detection(2, cube1_top, base_from_cam, intrinsic, 0.020),
    ]
    # WorldModel prior knows cube_0 is at (0.22, -0.04) in ROBOT_MOUNT -> converted to WORLD.
    converter = FrameConverter.from_mount_position((-0.20, 0.0, 0.4775))
    table_z_world = 0.4775 + table_z
    prior_obs = SceneObservation(
        objects=(
            DetectedObject(
                object_id="cube_0",
                pose=converter.to_world(FramePose(FrameId.ROBOT_MOUNT, Pose.euler_z(0.15, [0.22, -0.04, table_z + side / 2.0]))),
                side_m=side,
                source="apriltag_planar",
                confidence=1.0,
                stack_level=0,
            ),
        ),
        zones={},
        base_from_camera=converter.to_world(FramePose(FrameId.ROBOT_MOUNT, base_from_cam)),
        anchor_ids=(0, 6),
        timestamp_s=0.0,
    )
    prior_world = WorldModel().with_observation(prior_obs)

    multi_loc = MultiObjectLocalizer((AprilTagMultiObjectLocalizer(plane_cfg),))
    planar = PlanarLocalizer(loc_cfg, plane_cfg, require_destination=False, converter=converter)
    obs = planar.observe_frame(frame, detections, object_specs=specs, multi_localizer=multi_loc, prior=prior_world)
    assert "destination" not in obs.zones
    det1 = obs.object("cube_1")
    assert det1.pose.frame is FrameId.WORLD
    assert det1.stack_level == 1
    np.testing.assert_allclose(det1.pose.position[:2], [0.02, -0.04], atol=0.002)
    assert abs(det1.pose.position[2] - (table_z_world + 1.5 * side)) < 0.002

    # Also test StationaryObservationCapturer aggregation and spread validation.
    class _StaticObsSource:
        def capture_observation(self, prior: WorldModel | None = None) -> SceneObservation:
            return obs

    capturer = StationaryObservationCapturer(_StaticObsSource(), StationaryCaptureConfig(num_frames=3))
    agg = capturer.capture(prior=prior_world)
    assert agg.object("cube_1").stack_level == 1


def test_planner_transfer_handles_elevated_stacking_yaw_alignment_and_obstacles() -> None:
    """`plan_transfer` aligns target yaw, clears elevated towers, and respects live `CollisionScene` obstacles."""
    env_cfg = PhysicalEnvironmentConfig()
    pp_cfg = PhysicalPickPlaceConfig()
    planner = build_physical_planner(env_cfg, pp_cfg, calibration_path=None)
    q_obs = np.deg2rad(pp_cfg.observation_deg)
    open_rad = math.radians(45.0)
    grasp_rad = math.radians(-10.0)
    side = env_cfg.cube_side_m
    z0 = env_cfg.table_z_world_m + side / 2.0

    # Stack cube_1 from pickup onto cube_0 at target (level 1 -> z = z0 + side) with aligned target_yaw.
    cube_world = Pose.euler_z(0.2, [0.02, -0.08, z0])
    target_yaw = 0.55
    target_world = Pose.euler_z(target_yaw, [0.02, 0.06, z0 + side])
    carry_z = z0 + side + pp_cfg.lift_height_m

    transfer = planner.plan_transfer(
        cube_world,
        target_world,
        q_obs,
        object_id="cube_1",
        open_rad=open_rad,
        grasp_rad=grasp_rad,
        carry_z_world_m=carry_z,
        target_yaw_rad=target_yaw,
    )
    assert transfer.object_id == "cube_1"
    assert transfer.pick is not None and transfer.place is not None
    assert "carry" in transfer.segments and "lower_full" in transfer.segments
    # Carry height must reach the requested elevated carry_z.
    assert max(p[2] for p in transfer.place.carry.waypoints_xyz) >= carry_z - 0.005
    # Final jaw axis at destination must align modulo 90 deg with target_yaw.
    dest_yaw = math.atan2(transfer.place.jaw_axis_dest[1], transfer.place.jaw_axis_dest[0])
    mod90_err = abs((dest_yaw - target_yaw + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0)
    assert mod90_err < math.radians(5.0)

    # Now place a standing 2-cube tower obstacle midway between well-separated pickup/destination -> low carry fails PlanningError.
    wide_pick = Pose.euler_z(0.2, [0.02, -0.10, z0])
    wide_dest = Pose.euler_z(0.0, [0.02, 0.10, z0])
    tower_obstacle = ObstacleBox(
        object_id="standing_tower",
        center_world_m=np.array([0.02, 0.00, z0 + side * 0.5]),
        half_extents_m=np.array([side * 0.5, side * 0.5, side]),
    )
    planner.safety.set_collision_scene(CollisionScene(static_obstacles=(tower_obstacle,)))
    with pytest.raises(PlanningError):
        planner.plan_transfer(
            wide_pick,
            wide_dest,
            q_obs,
            object_id="cube_1",
            open_rad=open_rad,
            grasp_rad=grasp_rad,
            carry_z_world_m=z0 + 0.025,
        )
    # Raising carry_z above the 2-cube tower + finger tip clearance succeeds cleanly!
    cleared = planner.plan_transfer(
        wide_pick,
        wide_dest,
        q_obs,
        object_id="cube_1",
        open_rad=open_rad,
        grasp_rad=grasp_rad,
        carry_z_world_m=z0 + 0.090,
    )
    assert cleared.min_clearance_m >= 0.002


def test_multi_color_cube_localizer_detects_distinct_cubes_from_rgb() -> None:
    """`MultiColorCubeLocalizer` localizes distinct colored cubes on the table plane via ray-plane projection."""
    intrinsic = np.array([[900.0, 0.0, 320.0], [0.0, 900.0, 240.0], [0.0, 0.0, 1.0]], dtype=float)
    cam_pos = np.array([0.25, 0.0, 0.45])
    rot = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float)
    mat = np.eye(4)
    mat[:3, :3] = rot
    mat[:3, 3] = cam_pos
    base_from_camera = Pose(mat)
    table_z = 0.0
    side = 0.0254
    img = np.full((480, 640, 3), 240, dtype=np.uint8)
    cam_from_base = base_from_camera.inverse()
    rvec = cv2.Rodrigues(cam_from_base.matrix[:3, :3])[0]

    def _draw_cube(xy: tuple[float, float], rgb: tuple[int, int, int]) -> None:
        h = side / 2.0
        pts_3d = np.array(
            [
                [xy[0] + dx, xy[1] + dy, table_z + dz]
                for dx in (-h, h)
                for dy in (-h, h)
                for dz in (0.0, side)
            ],
            dtype=float,
        )
        px, _ = cv2.projectPoints(pts_3d, rvec, cam_from_base.position, intrinsic, np.zeros(5))
        hull = cv2.convexHull(np.round(px.reshape(-1, 2)).astype(np.int32))
        cv2.fillConvexPoly(img, hull, rgb)

    _draw_cube((0.25, -0.05), (30, 210, 40))   # green (H ~ 60)
    _draw_cube((0.25, 0.05), (30, 60, 220))    # blue  (H ~ 115)
    frame = CameraFrame(image=img, intrinsic=intrinsic, distortion=np.zeros(5), timestamp_s=3.0)
    specs = (
        ObjectSpec(object_id="cube_0", side_m=side, color_hsv=((45, 80, 50), (75, 255, 255))),
        ObjectSpec(object_id="cube_1", side_m=side, color_hsv=((95, 80, 50), (135, 255, 255))),
    )
    ctx = MultiObjectLocalizationContext(
        frame=frame,
        world_from_camera=base_from_camera,
        detections={},
        object_specs=specs,
        table_z_world_m=table_z,
        prior=None,
    )
    from rbe_501_so101.config import CubeCvConfig

    found = MultiColorCubeLocalizer(
        base_cv_cfg=CubeCvConfig(include_top_face=True),
        pan_world_xy=np.array([0.0388353, 0.0]),
    ).localize_all(ctx, frozenset({"cube_0", "cube_1"}))
    assert set(found.keys()) == {"cube_0", "cube_1"}
    assert np.linalg.norm(found["cube_0"].pose.pose.position[:2] - np.array([0.25, -0.05])) < 0.008
    assert np.linalg.norm(found["cube_1"].pose.pose.position[:2] - np.array([0.25, 0.05])) < 0.008

