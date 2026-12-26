"""Phase 0A MuJoCo physics and geometry invariant test suite (TDD)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from rbe_501_so101.app.wiring import build_physical_planner, build_task_runner
from rbe_501_so101.config import (
    SIM_PAN_AXIS_XY,
    SIM_ROBOT_MOUNT_POS_M,
    GripperConfig,
    PhysicalEnvironmentConfig,
    PinchIKConfig,
    SimConfig,
)
from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
from rbe_501_so101.core.types import (
    CollisionScene,
    DetectedObject,
    HeldObjectSpec,
    ObstacleBox,
    SceneObservation,
    WorldModel,
)
from rbe_501_so101.envs.pick_place_real_env import SO101PickPlaceRealEnv
from rbe_501_so101.kinematics.geometry import GripperFrameSpec, RobotGeometry
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.kinematics.pinch_ik import PinchIKSolver
from rbe_501_so101.perception.sim_observer import SimSceneObserver
from rbe_501_so101.planning.planner import SYMMETRIC_BRANCH_OFFSETS_RAD
from rbe_501_so101.safety.monitor import SafetyMonitor
from rbe_501_so101.tasks.skills.kit import SkillKit
from rbe_501_so101.tasks.stacking.env import SO101StackRealEnv


def _mesh_vertices_in_world(model: mujoco.MjModel, data: mujoco.MjData, mesh_name: str) -> np.ndarray:
    """Return all world-frame vertices `(N, 3)` of the mesh geom referencing `mesh_name`."""
    mesh_id = model.mesh(mesh_name).id
    geom_id = next(
        g
        for g in range(model.ngeom)
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and int(model.geom_dataid[g]) == mesh_id
    )
    start = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    verts = model.mesh_vert[start : start + count]
    rot = data.geom_xmat[geom_id].reshape(3, 3)
    return data.geom_xpos[geom_id] + verts @ rot.T


def _box_point_cloud_clearance_m(
    points_world: np.ndarray,
    box_center: np.ndarray,
    box_rot: np.ndarray,
    half_extents: np.ndarray,
) -> float:
    """Minimum Euclidean distance (m) from any point in `points_world` to an oriented box."""
    local = (points_world - box_center) @ box_rot
    excess = np.maximum(np.abs(local) - half_extents, 0.0)
    return float(np.linalg.norm(excess, axis=1).min())


def _eval_top_down_jaw_state(
    env_cfg: PhysicalEnvironmentConfig,
    gripper_cfg: GripperConfig,
    jaw_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, RobotGeometry]:
    """Solve a top-down pose and return `(p_tcp, r_sb, fixed_w, moving_w, geom)` at `jaw_deg`."""
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    geom = RobotGeometry.from_model(
        model,
        sim_cfg,
        gripper=GripperFrameSpec(pinch_clearance_m=gripper_cfg.pinch_clearance_m),
    )
    solver = PinchIKSolver(model, ids, PinchIKConfig(), geom.gripper.pick_pinch_point_b(env_cfg.cube_side_m))
    goal = np.array([geom.pan_axis_xy_world_m[0] + 0.19, 0.0, env_cfg.cube_rest_z_world_m + 0.03], dtype=float)
    ik_res = solver.solve(goal, np.deg2rad(sim_cfg.initial_deg), top_down=True)
    assert ik_res.converged(), f"Top-down IK failed: err={ik_res.error_m:.4f}, tilt={ik_res.tilt_rad:.4f}"
    data = mujoco.MjData(model)
    q = ik_res.q.copy()
    q[ids.n_arm] = math.radians(jaw_deg)
    data.qpos[ids.qpos_adr] = q
    mujoco.mj_kinematics(model, data)
    p_tcp = data.site_xpos[ids.tcp_site].copy()
    r_sb = data.site_xmat[ids.tcp_site].reshape(3, 3).copy()
    fixed_w = _mesh_vertices_in_world(model, data, gripper_cfg.fixed_jaw_mesh)
    moving_w = _mesh_vertices_in_world(model, data, gripper_cfg.moving_jaw_mesh)
    return p_tcp, r_sb, fixed_w, moving_w, geom


def _run_branch_pick_place(
    env_cfg: PhysicalEnvironmentConfig,
    start_world: np.ndarray,
    dest_world: np.ndarray,
    branch_offset_rad: float,
) -> np.ndarray:
    """Execute one closed-loop MuJoCo pick-and-place using `branch_offset_rad` and return final cube world XYZ."""
    handle = build_task_runner("pick_place", mode="sim", seed=0, env_cfg=env_cfg)
    try:
        ctx = handle.ctx
        assert isinstance(ctx.observer, SimSceneObserver)
        ctx.observer.sim_world.place_objects({"cube_0": (start_world, math.pi / 4.0, 0.015)})
        for _ in range(5):
            ctx.observer.sim_world.step()
        skills = SkillKit.default()
        skills.park.run(ctx)
        cube = skills.observe.run(ctx, required_objects=("cube_0",)).observation.object("cube_0")
        cube_world = ctx.converter.to_world(cube.pose).pose
        q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
        pick_plan = ctx.planner.plan_pick(
            cube_world.position,
            cube_world.yaw,
            q_start,
            object_id="cube_0",
            open_rad=ctx.config.open_rad,
            grasp_rad=ctx.config.grasp_rad,
            branch_offset_rad=branch_offset_rad,
        )
        pick_out = skills.pick.run(ctx, target=cube, plan=pick_plan)
        place_plan = ctx.planner.plan_place(
            pick_plan.lift.waypoints_xyz[-1],
            pick_out.jaw_axis_world,
            dest_world,
            pick_plan.lift.waypoints_q[-1],
            grasp_rad=ctx.config.grasp_rad,
            open_rad=ctx.config.open_rad,
        )
        place_out = skills.place.run(
            ctx,
            object_id=pick_out.held_object_id,
            target_pose_world=Pose.euler_z(0.0, dest_world),
            support_z_world_m=env_cfg.table_z_world_m,
            plan=place_plan,
            jaw_axis_world=pick_out.jaw_axis_world,
        )
        assert place_out.released
        after = skills.observe.run(ctx, required_objects=("cube_0",)).observation
        return ctx.converter.to_world(after.object("cube_0").pose).pose.position.copy()
    finally:
        handle.close()


def test_fixed_jaw_pad_site_exists_and_aligns_with_gripper_site() -> None:
    """`so101.xml` defines `fixed_jaw_pad_site` on `gripper_link` aligned with `gripper_site`."""
    sim_cfg = SimConfig()
    model = load_sim_model(sim_cfg)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    tcp_id = model.site(sim_cfg.tcp_site).id
    pad_id = model.site("fixed_jaw_pad_site").id
    assert model.body(int(model.site_bodyid[pad_id])).name == "gripper_link"
    np.testing.assert_allclose(data.site_xpos[pad_id], data.site_xpos[tcp_id], atol=1e-6)
    np.testing.assert_allclose(data.site_xmat[pad_id], data.site_xmat[tcp_id], atol=1e-6)
    assert float(model.site_rgba[pad_id, 3]) == pytest.approx(0.0)


def test_fixed_jaw_pad_site_pose_in_mjcf_drives_pinch_points() -> None:
    """Shifting or rotating `fixed_jaw_pad_site` in MJCF updates `RobotGeometry` pinch points."""
    sim_cfg = SimConfig()
    spec = mujoco.MjSpec.from_file(str(sim_cfg.model_path))
    tcp_site = spec.site(sim_cfg.tcp_site)
    pad_site = spec.site("fixed_jaw_pad_site")
    # In gripper_link frame, gripper_site has quat=(0, 0, 1, 0) => R = diag(-1, 1, -1).
    # Shifting pad_site by [+0.003, 0.001, -0.002] in gripper_link corresponds to [-0.003, +0.001, +0.002] in gripper_site.
    pad_site.pos = np.asarray(tcp_site.pos, dtype=float) + np.array([0.003, 0.001, -0.002], dtype=float)
    # Rotate pad_site by +90 deg about +Z_site relative to gripper_site: q_tcp * q_z(90 deg) = (0, s, s, 0).
    pad_site.quat = np.array([0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0], dtype=float)

    model = spec.compile()
    geom = RobotGeometry.from_model(model, sim_cfg, gripper=GripperFrameSpec(pinch_clearance_m=0.004, held_jaw_offset_m=0.002))
    side_m = 0.0254
    pick_dist = side_m / 2.0 + 0.004
    held_dist = pick_dist - 0.002
    # Pad +X_pad points along +Y_site (since R_tcp^T @ R_pad is Rot_z(+90 deg) => -X_pad maps to -Y_site).
    expected_pad_pos = np.array([-0.003, 0.001, 0.002], dtype=float)
    np.testing.assert_allclose(geom.gripper.pad_pos_in_tcp_m, expected_pad_pos, atol=1e-6)
    np.testing.assert_allclose(geom.gripper.pick_pinch_point_b(side_m), expected_pad_pos + np.array([0.0, -pick_dist, 0.0]), atol=1e-6)
    np.testing.assert_allclose(geom.gripper.held_pinch_point_b(side_m), expected_pad_pos + np.array([0.0, -held_dist, 0.0]), atol=1e-6)


def test_robot_geometry_matches_mjcf_and_legacy_constants() -> None:
    """`RobotGeometry.from_model` matches MJCF CAD & legacy constants on nominal and shifted-table models."""
    nominal_cfg = SimConfig()
    nominal_geom = RobotGeometry.from_model(load_sim_model(nominal_cfg), nominal_cfg)

    env_cfg = PhysicalEnvironmentConfig()
    shifted_cfg = env_cfg.sim_config()
    shifted_model = load_sim_model(shifted_cfg)
    shifted_geom = RobotGeometry.from_model(shifted_model, shifted_cfg)

    for geom in (nominal_geom, shifted_geom):
        np.testing.assert_allclose(geom.robot_mount_pos_m, np.asarray(SIM_ROBOT_MOUNT_POS_M), atol=1e-5)
        np.testing.assert_allclose(geom.pan_axis_xy_world_m, np.asarray(SIM_PAN_AXIS_XY), atol=1e-5)
        assert not geom.robot_mount_pos_m.flags.writeable
        assert not geom.pan_axis_xy_world_m.flags.writeable

    np.testing.assert_allclose(nominal_geom.robot_mount_pos_m, shifted_geom.robot_mount_pos_m, atol=1e-9)
    np.testing.assert_allclose(nominal_geom.pan_axis_xy_world_m, shifted_geom.pan_axis_xy_world_m, atol=1e-9)

    shifted_data = mujoco.MjData(shifted_model)
    mujoco.mj_kinematics(shifted_model, shifted_data)
    table_id = shifted_model.geom(shifted_cfg.table_top_geom).id
    table_top_z = float(shifted_data.geom_xpos[table_id, 2] + shifted_model.geom_size[table_id, 2])
    assert table_top_z == pytest.approx(env_cfg.table_z_world_m, abs=1e-6)


def test_gripper_frame_spec_pinch_points_and_validation() -> None:
    """`GripperFrameSpec` computes pick/held pinch points along `-X_site` and rejects invalid inputs."""
    spec = GripperFrameSpec(pinch_clearance_m=0.004, held_jaw_offset_m=0.0)
    side_m = 0.0254
    expected_pick = np.array([-(side_m / 2.0 + 0.004), 0.0, 0.0])
    np.testing.assert_allclose(spec.pick_pinch_point_b(side_m), expected_pick, atol=1e-12)
    np.testing.assert_allclose(spec.held_pinch_point_b(side_m), expected_pick, atol=1e-12)

    offset_spec = GripperFrameSpec(pinch_clearance_m=0.004, held_jaw_offset_m=0.002)
    np.testing.assert_allclose(offset_spec.held_pinch_point_b(side_m), expected_pick + np.array([0.002, 0.0, 0.0]), atol=1e-12)
    with pytest.raises(ValueError):
        GripperFrameSpec(pinch_clearance_m=-0.001)
    with pytest.raises(ValueError):
        spec.pick_pinch_point_b(0.0)


def test_moving_jaw_closes_toward_plus_x_site_around_pick_pinch() -> None:
    """Against real SO-101 STL meshes, the moving jaw closes along `+X_site` and brackets `pick_pinch_point_b`."""
    env_cfg = PhysicalEnvironmentConfig()
    gripper_cfg = GripperConfig()
    p_tcp, r_sb, fixed_w, moving_open_w, geom = _eval_top_down_jaw_state(env_cfg, gripper_cfg, gripper_cfg.open_deg)
    _, _, _, moving_closed_w, _ = _eval_top_down_jaw_state(env_cfg, gripper_cfg, gripper_cfg.close_deg)

    fixed_site = (fixed_w - p_tcp) @ r_sb
    moving_open_site = (moving_open_w - p_tcp) @ r_sb
    moving_closed_site = (moving_closed_w - p_tcp) @ r_sb

    fixed_inner_x = float(fixed_site[fixed_site[:, 2] > gripper_cfg.fixed_pad_cutoff_m, 0].min())
    moving_open_inner_x = float(moving_open_site[moving_open_site[:, 2] > gripper_cfg.moving_pad_cutoff_m, 0].max())
    moving_closed_inner_x = float(moving_closed_site[moving_closed_site[:, 2] > gripper_cfg.moving_pad_cutoff_m, 0].max())
    p_pick_b = geom.gripper.pick_pinch_point_b(env_cfg.cube_side_m)

    assert moving_closed_inner_x > moving_open_inner_x + 0.020
    assert moving_open_inner_x < float(p_pick_b[0]) < fixed_inner_x + 1e-4
    assert float(p_pick_b[0]) < 0.0


def test_fixed_jaw_clearance_responds_to_x_site_not_y_site() -> None:
    """Moving the gripper along `+X_site` increases fixed-jaw clearance to a held cube; `Y_site` is parallel."""
    env_cfg = PhysicalEnvironmentConfig()
    gripper_cfg = GripperConfig()
    p_tcp, r_sb, fixed_w, _, geom = _eval_top_down_jaw_state(env_cfg, gripper_cfg, gripper_cfg.open_deg)

    side_m = env_cfg.cube_side_m
    cube_center = p_tcp + r_sb @ geom.gripper.held_pinch_point_b(side_m)
    half = np.full(3, side_m / 2.0, dtype=float)
    fixed_site = (fixed_w - p_tcp) @ r_sb
    fixed_pinch_w = fixed_w[np.abs(fixed_site[:, 2]) < 0.015]

    base = _box_point_cloud_clearance_m(fixed_pinch_w, cube_center, r_sb, half)
    step_m = 0.003
    plus_x = _box_point_cloud_clearance_m(fixed_pinch_w + r_sb[:, 0] * step_m, cube_center, r_sb, half)
    minus_x = _box_point_cloud_clearance_m(fixed_pinch_w - r_sb[:, 0] * step_m, cube_center, r_sb, half)
    plus_y = _box_point_cloud_clearance_m(fixed_pinch_w + r_sb[:, 1] * step_m, cube_center, r_sb, half)

    assert base == pytest.approx(gripper_cfg.pinch_clearance_m, abs=5e-4)
    assert plus_x > base + 0.5 * step_m
    assert minus_x < base - 0.5 * step_m
    assert abs(plus_y - base) < 5e-4


def test_wiring_shares_one_robot_geometry_across_planner_safety_and_converter() -> None:
    """`app/wiring.py` injects one `RobotGeometry` into planner/safety and keeps `PhysicalEnvironmentConfig` CAD-free."""
    env_cfg = PhysicalEnvironmentConfig()
    assert not hasattr(env_cfg, "pan_axis_xy_world_m")
    assert not hasattr(env_cfg, "pan_axis_xy_base_m")

    custom_gripper = GripperConfig(pinch_clearance_m=0.006)
    planner = build_physical_planner(env_cfg, calibration_path=None, gripper_cfg=custom_gripper)
    assert isinstance(planner.safety, SafetyMonitor)
    assert planner.geometry is planner.safety.geometry
    assert planner.geometry.gripper.pinch_clearance_m == pytest.approx(0.006)

    handle = build_task_runner("pick_place", mode="sim", seed=0, env_cfg=env_cfg, gripper_cfg=custom_gripper)
    try:
        assert isinstance(handle.ctx.planner.safety, SafetyMonitor)
        assert handle.ctx.planner.geometry is handle.ctx.planner.safety.geometry
        mount_world = handle.ctx.converter.to_world(FramePose(FrameId.ROBOT_MOUNT, Pose.identity())).pose.position
        np.testing.assert_allclose(mount_world, handle.ctx.planner.geometry.robot_mount_pos_m, atol=1e-9)
    finally:
        handle.close()


def test_safety_monitor_held_jaw_offset_shifts_obstacle_clearance_margin() -> None:
    """Shifting `held_jaw_offset_m` along `+X_site` changes `SafetyMonitor.clearance_margin` accordingly."""
    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    safety_cfg = env_cfg.safety_config(manipulation=True)
    geom_default = RobotGeometry.from_model(model, sim_cfg, gripper=GripperFrameSpec(pinch_clearance_m=0.004))
    geom_offset = RobotGeometry.from_model(
        model, sim_cfg, gripper=GripperFrameSpec(pinch_clearance_m=0.004, held_jaw_offset_m=0.002)
    )
    safety_default = SafetyMonitor.from_model(model, sim_cfg, safety_cfg, geometry=geom_default)
    safety_offset = SafetyMonitor.from_model(model, sim_cfg, safety_cfg, geometry=geom_offset)

    q = np.deg2rad(sim_cfg.initial_deg)
    q[5] = math.radians(GripperConfig().close_deg)
    data = mujoco.MjData(model)
    ids = ModelIndices.from_model(model, sim_cfg)
    data.qpos[ids.qpos_adr] = q
    mujoco.mj_kinematics(model, data)
    p_tcp = data.site_xpos[ids.tcp_site].copy()
    r_sb = data.site_xmat[ids.tcp_site].reshape(3, 3).copy()
    held_center = p_tcp + r_sb @ geom_default.gripper.held_pinch_point_b(env_cfg.cube_side_m)
    half = np.full(3, env_cfg.cube_side_m / 2.0, dtype=float)
    # Place a small probe obstacle distally (+Z_site) and slightly -X_site from the held cube
    # so the held cube (not the jaw link) is strictly the closest body to the obstacle.
    obs_half = np.full(3, 0.004, dtype=float)
    obs_center = held_center + r_sb[:, 2] * (half[2] + obs_half[2] + 0.001) - r_sb[:, 0] * (half[0] + obs_half[0] + 0.002)
    scene = CollisionScene(
        static_obstacles=(ObstacleBox("obs", obs_center, obs_half, yaw_rad=0.0),),
        held_object=HeldObjectSpec("cube_0", half),
    )
    safety_default.set_collision_scene(scene)
    safety_offset.set_collision_scene(scene)
    # Moving held cube by +2 mm along +X_site strictly increases separation from the -X_site probe obstacle.
    assert safety_offset.clearance_margin(q) > safety_default.clearance_margin(q) + 0.0010


def test_gym_envs_share_robot_geometry_with_planner_and_safety() -> None:
    """`SO101PickPlaceRealEnv` and `SO101StackRealEnv` inject one `RobotGeometry` into planner and safety."""
    env_cfg = PhysicalEnvironmentConfig()
    custom_gripper = GripperConfig(pinch_clearance_m=0.006)

    pp_env = SO101PickPlaceRealEnv(env_cfg=env_cfg, gripper_cfg=custom_gripper)
    try:
        assert pp_env._geom is pp_env._planner.geometry
        assert pp_env._geom is pp_env._safety.geometry
        assert pp_env._geom.gripper.pinch_clearance_m == pytest.approx(0.006)
    finally:
        pp_env.close()

    stack_env = SO101StackRealEnv(env_cfg=env_cfg, gripper_cfg=custom_gripper)
    try:
        assert stack_env.geometry is stack_env._planner.geometry
        assert stack_env.geometry is stack_env._safety.geometry
        assert stack_env.geometry.gripper.pinch_clearance_m == pytest.approx(0.006)
    finally:
        stack_env.close()


def test_four_wrist_roll_branches_place_symmetrically_in_mujoco() -> None:
    """All 4 `wrist_roll` branches (`0, +90, 180, -90 deg`) land symmetrically in closed-loop MuJoCo physics."""
    env_cfg = PhysicalEnvironmentConfig()
    z0 = env_cfg.cube_rest_z_world_m
    start_world = np.array([0.02, -0.04, z0], dtype=float)
    dest_world = np.array([0.02, 0.04, z0], dtype=float)
    final_xys: list[np.ndarray] = []

    for offset in SYMMETRIC_BRANCH_OFFSETS_RAD:
        placed = _run_branch_pick_place(env_cfg, start_world, dest_world, offset)
        xy_err_m = float(np.linalg.norm(placed[:2] - dest_world[:2]))
        assert xy_err_m < 0.010, f"Branch {math.degrees(offset):.0f} deg landed {xy_err_m * 1000:.2f} mm off target"
        assert abs(float(placed[2]) - z0) < env_cfg.cube_side_m * 0.2
        final_xys.append(placed[:2])

    pts = np.vstack(final_xys)
    pairwise_max_m = float(max(np.linalg.norm(a - b) for a in pts for b in pts))
    assert pairwise_max_m < 0.008, f"4-branch placement dispersion too large: {pairwise_max_m * 1000:.2f} mm"


def test_world_model_collision_scene_invariant_to_robot_mount_shift() -> None:
    """Shifting `world_from_mount` leaves `FrameConverter` + `WorldModel.to_collision_scene()` world poses invariant."""
    side_m = 0.0254
    world_poses = {
        "cube_0": FramePose(FrameId.WORLD, Pose.euler_z(0.35, [0.02, -0.04, 0.495])),
        "cube_1": FramePose(FrameId.WORLD, Pose.euler_z(-0.70, [0.02, -0.04, 0.495 + side_m])),
        "cube_2": FramePose(FrameId.WORLD, Pose.euler_z(1.10, [0.05, 0.06, 0.495])),
    }
    direct_dets = tuple(
        DetectedObject(cid, fp, side_m, "sim", 1.0, stack_level=1 if cid == "cube_1" else 0)
        for cid, fp in world_poses.items()
    )
    ref_scene = (
        WorldModel()
        .with_observation(SceneObservation(direct_dets, {}, FramePose(FrameId.WORLD, Pose.identity()), (0, 6), 0.0))
        .mark_picked("cube_2")
        .to_collision_scene()
    )
    ref_by_id = {box.object_id: box for box in ref_scene.static_obstacles}

    mount_shifts = (
        Pose.of(np.eye(3), [-0.20, 0.0, 0.4775]),
        Pose.of(np.eye(3), [0.45, -0.35, 1.25]),
        Pose.of(np.eye(3), [-1.10, 0.80, -0.25]),
        Pose.euler_z(0.65, [0.15, -0.22, 0.90]),
    )
    for world_from_mount in mount_shifts:
        converter = FrameConverter(world_from_mount)
        mount_dets = tuple(
            DetectedObject(cid, converter.to_mount(fp), side_m, "sim", 1.0, stack_level=1 if cid == "cube_1" else 0)
            for cid, fp in world_poses.items()
        )
        obs = SceneObservation(mount_dets, {}, FramePose(FrameId.ROBOT_MOUNT, Pose.identity()), (0, 6), 0.0)
        scene = WorldModel().with_observation(obs, converter=converter).mark_picked("cube_2").to_collision_scene()
        assert scene.held_object is not None and scene.held_object.object_id == "cube_2"
        assert len(scene.static_obstacles) == len(ref_scene.static_obstacles)
        for box in scene.static_obstacles:
            ref = ref_by_id[box.object_id]
            np.testing.assert_allclose(box.center_world_m, ref.center_world_m, atol=1e-9)
            np.testing.assert_allclose(box.half_extents_m, ref.half_extents_m, atol=1e-9)
            yaw_diff = abs((box.yaw_rad - ref.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi)
            assert yaw_diff < 1e-9
