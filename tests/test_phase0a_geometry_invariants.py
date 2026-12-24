"""Phase 0A MuJoCo physics and geometry invariant test suite (TDD)."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from rbe_501_so101.config import (
    SIM_PAN_AXIS_XY,
    SIM_ROBOT_MOUNT_POS_M,
    GripperConfig,
    PhysicalEnvironmentConfig,
    PinchIKConfig,
    SimConfig,
)
from rbe_501_so101.kinematics.geometry import GripperFrameSpec, RobotGeometry
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.kinematics.pinch_ik import PinchIKSolver


def _mesh_vertices_in_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    mesh_name: str,
) -> np.ndarray:
    """Return all world-frame vertices `(N, 3)` of the geom using `mesh_name`."""
    mesh_id = model.mesh(mesh_name).id
    geom_id = next(g for g in range(model.ngeom) if int(model.geom_dataid[g]) == mesh_id)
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


def test_robot_geometry_matches_mjcf_and_legacy_constants() -> None:
    """`RobotGeometry.from_model` matches MJCF CAD & legacy constants on nominal and shifted-table models."""
    nominal_cfg = SimConfig()
    nominal_model = load_sim_model(nominal_cfg)
    nominal_geom = RobotGeometry.from_model(nominal_model, nominal_cfg)

    env_cfg = PhysicalEnvironmentConfig()
    shifted_cfg = env_cfg.sim_config()
    shifted_model = load_sim_model(shifted_cfg)
    shifted_geom = RobotGeometry.from_model(shifted_model, shifted_cfg)

    # Robot-intrinsic CAD geometry matches legacy constants within 1e-5 m and is invariant to table shift.
    for geom in (nominal_geom, shifted_geom):
        np.testing.assert_allclose(geom.robot_mount_pos_m, np.asarray(SIM_ROBOT_MOUNT_POS_M), atol=1e-5)
        np.testing.assert_allclose(geom.pan_axis_xy_world_m, np.asarray(SIM_PAN_AXIS_XY), atol=1e-5)
        assert not geom.robot_mount_pos_m.flags.writeable
        assert not geom.pan_axis_xy_world_m.flags.writeable

    np.testing.assert_allclose(nominal_geom.robot_mount_pos_m, shifted_geom.robot_mount_pos_m, atol=1e-9)
    np.testing.assert_allclose(nominal_geom.pan_axis_xy_world_m, shifted_geom.pan_axis_xy_world_m, atol=1e-9)

    # Shifted desk calibration affects table_top geom only, never robot CAD geometry.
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
    np.testing.assert_allclose(
        offset_spec.held_pinch_point_b(side_m),
        expected_pick + np.array([0.002, 0.0, 0.0]),
        atol=1e-12,
    )
    with pytest.raises(ValueError):
        GripperFrameSpec(pinch_clearance_m=-0.001)
    with pytest.raises(ValueError):
        spec.pick_pinch_point_b(0.0)


def test_gripper_jaw_closing_axis_verified_against_mujoco_meshes() -> None:
    """Verify against real SO-101 STL meshes at a top-down IK pose that jaw closes along `+X_site`."""
    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    gripper_cfg = GripperConfig()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    geom = RobotGeometry.from_model(
        model,
        sim_cfg,
        gripper=GripperFrameSpec(pinch_clearance_m=gripper_cfg.pinch_clearance_m),
    )

    side_m = env_cfg.cube_side_m
    p_pick_b = geom.gripper.pick_pinch_point_b(side_m)
    p_held_b = geom.gripper.held_pinch_point_b(side_m)

    solver = PinchIKSolver(model, ids, PinchIKConfig(), p_pick_b)
    q_init = np.deg2rad(sim_cfg.initial_deg)
    goal = np.array([geom.pan_axis_xy_world_m[0] + 0.19, 0.0, env_cfg.cube_rest_z_world_m + 0.03], dtype=float)
    ik_res = solver.solve(goal, q_init, top_down=True)
    assert ik_res.converged(), f"Top-down IK failed: err={ik_res.error_m:.4f}, tilt={ik_res.tilt_rad:.4f}"

    data = mujoco.MjData(model)
    site_id = ids.tcp_site

    def _eval_at_gripper_deg(deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q = ik_res.q.copy()
        q[ids.n_arm] = math.radians(deg)
        data.qpos[ids.qpos_adr] = q
        mujoco.mj_kinematics(model, data)
        p_tcp = data.site_xpos[site_id].copy()
        r_sb = data.site_xmat[site_id].reshape(3, 3).copy()
        fixed_w = _mesh_vertices_in_world(model, data, gripper_cfg.fixed_jaw_mesh)
        moving_w = _mesh_vertices_in_world(model, data, gripper_cfg.moving_jaw_mesh)
        return p_tcp, r_sb, fixed_w, moving_w

    # 1. Moving jaw opens along -X_site and closes toward +X_site.
    p_tcp_open, r_sb, fixed_open_w, moving_open_w = _eval_at_gripper_deg(gripper_cfg.open_deg)
    _, _, _, moving_closed_w = _eval_at_gripper_deg(gripper_cfg.close_deg)
    fixed_open_site = (fixed_open_w - p_tcp_open) @ r_sb
    moving_open_site = (moving_open_w - p_tcp_open) @ r_sb
    moving_closed_site = (moving_closed_w - p_tcp_open) @ r_sb

    fixed_distal = fixed_open_site[fixed_open_site[:, 2] > gripper_cfg.fixed_pad_cutoff_m]
    moving_open_distal = moving_open_site[moving_open_site[:, 2] > gripper_cfg.moving_pad_cutoff_m]
    moving_closed_distal = moving_closed_site[moving_closed_site[:, 2] > gripper_cfg.moving_pad_cutoff_m]

    fixed_inner_x = float(fixed_distal[:, 0].min())
    moving_open_inner_x = float(moving_open_distal[:, 0].max())
    moving_closed_inner_x = float(moving_closed_distal[:, 0].max())

    # Moving jaw moves strictly in +X_site when closing from open_deg to close_deg.
    assert moving_closed_inner_x > moving_open_inner_x + 0.020
    # Open pick_pinch_point_b lies strictly between the moving jaw and fixed jaw pads on the -X_site side.
    assert moving_open_inner_x < float(p_pick_b[0]) < fixed_inner_x + 1e-4
    assert float(p_pick_b[0]) < 0.0

    # 2. Translating the gripper along +X_site strictly increases fixed-jaw clearance to a held cube,
    #    whereas translating along Y_site stays parallel to the flat pad face.
    cube_center_world = p_tcp_open + r_sb @ p_held_b
    half = np.full(3, side_m / 2.0, dtype=float)
    fixed_pinch_world = fixed_open_w[np.abs(fixed_open_site[:, 2]) < 0.015]

    base_clearance = _box_point_cloud_clearance_m(fixed_pinch_world, cube_center_world, r_sb, half)
    step_m = 0.003
    x_shift_world = r_sb[:, 0] * step_m
    y_shift_world = r_sb[:, 1] * step_m

    clearance_plus_x = _box_point_cloud_clearance_m(fixed_pinch_world + x_shift_world, cube_center_world, r_sb, half)
    clearance_minus_x = _box_point_cloud_clearance_m(fixed_pinch_world - x_shift_world, cube_center_world, r_sb, half)
    clearance_plus_y = _box_point_cloud_clearance_m(fixed_pinch_world + y_shift_world, cube_center_world, r_sb, half)

    assert base_clearance == pytest.approx(gripper_cfg.pinch_clearance_m, abs=5e-4)
    assert clearance_plus_x > base_clearance + 0.5 * step_m
    assert clearance_minus_x < base_clearance - 0.5 * step_m
    assert abs(clearance_plus_y - base_clearance) < 5e-4


def test_consumers_read_robot_geometry_from_mjcf_without_hardcoded_approximations() -> None:
    """Planner, SafetyMonitor, StackingEnv, and cube_cv consume authoritative `RobotGeometry`."""
    from rbe_501_so101.app.wiring import build_physical_planner
    from rbe_501_so101.core.types import CollisionScene, HeldObjectSpec
    from rbe_501_so101.perception import cube_cv
    from rbe_501_so101.safety.monitor import SafetyMonitor
    from rbe_501_so101.tasks.stacking.env import SO101StackRealEnv

    env_cfg = PhysicalEnvironmentConfig()
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    expected_geom = RobotGeometry.from_model(model, sim_cfg)

    planner = build_physical_planner(env_cfg, calibration_path=None)
    np.testing.assert_allclose(planner.geometry.pan_axis_xy_world_m, expected_geom.pan_axis_xy_world_m, atol=1e-9)

    offset_geom = RobotGeometry.from_model(
        model,
        sim_cfg,
        gripper=GripperFrameSpec(pinch_clearance_m=0.004, held_jaw_offset_m=0.002),
    )
    safety_default = SafetyMonitor.from_model(model, sim_cfg, env_cfg.safety_config(manipulation=True))
    safety_offset = SafetyMonitor.from_model(
        model, sim_cfg, env_cfg.safety_config(manipulation=True), geometry=offset_geom
    )
    half = np.full(3, env_cfg.cube_side_m / 2.0, dtype=float)
    scene = CollisionScene(held_object=HeldObjectSpec("cube_0", half))
    safety_default.set_collision_scene(scene)
    safety_offset.set_collision_scene(scene)
    q = np.deg2rad(sim_cfg.initial_deg)
    safety_default.geom_clearance_m(q)
    safety_offset.geom_clearance_m(q)
    obb_default = safety_default._held_object_obb()
    obb_offset = safety_offset._held_object_obb()
    assert obb_default is not None and obb_offset is not None
    c_default, rot, _ = obb_default
    c_offset, _, _ = obb_offset
    np.testing.assert_allclose(c_offset - c_default, rot[:, 0] * 0.002, atol=1e-9)

    env = SO101StackRealEnv(env_cfg=env_cfg)
    try:
        np.testing.assert_allclose(env.geometry.pan_axis_xy_world_m, expected_geom.pan_axis_xy_world_m, atol=1e-7)
    finally:
        env.close()

    assert not hasattr(cube_cv, "SIM_PAN_AXIS_XY")


def test_four_wrist_roll_branches_place_symmetrically_in_mujoco() -> None:
    """All 4 `wrist_roll` branches (`0, +90, 180, -90 deg`) land symmetrically in closed-loop MuJoCo physics."""
    from rbe_501_so101.app.wiring import build_task_runner
    from rbe_501_so101.core.geometry import Pose
    from rbe_501_so101.perception.sim_observer import SimSceneObserver
    from rbe_501_so101.planning.planner import SYMMETRIC_BRANCH_OFFSETS_RAD
    from rbe_501_so101.tasks.skills.kit import SkillKit

    env_cfg = PhysicalEnvironmentConfig()
    side_m = env_cfg.cube_side_m
    z0 = env_cfg.cube_rest_z_world_m
    # Cube at 45 deg yaw places all 4 symmetric wrist_roll branches (-135, -45, +45, +135 deg)
    # well inside the physical [-157, +163] deg wrist_roll joint limits.
    start_world = np.array([0.02, -0.04, z0], dtype=float)
    dest_world = np.array([0.02, 0.04, z0], dtype=float)
    final_xys: list[np.ndarray] = []

    for offset in SYMMETRIC_BRANCH_OFFSETS_RAD:
        handle = build_task_runner("pick_place", mode="sim", seed=0, env_cfg=env_cfg)
        try:
            ctx = handle.ctx
            assert isinstance(ctx.observer, SimSceneObserver)
            ctx.observer.sim_world.place_objects({"cube_0": (start_world, math.pi / 4.0, 0.015)})
            for _ in range(5):
                ctx.observer.sim_world.step()
            skills = SkillKit.default()
            skills.park.run(ctx)
            obs = skills.observe.run(ctx, required_objects=("cube_0",)).observation
            cube = obs.object("cube_0")
            cube_world = ctx.converter.to_world(cube.pose).pose
            q_start = ctx.last_state.qpos if ctx.last_state is not None else ctx.backend.step().qpos
            pick_plan = ctx.planner.plan_pick(
                cube_world.position,
                cube_world.yaw,
                q_start,
                object_id="cube_0",
                open_rad=ctx.config.open_rad,
                grasp_rad=ctx.config.grasp_rad,
                branch_offset_rad=offset,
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
            placed_world = ctx.converter.to_world(after.object("cube_0").pose).pose
            xy_err_m = float(np.linalg.norm(placed_world.position[:2] - dest_world[:2]))
            assert xy_err_m < 0.010, f"Branch {math.degrees(offset):.0f} deg landed {xy_err_m * 1000:.2f} mm off target"
            assert abs(float(placed_world.position[2]) - z0) < side_m * 0.2
            final_xys.append(placed_world.position[:2].copy())
        finally:
            handle.close()

    pts = np.vstack(final_xys)
    pairwise_max_m = float(max(np.linalg.norm(a - b) for a in pts for b in pts))
    # A flipped sign or Y-vs-X axis bug would displace opposite branches by ~2 * |pinch_x| (~33 mm).
    assert pairwise_max_m < 0.008, f"4-branch placement dispersion too large: {pairwise_max_m * 1000:.2f} mm"


def test_world_model_collision_scene_invariant_to_robot_mount_shift() -> None:
    """Shifting `world_from_mount` leaves `FrameConverter` + `WorldModel.to_collision_scene()` world poses invariant."""
    from rbe_501_so101.core.geometry import FrameConverter, FrameId, FramePose, Pose
    from rbe_501_so101.core.types import DetectedObject, SceneObservation, WorldModel

    side_m = 0.0254
    world_poses = {
        "cube_0": FramePose(FrameId.WORLD, Pose.euler_z(0.35, [0.02, -0.04, 0.495])),
        "cube_1": FramePose(FrameId.WORLD, Pose.euler_z(-0.70, [0.02, -0.04, 0.495 + side_m])),
        "cube_2": FramePose(FrameId.WORLD, Pose.euler_z(1.10, [0.05, 0.06, 0.495])),
    }
    world_direct = WorldModel().with_observation(
        SceneObservation(
            objects=(
                DetectedObject("cube_0", world_poses["cube_0"], side_m, "sim", 1.0, stack_level=0),
                DetectedObject("cube_1", world_poses["cube_1"], side_m, "sim", 1.0, stack_level=1),
                DetectedObject("cube_2", world_poses["cube_2"], side_m, "sim", 1.0, stack_level=0),
            ),
            zones={},
            base_from_camera=FramePose(FrameId.WORLD, Pose.identity()),
            anchor_ids=(0, 6),
            timestamp_s=0.0,
        )
    ).mark_picked("cube_2")
    ref_scene = world_direct.to_collision_scene()
    ref_by_id = {box.object_id: box for box in ref_scene.static_obstacles}

    mount_shifts = (
        Pose.of(np.eye(3), [-0.20, 0.0, 0.4775]),
        Pose.of(np.eye(3), [0.45, -0.35, 1.25]),
        Pose.of(np.eye(3), [-1.10, 0.80, -0.25]),
        Pose.euler_z(0.65, [0.15, -0.22, 0.90]),
    )
    for world_from_mount in mount_shifts:
        converter = FrameConverter(world_from_mount)
        mount_dets = (
            DetectedObject("cube_0", converter.to_mount(world_poses["cube_0"]), side_m, "sim", 1.0, stack_level=0),
            DetectedObject("cube_1", converter.to_mount(world_poses["cube_1"]), side_m, "sim", 1.0, stack_level=1),
            DetectedObject("cube_2", converter.to_mount(world_poses["cube_2"]), side_m, "sim", 1.0, stack_level=0),
        )
        obs = SceneObservation(
            objects=mount_dets,
            zones={},
            base_from_camera=FramePose(FrameId.ROBOT_MOUNT, Pose.identity()),
            anchor_ids=(0, 6),
            timestamp_s=0.0,
        )
        world = WorldModel().with_observation(obs).mark_picked("cube_2")
        scene = world.to_collision_scene(converter=converter)
        assert scene.held_object is not None and scene.held_object.object_id == "cube_2"
        assert len(scene.static_obstacles) == len(ref_scene.static_obstacles)
        for box in scene.static_obstacles:
            ref = ref_by_id[box.object_id]
            np.testing.assert_allclose(box.center_world_m, ref.center_world_m, atol=1e-9)
            np.testing.assert_allclose(box.half_extents_m, ref.half_extents_m, atol=1e-9)
            yaw_diff = abs((box.yaw_rad - ref.yaw_rad + math.pi) % (2.0 * math.pi) - math.pi)
            assert yaw_diff < 1e-9


