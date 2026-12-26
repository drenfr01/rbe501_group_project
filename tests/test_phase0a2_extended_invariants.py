"""Phase 0A-2 extended MuJoCo physics and geometry invariant test suite."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, replace

import mujoco
import numpy as np
import pytest

from rbe_501_so101.app.wiring import build_physical_planner
from rbe_501_so101.backends.sim.grasp_model import (
    FIXED_PAD_GEOM,
    MOVING_PAD_GEOM,
    build_multi_cube_grasp_model,
)
from rbe_501_so101.backends.sim.scene_backend import MujocoSceneBackend
from rbe_501_so101.calibration.camera import CameraCalibrationRepository
from rbe_501_so101.config import (
    DEFAULT_PHYSICAL_SETUP_FILE,
    GripperConfig,
    PhysicalEnvironmentConfig,
    PinchIKConfig,
    SimConfig,
    resolve_project_path,
)
from rbe_501_so101.core.calibration_models import load_physical_setup_file
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.types import CollisionScene, HeldObjectSpec, JointLimits, ObjectSpec, ObstacleBox
from rbe_501_so101.kinematics.geometry import GripperFrameSpec, RobotGeometry
from rbe_501_so101.kinematics.gravity import GravityTorqueModel
from rbe_501_so101.kinematics.model_indices import (
    ModelIndices,
    apply_table_z_to_spec,
    descendant_body_ids,
    load_sim_model,
)
from rbe_501_so101.kinematics.oracle_jaw_ik import JawIKConfig, JawIKSolver
from rbe_501_so101.kinematics.pinch_ik import PinchIKSolver
from rbe_501_so101.planning.planner import SYMMETRIC_BRANCH_OFFSETS_RAD, PhysicalTrajectoryPlanner
from rbe_501_so101.safety.monitor import SafetyMonitor

_OBB_OVERESTIMATE_TOL_M = 0.005
_OBSTACLE_HALF_EXTENTS_M = np.array([0.015, 0.015, 0.015], dtype=float)
_OBSTACLE_YAW_RAD = 0.35
_CUBE_MASS_KG = 0.015
_LIFT_HEIGHT_M = 0.030
_SWEEP_MIN_X_M = 0.0015
_SWEEP_EXTRA_X_M = 0.003
_SWEEP_LATERAL_TOL_M = 0.0025
_SWEEP_BRANCH_SPREAD_M = 0.0015
_PAD_FACE_TOL_M = 0.0005
_FD_EPS_RAD = 1e-6
_JACOBIAN_ATOL = 1e-5
_GRAVITY_TORQUE_ATOL = 1e-9
_HOLD_DURATION_S = 1.0
_MIN_SAG_REDUCTION = 0.80
_STACK_RADII_M = (0.16, 0.20, 0.24)
_STACK_AZIMUTHS_DEG = (-30.0, 0.0, 30.0)
_STACK_IK_ERR_TOL_M = 1e-3
_ROUND_TRIP_ATOL_M = 1e-6
_REALISTIC_DISTORTION = np.array([-0.18, 0.06, -0.002, 0.001, -0.02], dtype=float)


@dataclass(frozen=True)
class _EnvBundle:
    """Shared shifted-table MuJoCo model, indices, geometry, and planner for fast tests."""

    env_cfg: PhysicalEnvironmentConfig
    gripper_cfg: GripperConfig
    sim_cfg: SimConfig
    model: mujoco.MjModel
    ids: ModelIndices
    geometry: RobotGeometry
    planner: PhysicalTrajectoryPlanner
    q_init: np.ndarray


@pytest.fixture(scope="module")
def env_bundle() -> _EnvBundle:
    """Build one shifted-table robot model, geometry, and planner shared across module tests."""
    env_cfg = PhysicalEnvironmentConfig()
    gripper_cfg = GripperConfig()
    sim_cfg = env_cfg.sim_config()
    planner = build_physical_planner(env_cfg, calibration_path=None, gripper_cfg=gripper_cfg)
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    return _EnvBundle(
        env_cfg=env_cfg,
        gripper_cfg=gripper_cfg,
        sim_cfg=sim_cfg,
        model=model,
        ids=ids,
        geometry=planner.geometry,
        planner=planner,
        q_init=np.deg2rad(sim_cfg.initial_deg),
    )


def _stack_level_z(env_cfg: PhysicalEnvironmentConfig, level: int) -> float:
    """Center world Z (m) of a cube resting at stack `level` (0, 1, 2)."""
    return env_cfg.table_z_world_m + (level + 0.5) * env_cfg.cube_side_m


def _build_collision_gt_model(
    bundle: _EnvBundle,
    obs_half: np.ndarray,
    *,
    with_held: bool,
) -> mujoco.MjModel:
    """Compile a ground-truth MuJoCo model with a mocap obstacle box and optional held cube."""
    spec = mujoco.MjSpec.from_file(str(bundle.sim_cfg.model_path))
    if bundle.sim_cfg.table_z_world_m is not None:
        apply_table_z_to_spec(spec, bundle.sim_cfg.table_top_geom, bundle.sim_cfg.table_z_world_m)
    _disable_legacy_cube(spec)
    obs_body = spec.worldbody.add_body(name="test_obs_body", mocap=True, pos=[0.0, 0.0, 1.0])
    obs_body.add_geom(
        name="test_obstacle", type=mujoco.mjtGeom.mjGEOM_BOX, size=obs_half.tolist(), contype=1, conaffinity=1
    )
    if with_held:
        _attach_held_cube_geom(spec, bundle)
    return spec.compile()


def _disable_legacy_cube(spec: mujoco.MjSpec) -> None:
    """Disable collisions on the template XML cube so only test obstacles participate."""
    try:
        spec.geom("cube_geom").contype = 0
        spec.geom("cube_geom").conaffinity = 0
    except Exception:
        return


def _attach_held_cube_geom(spec: mujoco.MjSpec, bundle: _EnvBundle) -> None:
    """Attach a box geom to `gripper_link` matching `SafetyMonitor._held_object_obb()`."""
    tcp_site = spec.site(bundle.sim_cfg.tcp_site)
    r_site = np.zeros(9, dtype=float)
    mujoco.mju_quat2Mat(r_site, np.asarray(tcp_site.quat, dtype=float))
    pinch_b = bundle.geometry.gripper.held_pinch_point_b(bundle.env_cfg.cube_side_m)
    held_pos = np.asarray(tcp_site.pos, dtype=float) + r_site.reshape(3, 3) @ pinch_b
    half = bundle.env_cfg.cube_side_m / 2.0
    spec.body("gripper_link").add_geom(
        name="held_cube_gt",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[half, half, half],
        pos=held_pos.tolist(),
        quat=list(tcp_site.quat),
        contype=1,
        conaffinity=1,
    )


def _monitored_geom_ids(model: mujoco.MjModel, sim_cfg: SimConfig, root_body: str) -> set[int]:
    """Return collidable geom IDs on `root_body` and its descendants (matching `SafetyMonitor`)."""
    bodies = descendant_body_ids(model, root_body)
    table_gid = model.geom(sim_cfg.table_top_geom).id
    return {
        g
        for g in range(model.ngeom)
        if int(model.geom_bodyid[g]) in bodies
        and bool(
            (model.geom_contype[g] & model.geom_conaffinity[table_gid])
            or (model.geom_contype[table_gid] & model.geom_conaffinity[g])
        )
    }


def _eval_gt_obstacle_contact(
    gt_model: mujoco.MjModel,
    sim_cfg: SimConfig,
    root_body: str,
    q: np.ndarray,
    obs: ObstacleBox,
) -> tuple[bool, float]:
    """Evaluate MuJoCo contact flag and minimum `mj_geomDistance` between arm/held geoms and `obs`."""
    gt_ids = ModelIndices.from_model(gt_model, sim_cfg)
    data = mujoco.MjData(gt_model)
    data.qpos[gt_ids.qpos_adr] = q
    mocap_id = int(gt_model.body_mocapid[gt_model.body("test_obs_body").id])
    data.mocap_pos[mocap_id] = obs.center_world_m
    data.mocap_quat[mocap_id] = [math.cos(obs.yaw_rad / 2.0), 0.0, 0.0, math.sin(obs.yaw_rad / 2.0)]
    mujoco.mj_kinematics(gt_model, data)
    mujoco.mj_collision(gt_model, data)
    obs_gid = gt_model.geom("test_obstacle").id
    monitored = _monitored_geom_ids(gt_model, sim_cfg, root_body)
    contact = any(
        (c.geom1 == obs_gid and c.geom2 in monitored) or (c.geom2 == obs_gid and c.geom1 in monitored)
        for c in data.contact[: data.ncon]
    )
    min_dist = min(mujoco.mj_geomDistance(gt_model, data, g, obs_gid, 1.0, None) for g in monitored)
    return contact, float(min_dist)


def _anchor_for_probe(bundle: _EnvBundle, q: np.ndarray, body_name: str | None) -> np.ndarray:
    """Return world position of `body_name` or the held cube center at configuration `q`."""
    data = mujoco.MjData(bundle.model)
    data.qpos[bundle.ids.qpos_adr] = q
    mujoco.mj_kinematics(bundle.model, data)
    if body_name is not None:
        return data.xpos[bundle.model.body(body_name).id].copy()
    r_sb = data.site_xmat[bundle.ids.tcp_site].reshape(3, 3)
    pinch_b = bundle.geometry.gripper.held_pinch_point_b(bundle.env_cfg.cube_side_m)
    return data.site_xpos[bundle.ids.tcp_site] + r_sb @ pinch_b


def _step_to_arm_target(backend: MujocoSceneBackend, q_ff: np.ndarray, n_arm: int, gripper_rad: float) -> None:
    """Command one arm gravity-FF target and gripper angle, then advance one control step."""
    backend.apply_delta(q_ff[:n_arm] - backend.command[:n_arm])
    backend.set_gripper_rad(gripper_rad)
    backend.step()


def _run_closed_loop_branch_grasp(
    bundle: _EnvBundle,
    backend: MujocoSceneBackend,
    cube_world: np.ndarray,
    cube_yaw: float,
    branch_offset: float,
) -> tuple[bool, float, np.ndarray]:
    """Close jaws on a resting cube, lift 30 mm, and return `(grasped, dz_cube, cube_in_site)`."""
    open_rad = math.radians(bundle.gripper_cfg.open_deg)
    close_rad = math.radians(bundle.gripper_cfg.close_deg)
    plan = bundle.planner.plan_pick(
        cube_world, cube_yaw, bundle.q_init, object_id="cube_0",
        open_rad=open_rad, grasp_rad=close_rad, lift_height_m=_LIFT_HEIGHT_M, branch_offset_rad=branch_offset,
    )
    q_grasp = plan.descend.waypoints_q[-1]
    backend.reset(np.random.default_rng(0))
    backend.sync_to_pose(q_grasp)
    backend.apply_delta(bundle.planner.apply_gravity_ff(q_grasp)[: bundle.ids.n_arm] - backend.command[: bundle.ids.n_arm])
    backend.place_object(cube_world, cube_yaw, _CUBE_MASS_KG, object_id="cube_0")
    for _ in range(10):
        backend.step()
    for _ in range(35):
        backend.set_gripper_rad(close_rad, max_step_rad=0.05)
        backend.step()
    for q_wp in plan.lift.waypoints_q:
        _step_to_arm_target(backend, bundle.planner.apply_gravity_ff(q_wp), bundle.ids.n_arm, close_rad)
    for _ in range(15):
        backend.step()
    gs = backend.grasp_state("cube_0")
    r_sb = backend.data.site_xmat[backend.ids.tcp_site].reshape(3, 3)
    return gs.grasped, float(gs.obj.p_s[2] - cube_world[2]), r_sb.T @ (gs.obj.p_s - backend.data.site_xpos[backend.ids.tcp_site])


def _compiled_hull_points_in_site(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tcp_site_id: int,
    geom_name: str,
) -> np.ndarray:
    """Transform vertices of compiled mesh geom `geom_name` into `{gripper_site}`."""
    geom_id = model.geom(geom_name).id
    assert model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH
    mesh_id = int(model.geom_dataid[geom_id])
    start = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    verts = model.mesh_vert[start : start + count]
    world_pts = data.geom_xpos[geom_id] + verts @ data.geom_xmat[geom_id].reshape(3, 3).T
    r_sb = data.site_xmat[tcp_site_id].reshape(3, 3)
    return (world_pts - data.site_xpos[tcp_site_id]) @ r_sb


def _so3_log(rot: np.ndarray) -> np.ndarray:
    """Axis-angle logarithm vector of an SO(3) rotation matrix."""
    cos_theta = float(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0))
    theta = math.acos(cos_theta)
    vee = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]], dtype=float)
    if theta < 1e-7:
        return 0.5 * vee
    return (theta / (2.0 * math.sin(theta))) * vee


def _finite_difference_pinch_jacobian(solver: PinchIKSolver, q: np.ndarray, n_arm: int) -> np.ndarray:
    """Central finite-difference 6 x n_arm `[omega_s; v_pinch]` Jacobian at configuration `q`."""
    fd = np.zeros((6, n_arm), dtype=float)
    for j in range(n_arm):
        dq = np.zeros_like(q)
        dq[j] = _FD_EPS_RAD
        p_plus = solver.forward(q + dq)
        _, r_plus = solver.tcp_pose(q + dq)
        p_minus = solver.forward(q - dq)
        _, r_minus = solver.tcp_pose(q - dq)
        fd[0:3, j] = _so3_log(r_plus @ r_minus.T) / (2.0 * _FD_EPS_RAD)
        fd[3:6, j] = (p_plus - p_minus) / (2.0 * _FD_EPS_RAD)
    return fd


def _simulate_hold_tcp_z(
    model: mujoco.MjModel,
    ids: ModelIndices,
    q_start: np.ndarray,
    q_cmd: np.ndarray,
    duration_s: float,
) -> float:
    """Hold `q_cmd` for `duration_s` from rest at `q_start` and return final TCP world Z (m)."""
    data = mujoco.MjData(model)
    data.qpos[ids.qpos_adr] = q_start
    data.qvel[:] = 0.0
    data.ctrl[ids.actuator_ids] = q_cmd
    steps = int(round(duration_s / model.opt.timestep))
    for _ in range(steps):
        mujoco.mj_step(model, data)
    mujoco.mj_kinematics(model, data)
    return float(data.site_xpos[ids.tcp_site, 2])


def _solve_best_stack_pose(
    solver: JawIKSolver,
    limits: JointLimits,
    target_xyz: np.ndarray,
    azimuth_rad: float,
    q_init: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Solve top-down `JawIKSolver` over all 4 branches, picking largest joint-limit margin."""
    best: tuple[float, np.ndarray, float, float] | None = None
    for offset in SYMMETRIC_BRANCH_OFFSETS_RAD:
        solver.desired_axis = np.array([math.cos(azimuth_rad + offset), math.sin(azimuth_rad + offset), 0.0])
        res = solver.solve(target_xyz, q_init, top_down=True)
        if not res.converged():
            continue
        q_arm = res.q[: len(limits.lower)]
        margin = float(min((q_arm - limits.lower).min(), (limits.upper - q_arm).min()))
        if best is None or margin > best[0]:
            best = (margin, res.q.copy(), res.error_m, res.tilt_rad)
    assert best is not None, f"Top-down JawIK failed for all branches at {target_xyz.round(4)}"
    return best[1], best[2], best[3]


def _support_contacts_in_stack_scene(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ids: ModelIndices,
    q_open: np.ndarray,
    target_xy: np.ndarray,
    env_cfg: PhysicalEnvironmentConfig,
    level: int,
) -> list[tuple[str, str]]:
    """Place lower tower cubes `0..level-1` under `target_xy` and report robot-to-support contacts."""
    data.qpos[ids.qpos_adr] = q_open
    support_geoms: set[int] = set()
    non_robot_bodies = {"world", "table_frame", "cube", "cube_0", "cube_1", "cube_2", "reach_target"}
    robot_geoms = {g for g in range(model.ngeom) if model.body(int(model.geom_bodyid[g])).name not in non_robot_bodies}
    for idx in range(3):
        bid = model.body(f"cube_{idx}").id
        jadr = int(model.jnt_qposadr[int(model.body_jntadr[bid])])
        if idx < level:
            data.qpos[jadr : jadr + 3] = [target_xy[0], target_xy[1], _stack_level_z(env_cfg, idx)]
            support_geoms.add(model.geom(f"cube_{idx}_geom").id)
        else:
            data.qpos[jadr : jadr + 3] = [0.0, 0.0, -2.0 - idx]
        data.qpos[jadr + 3 : jadr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    return [
        (model.geom(c.geom1).name, model.geom(c.geom2).name)
        for c in data.contact[: data.ncon]
        if (c.geom1 in support_geoms and c.geom2 in robot_geoms)
        or (c.geom2 in support_geoms and c.geom1 in robot_geoms)
    ]


def _look_at_camera_pose(cam_pos_world: np.ndarray, target_world: np.ndarray) -> Pose:
    """Build OpenCV-convention `world_from_camera` `Pose` (`+Z` optical axis, `+Y` down)."""
    z_axis = target_world - cam_pos_world
    z_axis /= float(np.linalg.norm(z_axis))
    x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0], dtype=float))
    x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(z_axis, x_axis)
    return Pose.of(np.column_stack([x_axis, y_axis, z_axis]), cam_pos_world)


def _sweep_obstacle_scenario(
    bundle: _EnvBundle,
    safety: SafetyMonitor,
    gt_model: mujoco.MjModel,
    q: np.ndarray,
    *,
    with_held: bool,
    body_name: str | None,
    sweep_dir: np.ndarray,
) -> tuple[int, int]:
    """Sweep an `ObstacleBox` along `sweep_dir`, checking contact conservatism and OBB separation."""
    anchor = _anchor_for_probe(bundle, q, body_name)
    held_half = np.full(3, bundle.env_cfg.cube_side_m / 2.0, dtype=float)
    held_spec = HeldObjectSpec("cube_0", held_half) if with_held else None
    root_body = bundle.env_cfg.safety_config(manipulation=True).clearance_root_body
    n_colliding, n_separated = 0, 0
    for dist_m in (0.0, 0.025, 0.055, 0.085):
        obs = ObstacleBox("obs", anchor + sweep_dir * dist_m, _OBSTACLE_HALF_EXTENTS_M, yaw_rad=_OBSTACLE_YAW_RAD)
        contact, true_dist = _eval_gt_obstacle_contact(gt_model, bundle.sim_cfg, root_body, q, obs)
        safety.set_collision_scene(CollisionScene(static_obstacles=(obs,), held_object=held_spec))
        if contact:
            n_colliding += 1
            assert safety.clearance_margin(q) <= 0.0
        else:
            n_separated += 1
            assert safety.obstacle_clearance_m(q) - true_dist <= _OBB_OVERESTIMATE_TOL_M
    return n_colliding, n_separated


def test_safety_monitor_obb_clearance_is_conservative_against_mujoco_contacts(env_bundle: _EnvBundle) -> None:
    """`SafetyMonitor` OBBs never miss MuJoCo contacts and never overestimate separation beyond 5 mm."""
    safety_cfg = replace(env_bundle.env_cfg.safety_config(manipulation=True), obstacle_clearance_m=0.0, table_clearance_m=0.0)
    safety = SafetyMonitor(env_bundle.model, env_bundle.ids, env_bundle.sim_cfg, safety_cfg, geometry=env_bundle.geometry)
    m_no_held = _build_collision_gt_model(env_bundle, _OBSTACLE_HALF_EXTENTS_M, with_held=False)
    m_held = _build_collision_gt_model(env_bundle, _OBSTACLE_HALF_EXTENTS_M, with_held=True)
    pan_xy = env_bundle.geometry.pan_axis_xy_world_m
    close_rad = math.radians(env_bundle.gripper_cfg.close_deg)
    q_l1 = env_bundle.planner.solve_cartesian_q(
        np.array([pan_xy[0] + 0.19, 0.0, _stack_level_z(env_bundle.env_cfg, 1)]),
        np.array([0.0, 1.0, 0.0]), env_bundle.q_init, close_rad,
    )
    q_l2 = env_bundle.planner.solve_cartesian_q(
        np.array([pan_xy[0] + 0.21, 0.04, _stack_level_z(env_bundle.env_cfg, 2)]),
        np.array([0.0, 1.0, 0.0]), env_bundle.q_init, close_rad,
    )
    scenarios = (
        (m_no_held, q_l1, False, "lower_arm_link", np.array([0.0, 1.0, 0.0])),
        (m_no_held, q_l1, False, "wrist_link", np.array([1.0, 0.0, 0.0])),
        (m_held, q_l1, True, None, np.array([1.0, 0.0, 0.0])),
        (m_held, q_l2, True, None, np.array([0.0, 0.0, -1.0])),
    )
    totals = [
        _sweep_obstacle_scenario(env_bundle, safety, m, q, with_held=wh, body_name=bn, sweep_dir=sd)
        for m, q, wh, bn, sd in scenarios
    ]
    assert sum(c for c, _ in totals) >= 4 and sum(s for _, s in totals) >= 4


def test_closed_loop_grasp_sweeps_cube_along_plus_x_site_symmetrically(env_bundle: _EnvBundle) -> None:
    """Closing the moving jaw sweeps a resting cube along `+X_site` identically across all 4 branches."""
    cube_spec = ObjectSpec("cube_0", side_m=env_bundle.env_cfg.cube_side_m, mass_kg=_CUBE_MASS_KG)
    backend = MujocoSceneBackend(env_bundle.sim_cfg, env_bundle.gripper_cfg, object_specs=(cube_spec,))
    pan_xy = env_bundle.geometry.pan_axis_xy_world_m
    cube_world = np.array([pan_xy[0] + 0.19, 0.0, env_bundle.env_cfg.cube_rest_z_world_m], dtype=float)
    pick_b = env_bundle.geometry.gripper.pick_pinch_point_b(env_bundle.env_cfg.cube_side_m)
    max_dx_m = env_bundle.gripper_cfg.pinch_clearance_m + _SWEEP_EXTRA_X_M
    deltas_x: list[float] = []
    try:
        for offset in SYMMETRIC_BRANCH_OFFSETS_RAD:
            grasped, dz_cube, cube_site = _run_closed_loop_branch_grasp(
                env_bundle, backend, cube_world, math.pi / 4.0, offset
            )
            delta = cube_site - pick_b
            assert grasped and dz_cube > 0.020
            assert _SWEEP_MIN_X_M < float(delta[0]) < max_dx_m
            assert abs(float(delta[1])) < _SWEEP_LATERAL_TOL_M
            assert abs(float(delta[2])) < _SWEEP_LATERAL_TOL_M
            deltas_x.append(float(delta[0]))
    finally:
        backend.close()
    assert max(deltas_x) - min(deltas_x) < _SWEEP_BRANCH_SPREAD_M


def test_compiled_grasp_hulls_match_pad_site_and_bracket_cube_size(env_bundle: _EnvBundle) -> None:
    """Compiled `fixed_pad`/`moving_pad` hulls align with `fixed_jaw_pad_site` and bracket the cube."""
    specs = (ObjectSpec("cube_0", side_m=env_bundle.env_cfg.cube_side_m, mass_kg=_CUBE_MASS_KG),)
    model = build_multi_cube_grasp_model(env_bundle.sim_cfg, env_bundle.gripper_cfg, specs)
    ids = ModelIndices.from_model(model, env_bundle.sim_cfg)
    data = mujoco.MjData(model)
    gaps: dict[str, float] = {}
    for label, jaw_deg in (("open", env_bundle.gripper_cfg.open_deg), ("close", env_bundle.gripper_cfg.close_deg)):
        q = env_bundle.q_init.copy()
        q[ids.n_arm] = math.radians(jaw_deg)
        data.qpos[ids.qpos_adr] = q
        mujoco.mj_kinematics(model, data)
        fixed_site = _compiled_hull_points_in_site(model, data, ids.tcp_site, FIXED_PAD_GEOM)
        moving_site = _compiled_hull_points_in_site(model, data, ids.tcp_site, MOVING_PAD_GEOM)
        fixed_inner_x = float(fixed_site[:, 0].min())
        moving_inner_x = float(moving_site[:, 0].max())
        assert fixed_inner_x == pytest.approx(0.0, abs=_PAD_FACE_TOL_M)
        gaps[label] = fixed_inner_x - moving_inner_x
    min_open_gap = env_bundle.env_cfg.cube_side_m + 2.0 * env_bundle.gripper_cfg.pinch_clearance_m
    assert gaps["open"] > min_open_gap
    assert gaps["close"] < env_bundle.env_cfg.cube_side_m


def test_pinch_ik_jacobian_matches_finite_differences(env_bundle: _EnvBundle) -> None:
    """Analytical `PinchIKSolver._jacobian()` matches central finite differences for default & shifted specs."""
    poses = (
        env_bundle.q_init,
        np.array([0.35, -0.45, 0.75, 0.85, -0.60, 0.50], dtype=float),
        np.array([-0.50, 0.25, -0.35, 1.05, 1.15, 0.20], dtype=float),
    )
    frame_specs = (
        GripperFrameSpec(pinch_clearance_m=env_bundle.gripper_cfg.pinch_clearance_m),
        GripperFrameSpec(
            pinch_clearance_m=env_bundle.gripper_cfg.pinch_clearance_m,
            held_jaw_offset_m=0.0025,
            pad_pos_in_tcp_m=np.array([-0.004, 0.003, 0.005], dtype=float),
            pad_rot_in_tcp=np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float),
        ),
    )
    for gspec in frame_specs:
        p_b = gspec.held_pinch_point_b(env_bundle.env_cfg.cube_side_m)
        solver = PinchIKSolver(env_bundle.model, env_bundle.ids, PinchIKConfig(), p_b)
        for q in poses:
            solver.forward(q)
            jac_analytic = solver._jacobian()
            jac_fd = _finite_difference_pinch_jacobian(solver, q, env_bundle.ids.n_arm)
            np.testing.assert_allclose(jac_analytic[3:6], jac_fd[3:6], atol=_JACOBIAN_ATOL)
            np.testing.assert_allclose(jac_analytic[0:3], jac_fd[0:3], atol=_JACOBIAN_ATOL)


def test_gravity_ff_matches_mujoco_qfrc_bias_and_reduces_static_sag(env_bundle: _EnvBundle) -> None:
    """`GravityTorqueModel.torque` matches `qfrc_bias`, and `apply_gravity_ff` cuts static Z sag >= 80%."""
    gravity = GravityTorqueModel(env_bundle.model, env_bundle.ids)
    pan_xy = env_bundle.geometry.pan_axis_xy_world_m
    close_rad = math.radians(env_bundle.gripper_cfg.close_deg)
    data = mujoco.MjData(env_bundle.model)
    for level in (0, 1, 2):
        goal = np.array([pan_xy[0] + 0.22, 0.0, _stack_level_z(env_bundle.env_cfg, level)], dtype=float)
        q = env_bundle.planner.solve_cartesian_q(goal, np.array([0.0, 1.0, 0.0]), env_bundle.q_init, close_rad)
        data.qpos[env_bundle.ids.qpos_adr] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(env_bundle.model, data)
        np.testing.assert_allclose(
            gravity.torque(q), data.qfrc_bias[env_bundle.ids.arm_dof_adr], atol=_GRAVITY_TORQUE_ATOL
        )
        z_ref = float(data.site_xpos[env_bundle.ids.tcp_site, 2])
        sag_uncomp = abs(z_ref - _simulate_hold_tcp_z(env_bundle.model, env_bundle.ids, q, q, _HOLD_DURATION_S))
        q_ff = env_bundle.planner.apply_gravity_ff(q)
        sag_ff = abs(z_ref - _simulate_hold_tcp_z(env_bundle.model, env_bundle.ids, q, q_ff, _HOLD_DURATION_S))
        assert sag_uncomp > 0.001
        assert 1.0 - (sag_ff / sag_uncomp) >= _MIN_SAG_REDUCTION


def test_three_cube_stack_levels_reachable_without_support_collision(env_bundle: _EnvBundle) -> None:
    """Levels 0/1/2 are top-down reachable inside `JointLimits` with zero open-jaw support collision."""
    specs = tuple(
        ObjectSpec(f"cube_{i}", side_m=env_bundle.env_cfg.cube_side_m, mass_kg=_CUBE_MASS_KG) for i in range(3)
    )
    model = build_multi_cube_grasp_model(env_bundle.sim_cfg, env_bundle.gripper_cfg, specs)
    ids = ModelIndices.from_model(model, env_bundle.sim_cfg)
    data = mujoco.MjData(model)
    arm_range = model.jnt_range[ids.arm_joint_ids]
    limits = JointLimits(lower=arm_range[:, 0].copy(), upper=arm_range[:, 1].copy())
    jaw_cfg = JawIKConfig(planar_axis=True)
    p_b = env_bundle.geometry.gripper.pick_pinch_point_b(env_bundle.env_cfg.cube_side_m)
    solver = JawIKSolver(model, ids, PinchIKConfig(), p_b, lambda: 0.0, jaw_cfg, joint_limits=limits)
    pan_xy = env_bundle.geometry.pan_axis_xy_world_m
    open_rad = math.radians(env_bundle.gripper_cfg.open_deg)

    for level, radius, az_deg in itertools.product((0, 1, 2), _STACK_RADII_M, _STACK_AZIMUTHS_DEG):
        az = math.radians(az_deg)
        target = np.array(
            [pan_xy[0] + radius * math.cos(az), pan_xy[1] + radius * math.sin(az), _stack_level_z(env_bundle.env_cfg, level)]
        )
        q_sol, err_m, tilt_rad = _solve_best_stack_pose(solver, limits, target, az, env_bundle.q_init)
        assert err_m < _STACK_IK_ERR_TOL_M and tilt_rad <= jaw_cfg.maximum_tilt_rad
        assert np.all(q_sol[: ids.n_arm] > limits.lower) and np.all(q_sol[: ids.n_arm] < limits.upper)
        if level >= 1:
            q_sol[ids.n_arm] = open_rad
            hits = _support_contacts_in_stack_scene(model, data, ids, q_sol, target[:2], env_bundle.env_cfg, level)
            assert hits == [], f"L{level} r={radius} az={az_deg} hit support: {hits}"


def test_camera_projection_and_ray_plane_round_trip_with_distortion(env_bundle: _EnvBundle) -> None:
    """`CameraProjection.project_world` -> `cv2.undistortPoints` -> `intersect_plane` round-trips to 1e-6 m."""
    cv2 = pytest.importorskip("cv2")
    from rbe_501_so101.perception.overlay import CameraProjection
    from rbe_501_so101.perception.planar import intersect_plane

    setup_path = resolve_project_path(DEFAULT_PHYSICAL_SETUP_FILE)
    setup = load_physical_setup_file(setup_path)
    raw_setup = json.loads(setup_path.read_text(encoding="utf-8"))
    intrinsics = CameraCalibrationRepository(setup.calibration_file).load()
    cam_pos = np.asarray(setup.robot_mount_pos_m, dtype=float) + np.asarray(
        raw_setup["approximate_camera_position_in_robot_base_m"], dtype=float
    )
    workspace_center = np.array([0.02, 0.0, env_bundle.env_cfg.table_z_world_m], dtype=float)
    world_from_camera = _look_at_camera_pose(cam_pos, workspace_center)
    xy_samples = ((-0.05, -0.06), (0.02, 0.0), (0.08, 0.06), (-0.03, 0.07), (0.07, -0.05))

    for dist_coeffs in (intrinsics.dist_coeffs, _REALISTIC_DISTORTION):
        proj = CameraProjection(world_from_camera, intrinsics.camera_matrix, dist_coeffs)
        for level in (0, 1, 2):
            plane_z = _stack_level_z(env_bundle.env_cfg, level)
            pts_world = np.array([[x, y, plane_z] for x, y in xy_samples], dtype=float)
            pixels, valid = proj.project_world(pts_world)
            assert np.all(valid)
            assert np.all((pixels[:, 0] >= 0.0) & (pixels[:, 0] < intrinsics.width))
            assert np.all((pixels[:, 1] >= 0.0) & (pixels[:, 1] < intrinsics.height))
            undistorted = cv2.undistortPoints(
                pixels.reshape(-1, 1, 2), intrinsics.camera_matrix, dist_coeffs
            ).reshape(-1, 2)
            rays_world = np.column_stack([undistorted, np.ones(len(pts_world))]) @ world_from_camera.matrix[:3, :3].T
            recovered = intersect_plane(world_from_camera.position, rays_world, plane_z)
            np.testing.assert_allclose(recovered, pts_world, atol=_ROUND_TRIP_ATOL_M)
