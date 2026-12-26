"""Pre-planned cylindrical trajectories with wrist_roll branch selection, time-scaling, and clearance checks."""

from __future__ import annotations

import json
import math
from typing import Self

import mujoco
import numpy as np

from rbe_501_so101.config import (
    DEFAULT_CALIBRATION_FILE,
    GripperConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    PinchIKConfig,
    resolve_project_path,
)
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.protocols import CollisionScenePort, SafetyChecker, TimeScaler
from rbe_501_so101.core.types import (
    CollisionScene,
    JointLimits,
    PickPlan,
    PlacePlan,
    PlannedPickPlace,
    PlannedSegment,
    PlanningError,
    SafetyAbort,
    TransferPlan,
)
from rbe_501_so101.kinematics.geometry import GripperFrameSpec, RobotGeometry
from rbe_501_so101.kinematics.gravity import GravityTorqueModel, compensate
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.kinematics.oracle_jaw_ik import JawIKConfig, JawIKSolver, nearest_face_axis
from rbe_501_so101.planning.paths import (
    base_to_world_rest,
    cylindrical_arc_points,
    linear_points,
    polar_around_pan,
    validate_workspace_point,
)
from rbe_501_so101.planning.time_scaling import make_time_scaler, resample_joint_trajectory

WRIST_ROLL_INDEX = 4
SYMMETRIC_BRANCH_OFFSETS_RAD: tuple[float, ...] = (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0)


class PhysicalTrajectoryPlanner:
    """Pre-plans, time-scales, and safety-checks physical SO-101 trajectories before motion."""

    def __init__(
        self,
        model: mujoco.MjModel,
        ids: ModelIndices,
        safety: SafetyChecker,
        env_cfg: PhysicalEnvironmentConfig,
        cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
        kp: np.ndarray | None = None,
        joint_limits: JointLimits | None = None,
        scaler: TimeScaler | None = None,
        geometry: RobotGeometry | None = None,
    ) -> None:
        self._model = model
        self._ids = ids
        self._safety = safety
        self._env_cfg = env_cfg
        self._cfg = cfg
        self._scaler = scaler or make_time_scaler(cfg.time_scaling)
        self._gravity = GravityTorqueModel(model, ids)
        self._kp = np.asarray(kp, dtype=float) if kp is not None else self._gravity.actuator_kp()
        sim_cfg = env_cfg.sim_config()
        self._geom = geometry or RobotGeometry.from_model(
            model,
            sim_cfg,
            gripper=GripperFrameSpec(
                site_name=sim_cfg.tcp_site,
                pinch_clearance_m=GripperConfig().pinch_clearance_m,
                held_jaw_offset_m=cfg.feedforward_grasp.held_jaw_offset_m,
            ),
        )
        self._p_b = self._geom.gripper.pick_pinch_point_b(env_cfg.cube_side_m)
        self._p_b_held = self._geom.gripper.held_pinch_point_b(env_cfg.cube_side_m)
        self._pick_solver = JawIKSolver(
            model,
            ids,
            PinchIKConfig(),
            self._p_b,
            lambda: 0.0,
            JawIKConfig(planar_axis=True),
            joint_limits=joint_limits,
        )
        self._held_solver = JawIKSolver(
            model,
            ids,
            PinchIKConfig(),
            self._p_b_held,
            lambda: 0.0,
            JawIKConfig(planar_axis=True),
            joint_limits=joint_limits,
        )
        self._solver = self._pick_solver
        self._pan_axis_xy = self._geom.pan_axis_xy_world_m

    @classmethod
    def from_environment(
        cls,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
        calibration_path: str | None = DEFAULT_CALIBRATION_FILE,
        joint_limits: JointLimits | None = None,
        scaler: TimeScaler | None = None,
        safety: SafetyChecker | None = None,
        geometry: RobotGeometry | None = None,
        model: mujoco.MjModel | None = None,
        ids: ModelIndices | None = None,
    ) -> Self:
        """Build planner on a shifted-table MuJoCo model using an injected `SafetyChecker`."""
        if safety is None:
            raise ValueError(
                "safety (`SafetyChecker`) must be injected; use `rbe_501_so101.app.wiring.build_physical_planner` "
                "for default SafetyMonitor wiring."
            )
        sim_cfg = env_cfg.sim_config()
        resolved_model = load_sim_model(sim_cfg) if model is None else model
        resolved_ids = ModelIndices.from_model(resolved_model, sim_cfg) if ids is None else ids
        default_kp = GravityTorqueModel(resolved_model, resolved_ids).actuator_kp()
        kp = _load_calibrated_kp(calibration_path, sim_cfg.arm_joints, default_kp)
        return cls(
            resolved_model,
            resolved_ids,
            safety,
            env_cfg,
            cfg,
            kp=kp,
            joint_limits=joint_limits,
            scaler=scaler,
            geometry=geometry,
        )

    @property
    def geometry(self) -> RobotGeometry:
        """Authoritative robot-intrinsic CAD geometry queried from `MjModel`."""
        return self._geom

    @property
    def safety(self) -> SafetyChecker:
        """Injected geometric safety checker used by this planner."""
        return self._safety

    def _active_solver(self, *, held: bool) -> JawIKSolver:
        """Select open-jaw (`held=False`) or closed-jaw (`held=True`) IK/FK solver view."""
        return self._held_solver if held else self._pick_solver

    def pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray:
        """World-frame pinch-point XYZ (m) for joint configuration `q` (`held=True` uses closed-jaw frame)."""
        return self._active_solver(held=held).forward(q)

    def tcp_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World-frame `(position_m, rotation_3x3)` of the gripper TCP site."""
        return self._solver.tcp_pose(q)

    def apply_gravity_ff(self, q_ref: np.ndarray, *, scale: float = 1.0) -> np.ndarray:
        """Add bounded static gravity feedforward (`scale * torque / kp`) to the 5 arm joints."""
        s = float(scale)
        if not math.isfinite(s) or not (0.0 <= s <= 1.0):
            raise ValueError(f"gravity FF scale must be in [0, 1], got {scale}")
        out = np.asarray(q_ref, dtype=float).copy()
        if s == 0.0:
            return out
        out[: self._ids.n_arm] = compensate(
            out[: self._ids.n_arm],
            self._gravity.torque(out) * s,
            self._kp,
            self._solver.arm_range,
            self._cfg.gravity_correction_limit_rad,
        )
        return out

    def solve_guarded_waypoint(
        self,
        xyz: np.ndarray,
        q_seed: np.ndarray,
        jaw_axis: np.ndarray,
        gripper_rad: float,
        *,
        held: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Solve one top-down oriented waypoint and verify shifted-table clearance."""
        solver = self._active_solver(held=held)
        solver.desired_axis = np.asarray(jaw_axis, dtype=float)
        result = solver.solve(xyz, q_seed, top_down=True)
        if not result.converged():
            raise PlanningError(f"IK failed at {xyz.round(4)} (err={result.error_m * 1000:.2f} mm)")
        q = result.q.copy()
        q[self._ids.n_arm] = float(gripper_rad)
        clearance = self._verify_clearance(q)
        return q, clearance

    def solve_cartesian_q(
        self,
        xyz_world: np.ndarray,
        jaw_axis_world: np.ndarray,
        q_seed: np.ndarray,
        gripper_rad: float,
        *,
        held: bool = False,
    ) -> np.ndarray:
        """Solve one top-down Cartesian pinch target with jaw-axis alignment."""
        q, _ = self.solve_guarded_waypoint(
            np.asarray(xyz_world, dtype=float),
            np.asarray(q_seed, dtype=float),
            np.asarray(jaw_axis_world, dtype=float),
            float(gripper_rad),
            held=held,
        )
        return q

    def plan_hover(self, cube_base: Pose, q_start: np.ndarray, open_rad: float) -> PlannedSegment:
        """Plan and verify a single safe `+hover_height_m` pose directly above the cube (Rung A)."""
        cube_world = base_to_world_rest(cube_base, self._env_cfg)
        return self.plan_hover_world(cube_world, cube_base.yaw, q_start, open_rad)

    def plan_hover_world(
        self,
        target_world_m: np.ndarray,
        yaw_rad: float,
        q_start: np.ndarray,
        open_rad: float,
        *,
        hover_clearance_m: float | None = None,
    ) -> PlannedSegment:
        """Plan and verify a safe hover pose above any 3D world point (tabletop or elevated stack)."""
        target = np.asarray(target_world_m, dtype=float)
        validate_workspace_point(target, self._pan_axis_xy, self._cfg, label="hover")
        dz = self._cfg.hover_height_m if hover_clearance_m is None else float(hover_clearance_m)
        hover_xyz = target + np.array([0.0, 0.0, dz], dtype=float)
        errors: list[str] = []
        for offset in SYMMETRIC_BRANCH_OFFSETS_RAD:
            try:
                axis = _select_initial_axis(self._solver, hover_xyz, q_start, yaw_rad, offset)
                q_hover, clearance = self.solve_guarded_waypoint(hover_xyz, q_start, axis, open_rad)
                return PlannedSegment("hover_cube", (q_hover,), (hover_xyz,), clearance)
            except PlanningError as exc:
                errors.append(f"offset={math.degrees(offset):.0f}deg: {exc}")
        raise PlanningError("All hover branches failed: " + "; ".join(errors))

    def plan_pick(
        self,
        cube_world_m: np.ndarray,
        cube_yaw_rad: float,
        q_start: np.ndarray,
        *,
        object_id: str = "cube_0",
        open_rad: float,
        grasp_rad: float,
        lift_height_m: float | None = None,
        branch_offset_rad: float | None = None,
        placement_hint: np.ndarray | None = None,
    ) -> PickPlan:
        """Plan and verify hover -> descend -> lift for picking an object at an arbitrary 3D world pose."""
        del placement_hint
        cube_world = np.asarray(cube_world_m, dtype=float)
        validate_workspace_point(cube_world, self._pan_axis_xy, self._cfg, label="pickup")
        offsets = (branch_offset_rad,) if branch_offset_rad is not None else SYMMETRIC_BRANCH_OFFSETS_RAD
        candidates: list[tuple[float, PickPlan]] = []
        errors: list[str] = []
        prev_scene = self._temporarily_exempt(object_id)
        try:
            for offset in offsets:
                try:
                    plan = self._build_pick_branch(
                        cube_world, cube_yaw_rad, offset, q_start, object_id, open_rad, grasp_rad, lift_height_m
                    )
                    margin = self._wrist_roll_margin_segments((plan.hover, plan.descend, plan.lift))
                    candidates.append((margin, plan))
                except PlanningError as exc:
                    errors.append(f"offset={math.degrees(offset):.0f}deg: {exc}")
        finally:
            self._restore_scene(prev_scene)
        if not candidates:
            raise PlanningError("All pick branches failed: " + "; ".join(errors))
        return max(candidates, key=lambda pair: pair[0])[1]

    def plan_place(
        self,
        start_world_m: np.ndarray,
        start_axis: np.ndarray,
        target_world_m: np.ndarray,
        q_start: np.ndarray,
        *,
        grasp_rad: float,
        open_rad: float,
        carry_z_world_m: float | None = None,
        retreat_clearance_m: float | None = None,
        target_yaw_rad: float | None = None,
        support_id: str | None = None,
    ) -> PlacePlan:
        """Plan and verify obstacle-aware carry -> lower -> retreat to an arbitrary 3D target pose."""
        start = np.asarray(start_world_m, dtype=float)
        target = np.asarray(target_world_m, dtype=float)
        validate_workspace_point(target, self._pan_axis_xy, self._cfg, label="destination")
        c = self._cfg
        carry_z = (
            float(carry_z_world_m)
            if carry_z_world_m is not None
            else max(float(start[2]), float(target[2]) + c.lift_height_m)
        )
        retreat_dz = c.retreat_height_m if retreat_clearance_m is None else float(retreat_clearance_m)
        carry_end_xyz = np.array([target[0], target[1], carry_z], dtype=float)
        guard_top_xyz = target + np.array([0.0, 0.0, c.guard_window_m], dtype=float)
        floor_xyz = target + np.array([0.0, 0.0, c.lower_floor_margin_m], dtype=float)

        carry_seg, axis_dest = self._solve_carry_elevated(
            start, carry_end_xyz, q_start, start_axis, grasp_rad, target_yaw_rad=target_yaw_rad
        )
        prev_scene = self._temporarily_exempt(support_id)
        try:
            lower_app = self._solve_linear(
                "lower_approach", carry_end_xyz, guard_top_xyz, carry_seg.waypoints_q[-1], axis_dest, grasp_rad, held=True
            )
            lower_full = self._solve_linear(
                "lower", carry_end_xyz, floor_xyz, carry_seg.waypoints_q[-1], axis_dest, grasp_rad, held=True
            )
            q_target_held, _ = self.solve_guarded_waypoint(
                target, lower_app.waypoints_q[-1], axis_dest, grasp_rad, held=True
            )
            retreat_start = self.pinch_forward(q_target_held, held=False)
            retreat_end = retreat_start + np.array([0.0, 0.0, retreat_dz], dtype=float)
            retreat_seg = self._solve_linear(
                "retreat", retreat_start, retreat_end, q_target_held, axis_dest, open_rad, held=False
            )
        finally:
            self._restore_scene(prev_scene)
        min_clr = min(s.min_clearance_m for s in (carry_seg, lower_app, lower_full, retreat_seg))
        return PlacePlan(
            target_world_m=target,
            target_yaw_rad=target_yaw_rad,
            carry_z_world_m=carry_z,
            min_clearance_m=min_clr,
            carry=carry_seg,
            lower_approach=lower_app,
            lower_full=lower_full,
            retreat=retreat_seg,
            jaw_axis_dest=axis_dest,
        )

    def plan_transfer(
        self,
        cube_pose_world: Pose,
        target_pose_world: Pose,
        q_start: np.ndarray,
        *,
        object_id: str = "cube_0",
        open_rad: float,
        grasp_rad: float,
        carry_z_world_m: float | None = None,
        target_yaw_rad: float | None = None,
        support_id: str | None = None,
    ) -> TransferPlan:
        """Jointly evaluate all 4 symmetric `wrist_roll` branches across `pick + carry + place`."""
        cube_world = cube_pose_world.position.copy()
        target_world = target_pose_world.position.copy()
        validate_workspace_point(cube_world, self._pan_axis_xy, self._cfg, label="pickup")
        validate_workspace_point(target_world, self._pan_axis_xy, self._cfg, label="destination")
        carry_z = (
            float(carry_z_world_m)
            if carry_z_world_m is not None
            else max(float(cube_world[2]), float(target_world[2])) + self._cfg.lift_height_m
        )
        candidates: list[tuple[float, TransferPlan]] = []
        errors: list[str] = []
        prev_scene = self._temporarily_exempt(object_id)
        try:
            for offset in SYMMETRIC_BRANCH_OFFSETS_RAD:
                try:
                    pick_plan = self._build_pick_branch(
                        cube_world, cube_pose_world.yaw, offset, q_start, object_id, open_rad, grasp_rad, None
                    )
                    place_plan = self.plan_place(
                        pick_plan.lift.waypoints_xyz[-1],
                        pick_plan.jaw_axis_world,
                        target_world,
                        pick_plan.lift.waypoints_q[-1],
                        grasp_rad=grasp_rad,
                        open_rad=open_rad,
                        carry_z_world_m=carry_z,
                        target_yaw_rad=target_yaw_rad,
                        support_id=support_id,
                    )
                    segs = {
                        "hover": pick_plan.hover,
                        "descend": pick_plan.descend,
                        "lift": pick_plan.lift,
                        "carry": place_plan.carry,
                        "lower_approach": place_plan.lower_approach,
                        "lower_full": place_plan.lower_full,
                        "retreat": place_plan.retreat,
                    }
                    min_clr = min(pick_plan.min_clearance_m, place_plan.min_clearance_m)
                    margin = self._wrist_roll_margin_segments(tuple(segs.values()))
                    transfer = TransferPlan(
                        object_id=object_id,
                        cube_world_m=cube_world,
                        target_world_m=target_world,
                        wrist_roll_branch_offset_rad=offset,
                        min_clearance_m=min_clr,
                        segments=segs,
                        pick=pick_plan,
                        place=place_plan,
                    )
                    candidates.append((margin, transfer))
                except PlanningError as exc:
                    errors.append(f"offset={math.degrees(offset):.0f}deg: {exc}")
        finally:
            self._restore_scene(prev_scene)
        if not candidates:
            raise PlanningError("All transfer wrist_roll branches failed: " + "; ".join(errors))
        return max(candidates, key=lambda pair: pair[0])[1]

    def _build_pick_branch(
        self,
        cube_world: np.ndarray,
        cube_yaw: float,
        branch_offset: float,
        q_start: np.ndarray,
        object_id: str,
        open_rad: float,
        grasp_rad: float,
        lift_height_m: float | None,
    ) -> PickPlan:
        """Build hover -> descend -> lift for one `wrist_roll` branch (exempting target object during grasp)."""
        c = self._cfg
        lift_dz = c.lift_height_m if lift_height_m is None else float(lift_height_m)
        hover_xyz = cube_world + np.array([0.0, 0.0, c.hover_height_m], dtype=float)
        grasp_xyz = cube_world + np.array([0.0, 0.0, c.grasp_z_offset_m], dtype=float)
        prev_scene = self._temporarily_exempt(object_id)
        try:
            axis_pick = _select_initial_axis(self._solver, hover_xyz, q_start, cube_yaw, branch_offset)
            q_hover, clr_h = self.solve_guarded_waypoint(hover_xyz, q_start, axis_pick, open_rad, held=False)
            hover_seg = PlannedSegment("hover_cube", (q_hover,), (hover_xyz,), clr_h)
            descend_seg = self._solve_linear("descend", hover_xyz, grasp_xyz, q_hover, axis_pick, open_rad, held=False)
            q_grasp = descend_seg.waypoints_q[-1]
            lift_start_xyz = self.pinch_forward(q_grasp, held=True)
            lift_end_xyz = lift_start_xyz + np.array([0.0, 0.0, lift_dz], dtype=float)
            lift_seg = self._solve_linear("lift", lift_start_xyz, lift_end_xyz, q_grasp, axis_pick, grasp_rad, held=True)
        finally:
            self._restore_scene(prev_scene)
        min_clr = min(hover_seg.min_clearance_m, descend_seg.min_clearance_m, lift_seg.min_clearance_m)
        return PickPlan(
            object_id=object_id,
            cube_world_m=cube_world.copy(),
            cube_yaw_rad=float(cube_yaw),
            wrist_roll_branch_offset_rad=float(branch_offset),
            min_clearance_m=min_clr,
            hover=hover_seg,
            descend=descend_seg,
            lift=lift_seg,
            jaw_axis_world=axis_pick.copy(),
        )

    def _solve_carry_elevated(
        self,
        start_xyz: np.ndarray,
        end_xyz: np.ndarray,
        q_seed: np.ndarray,
        start_axis: np.ndarray,
        gripper_rad: float,
        *,
        target_yaw_rad: float | None = None,
    ) -> tuple[PlannedSegment, np.ndarray]:
        """Optional vertical climb to `end_xyz[2]` followed by yaw-aligned cylindrical carry arc."""
        climb_pts: list[np.ndarray] = []
        arc_start = start_xyz.copy()
        if end_xyz[2] > start_xyz[2] + 1e-4:
            arc_start = np.array([start_xyz[0], start_xyz[1], end_xyz[2]], dtype=float)
            climb_pts = list(linear_points(start_xyz, arc_start, self._cfg.cartesian_step_m))[:-1]
        arc_pts = list(cylindrical_arc_points(arc_start, end_xyz, self._pan_axis_xy, self._cfg.carry_arc_step_m))
        _, t0 = polar_around_pan(arc_start, self._pan_axis_xy)
        _, t1 = polar_around_pan(end_xyz, self._pan_axis_xy)
        base_yaw = float(math.atan2(start_axis[1], start_axis[0]))
        end_natural_yaw = base_yaw + ((t1 - t0 + math.pi) % (2.0 * math.pi) - math.pi)
        yaw_correction = 0.0
        if target_yaw_rad is not None:
            aligned_axis = nearest_face_axis(target_yaw_rad, end_natural_yaw)
            desired_yaw = float(math.atan2(aligned_axis[1], aligned_axis[0]))
            yaw_correction = float((desired_yaw - end_natural_yaw + math.pi) % (2.0 * math.pi) - math.pi)

        axes: list[np.ndarray] = [np.asarray(start_axis, dtype=float)] * len(climb_pts)
        n_arc = max(len(arc_pts) - 1, 1)
        for i, pt in enumerate(arc_pts):
            _, t = polar_around_pan(pt, self._pan_axis_xy)
            alpha = i / n_arc
            yaw = base_yaw + ((t - t0 + math.pi) % (2.0 * math.pi) - math.pi) + alpha * yaw_correction
            axes.append(np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=float))
        all_pts = tuple([*climb_pts, *arc_pts])
        raw_qs = self._solve_sequence(all_pts, q_seed, axes, gripper_rad, held=True)
        return self._time_scale_and_verify("carry", raw_qs, held=True), axes[-1]

    def _temporarily_exempt(self, object_id: str | None) -> CollisionScene | None:
        """Temporarily add `object_id` to `SafetyMonitor.collision_scene.exempt_ids`, returning prior scene."""
        if object_id is None or not isinstance(self._safety, CollisionScenePort):
            return None
        prev = self._safety.collision_scene
        self._safety.set_collision_scene(
            CollisionScene(
                static_obstacles=prev.static_obstacles,
                held_object=prev.held_object,
                exempt_ids=prev.exempt_ids | {object_id},
            )
        )
        return prev

    def _restore_scene(self, prev_scene: CollisionScene | None) -> None:
        """Restore previously saved `CollisionScene` if changed."""
        if prev_scene is not None and isinstance(self._safety, CollisionScenePort):
            self._safety.set_collision_scene(prev_scene)

    def _wrist_roll_margin_segments(self, segments: tuple[PlannedSegment, ...]) -> float:
        """Minimum distance (rad) from `wrist_roll` joint limits across `segments`."""
        low, high = (float(v) for v in self._solver.arm_range[WRIST_ROLL_INDEX])
        all_qs = [q for seg in segments for q in seg.waypoints_q]
        return min(min(float(q[WRIST_ROLL_INDEX]) - low, high - float(q[WRIST_ROLL_INDEX])) for q in all_qs)

    def plan_full(
        self,
        cube_base: Pose,
        dest_base: Pose,
        q_start: np.ndarray,
        *,
        open_rad: float,
        grasp_rad: float,
    ) -> PlannedPickPlace:
        """Evaluate both +-180 deg wrist_roll branches and return the safest verified full plan."""
        cube_world = base_to_world_rest(cube_base, self._env_cfg)
        dest_world = base_to_world_rest(dest_base, self._env_cfg)
        validate_workspace_point(cube_world, self._pan_axis_xy, self._cfg, label="pickup")
        validate_workspace_point(dest_world, self._pan_axis_xy, self._cfg, label="destination")
        return self._select_best_branch(cube_world, dest_world, cube_base.yaw, q_start, open_rad, grasp_rad)

    def _select_best_branch(
        self,
        cube_world: np.ndarray,
        dest_world: np.ndarray,
        cube_yaw: float,
        q_start: np.ndarray,
        open_rad: float,
        grasp_rad: float,
    ) -> PlannedPickPlace:
        """Try both symmetric jaw orientations and pick the one with highest `wrist_roll` margin."""
        candidates: list[tuple[float, PlannedPickPlace]] = []
        errors: list[str] = []
        for offset in SYMMETRIC_BRANCH_OFFSETS_RAD:
            try:
                plan = self._build_branch_plan(cube_world, dest_world, cube_yaw, offset, q_start, open_rad, grasp_rad)
                candidates.append((self._wrist_roll_margin(plan), plan))
            except PlanningError as exc:
                errors.append(f"offset={math.degrees(offset):.0f}deg: {exc}")
        if not candidates:
            raise PlanningError("All wrist_roll branches failed: " + "; ".join(errors))
        return max(candidates, key=lambda pair: pair[0])[1]

    def _build_branch_plan(
        self,
        cube_world: np.ndarray,
        dest_world: np.ndarray,
        cube_yaw: float,
        branch_offset: float,
        q_start: np.ndarray,
        open_rad: float,
        grasp_rad: float,
    ) -> PlannedPickPlace:
        """Solve and time-scale every pick-and-place segment sequentially for one jaw branch."""
        c = self._cfg
        hover_xyz = cube_world + np.array([0.0, 0.0, c.hover_height_m])
        grasp_xyz = cube_world + np.array([0.0, 0.0, c.grasp_z_offset_m])

        axis_pick = _select_initial_axis(self._solver, hover_xyz, q_start, cube_yaw, branch_offset)
        q_hover, clr_h = self.solve_guarded_waypoint(hover_xyz, q_start, axis_pick, open_rad, held=False)
        hover_seg = PlannedSegment("hover_cube", (q_hover,), (hover_xyz,), clr_h)
        descend_seg = self._solve_linear("descend", hover_xyz, grasp_xyz, q_hover, axis_pick, open_rad, held=False)
        q_grasp = descend_seg.waypoints_q[-1]
        lift_start_xyz = self.pinch_forward(q_grasp, held=True)
        lift_xyz = lift_start_xyz + np.array([0.0, 0.0, c.lift_height_m])
        carry_end_xyz = np.array([dest_world[0], dest_world[1], lift_xyz[2]])
        guard_top_xyz = dest_world + np.array([0.0, 0.0, c.guard_window_m])
        lift_seg = self._solve_linear("lift", lift_start_xyz, lift_xyz, q_grasp, axis_pick, grasp_rad, held=True)
        carry_seg, axis_dest = self._solve_carry(lift_xyz, carry_end_xyz, lift_seg.waypoints_q[-1], axis_pick, grasp_rad)
        lower_seg = self._solve_linear(
            "lower_approach", carry_end_xyz, guard_top_xyz, carry_seg.waypoints_q[-1], axis_dest, grasp_rad, held=True
        )
        q_target_held, _ = self.solve_guarded_waypoint(
            dest_world, lower_seg.waypoints_q[-1], axis_dest, grasp_rad, held=True
        )
        retreat_start = self.pinch_forward(q_target_held, held=False)
        retreat_xyz = retreat_start + np.array([0.0, 0.0, c.retreat_height_m])
        retreat_seg = self._solve_linear(
            "retreat", retreat_start, retreat_xyz, q_target_held, axis_dest, open_rad, held=False
        )
        min_clr = min(s.min_clearance_m for s in (hover_seg, descend_seg, lift_seg, carry_seg, lower_seg, retreat_seg))
        return PlannedPickPlace(
            cube_world, dest_world, cube_yaw, branch_offset, min_clr,
            hover_seg, descend_seg, lift_seg, carry_seg, lower_seg, retreat_seg,
        )

    def is_command_safe(self, q_cmd: np.ndarray) -> bool:
        """Return True iff `q_cmd` satisfies all joint limits and shifted-table clearance checks."""
        try:
            self._safety.check_command(q_cmd)
            return True
        except SafetyAbort:
            return False

    def plan_lower_full(self, plan: PlannedPickPlace, grasp_rad: float) -> PlannedSegment:
        """Pre-plan a continuous vertical descent from carry end to `dest_world_z + lower_floor_margin_m`."""
        q_seed = plan.carry.waypoints_q[-1]
        _, rot = self._solver.tcp_pose(q_seed)
        jaw_axis = np.array([rot[0, 0], rot[1, 0], 0.0], dtype=float)
        jaw_axis /= max(float(np.linalg.norm(jaw_axis)), 1e-9)
        start_xyz = plan.carry.waypoints_xyz[-1]
        floor_xyz = plan.dest_world_m + np.array([0.0, 0.0, self._cfg.lower_floor_margin_m])
        return self._solve_linear("lower", start_xyz, floor_xyz, q_seed, jaw_axis, grasp_rad, held=True)

    def _solve_linear(
        self,
        phase: str,
        start_xyz: np.ndarray,
        end_xyz: np.ndarray,
        q_seed: np.ndarray,
        axis: np.ndarray,
        gripper_rad: float,
        *,
        held: bool = False,
    ) -> PlannedSegment:
        """Sequentially solve and time-scale a straight Cartesian segment with clearance checks."""
        points = linear_points(start_xyz, end_xyz, self._cfg.cartesian_step_m)
        raw_qs = self._solve_sequence(points, q_seed, [axis] * len(points), gripper_rad, held=held)
        return self._time_scale_and_verify(phase, raw_qs, held=held)

    def _solve_carry(
        self,
        start_xyz: np.ndarray,
        end_xyz: np.ndarray,
        q_seed: np.ndarray,
        start_axis: np.ndarray,
        gripper_rad: float,
    ) -> tuple[PlannedSegment, np.ndarray]:
        """Solve and time-scale a cylindrical `(r, theta, z)` arc rotating jaw axis with pan azimuth."""
        points = cylindrical_arc_points(start_xyz, end_xyz, self._pan_axis_xy, self._cfg.carry_arc_step_m)
        _, t0 = polar_around_pan(start_xyz, self._pan_axis_xy)
        base_yaw = float(math.atan2(start_axis[1], start_axis[0]))
        axes: list[np.ndarray] = []
        for pt in points:
            _, t = polar_around_pan(pt, self._pan_axis_xy)
            yaw = base_yaw + ((t - t0 + math.pi) % (2.0 * math.pi) - math.pi)
            axes.append(np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=float))
        raw_qs = self._solve_sequence(points, q_seed, axes, gripper_rad, held=True)
        return self._time_scale_and_verify("carry", raw_qs, held=True), axes[-1]

    def _solve_sequence(
        self,
        points: tuple[np.ndarray, ...],
        q_seed: np.ndarray,
        axes: list[np.ndarray],
        gripper_rad: float,
        *,
        held: bool = False,
    ) -> list[np.ndarray]:
        """Solve sequential IK waypoints along `points`, seeding each from the previous solution."""
        qs: list[np.ndarray] = []
        seed = q_seed.copy()
        for pt, axis in zip(points, axes, strict=True):
            q, _ = self.solve_guarded_waypoint(pt, seed, axis, gripper_rad, held=held)
            qs.append(q)
            seed = q
        return qs

    def _time_scale_and_verify(self, phase: str, raw_qs: list[np.ndarray], *, held: bool = False) -> PlannedSegment:
        """Apply configured `TimeScaler` and verify shifted-table clearance on every final waypoint."""
        scaled_qs = resample_joint_trajectory(
            raw_qs, max_joint_step_rad=self._cfg.arm_rate_rad, scaler=self._scaler, n_arm=self._ids.n_arm
        )
        min_clr = min(self._verify_clearance(q) for q in scaled_qs)
        xyzs = tuple(self.pinch_forward(q, held=held) for q in scaled_qs)
        return PlannedSegment(phase, scaled_qs, xyzs, min_clr)

    def _verify_clearance(self, q: np.ndarray) -> float:
        """Check shifted-table `SafetyMonitor` and return minimum geom clearance (m)."""
        try:
            self._safety.check_command(q)
        except SafetyAbort as exc:
            raise PlanningError(f"Up-front clearance check failed: {exc}") from exc
        return float(self._safety.geom_clearance_m(q))

    def _wrist_roll_margin(self, plan: PlannedPickPlace) -> float:
        """Minimum distance (rad) from `wrist_roll` joint limits across all planned segments."""
        low, high = (float(v) for v in self._solver.arm_range[WRIST_ROLL_INDEX])
        all_qs = (
            *plan.hover_cube.waypoints_q,
            *plan.descend.waypoints_q,
            *plan.lift.waypoints_q,
            *plan.carry.waypoints_q,
            *plan.lower_approach.waypoints_q,
            *plan.retreat.waypoints_q,
        )
        return min(min(float(q[WRIST_ROLL_INDEX]) - low, high - float(q[WRIST_ROLL_INDEX])) for q in all_qs)


def _select_initial_axis(
    solver: JawIKSolver,
    hover_xyz: np.ndarray,
    q_seed: np.ndarray,
    cube_yaw: float,
    branch_offset: float,
) -> np.ndarray:
    """Choose the nearest cube-face jaw normal and optionally flip it by `branch_offset` (pi)."""
    nominal = solver.solve_nominal(hover_xyz, q_seed, True)
    _, rot = solver.tcp_pose(nominal.q)
    bearing = float(math.atan2(rot[1, 0], rot[0, 0]))
    axis = nearest_face_axis(cube_yaw, bearing)
    if abs(branch_offset) < 1e-9:
        return axis
    yaw = math.atan2(axis[1], axis[0]) + branch_offset
    return np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=float)


def _load_calibrated_kp(
    calibration_path: str | None,
    arm_joints: tuple[str, ...],
    default_kp: np.ndarray,
) -> np.ndarray:
    """Load calibrated per-joint `kp` when available, otherwise fall back to `default_kp`."""
    if calibration_path is None:
        return default_kp
    resolved = resolve_project_path(calibration_path)
    if not resolved.exists():
        return default_kp
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    by_joint = {entry["joint"]: entry.get("kp_nm_per_rad") for entry in raw.get("joints", ())}
    out = np.asarray(default_kp, dtype=float).copy()
    for i, name in enumerate(arm_joints):
        kp_val = by_joint.get(name)
        if kp_val is not None:
            out[i] = float(kp_val)
    return out
