"""Pre-planned cylindrical trajectories with wrist_roll branch selection, time-scaling, and clearance checks."""

from __future__ import annotations

import json
import math
from typing import Self

import mujoco
import numpy as np

from rbe_501_so101.config import (
    DEFAULT_CALIBRATION_FILE,
    SIM_PAN_AXIS_XY,
    GripperConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    PinchIKConfig,
    resolve_project_path,
)
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.protocols import SafetyChecker, TimeScaler
from rbe_501_so101.core.types import JointLimits, PlannedPickPlace, PlannedSegment, PlanningError, SafetyAbort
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
    ) -> None:
        self._model = model
        self._ids = ids
        self._safety = safety
        self._env_cfg = env_cfg
        self._cfg = cfg
        self._scaler = scaler or make_time_scaler(cfg.time_scaling)
        self._gravity = GravityTorqueModel(model, ids)
        self._kp = np.asarray(kp, dtype=float) if kp is not None else self._gravity.actuator_kp()
        self._p_b = np.array(GripperConfig().pinch_point_b(env_cfg.cube_side_m), dtype=float)
        self._solver = JawIKSolver(
            model,
            ids,
            PinchIKConfig(),
            self._p_b,
            lambda: 0.0,
            JawIKConfig(planar_axis=True),
            joint_limits=joint_limits,
        )
        self._pan_axis_xy = np.array(SIM_PAN_AXIS_XY, dtype=float)

    @classmethod
    def from_environment(
        cls,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
        calibration_path: str | None = DEFAULT_CALIBRATION_FILE,
        joint_limits: JointLimits | None = None,
        scaler: TimeScaler | None = None,
        safety: SafetyChecker | None = None,
    ) -> Self:
        """Build planner on a shifted-table MuJoCo model using an injected `SafetyChecker`."""
        if safety is None:
            raise ValueError(
                "safety (`SafetyChecker`) must be injected; use `rbe_501_so101.app.wiring.build_physical_planner` "
                "for default SafetyMonitor wiring."
            )
        sim_cfg = env_cfg.sim_config()
        model = load_sim_model(sim_cfg)
        ids = ModelIndices.from_model(model, sim_cfg)
        default_kp = GravityTorqueModel(model, ids).actuator_kp()
        kp = _load_calibrated_kp(calibration_path, sim_cfg.arm_joints, default_kp)
        return cls(model, ids, safety, env_cfg, cfg, kp=kp, joint_limits=joint_limits, scaler=scaler)

    @property
    def safety(self) -> SafetyChecker:
        """Injected geometric safety checker used by this planner."""
        return self._safety

    def pinch_forward(self, q: np.ndarray) -> np.ndarray:
        """World-frame pinch-point XYZ (m) for joint configuration `q`."""
        return self._solver.forward(q)

    def tcp_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World-frame `(position_m, rotation_3x3)` of the gripper TCP site."""
        return self._solver.tcp_pose(q)

    def apply_gravity_ff(self, q_ref: np.ndarray) -> np.ndarray:
        """Add bounded static gravity feedforward (`torque / kp`) to the 5 arm joints."""
        out = np.asarray(q_ref, dtype=float).copy()
        out[: self._ids.n_arm] = compensate(
            out[: self._ids.n_arm],
            self._gravity.torque(out),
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
    ) -> tuple[np.ndarray, float]:
        """Solve one top-down oriented waypoint and verify shifted-table clearance."""
        self._solver.desired_axis = np.asarray(jaw_axis, dtype=float)
        result = self._solver.solve(xyz, q_seed, top_down=True)
        if not result.converged():
            raise PlanningError(f"IK failed at {xyz.round(4)} (err={result.error_m * 1000:.2f} mm)")
        q = result.q.copy()
        q[self._ids.n_arm] = float(gripper_rad)
        clearance = self._verify_clearance(q)
        return q, clearance

    def plan_hover(self, cube_base: Pose, q_start: np.ndarray, open_rad: float) -> PlannedSegment:
        """Plan and verify a single safe `+hover_height_m` pose directly above the cube (Rung A)."""
        cube_world = base_to_world_rest(cube_base, self._env_cfg)
        validate_workspace_point(cube_world, self._pan_axis_xy, self._cfg, label="pickup")
        hover_xyz = cube_world + np.array([0.0, 0.0, self._cfg.hover_height_m])
        errors: list[str] = []
        for offset in SYMMETRIC_BRANCH_OFFSETS_RAD:
            try:
                axis = _select_initial_axis(self._solver, hover_xyz, q_start, cube_base.yaw, offset)
                q_hover, clearance = self.solve_guarded_waypoint(hover_xyz, q_start, axis, open_rad)
                return PlannedSegment("hover_cube", (q_hover,), (hover_xyz,), clearance)
            except PlanningError as exc:
                errors.append(f"offset={math.degrees(offset):.0f}deg: {exc}")
        raise PlanningError("All hover branches failed: " + "; ".join(errors))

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
        lift_xyz = grasp_xyz + np.array([0.0, 0.0, c.lift_height_m])
        carry_end_xyz = np.array([dest_world[0], dest_world[1], lift_xyz[2]])
        guard_top_xyz = dest_world + np.array([0.0, 0.0, c.guard_window_m])
        retreat_xyz = dest_world + np.array([0.0, 0.0, c.retreat_height_m])

        axis_pick = _select_initial_axis(self._solver, hover_xyz, q_start, cube_yaw, branch_offset)
        q_hover, clr_h = self.solve_guarded_waypoint(hover_xyz, q_start, axis_pick, open_rad)
        hover_seg = PlannedSegment("hover_cube", (q_hover,), (hover_xyz,), clr_h)
        descend_seg = self._solve_linear("descend", hover_xyz, grasp_xyz, q_hover, axis_pick, open_rad)
        lift_seg = self._solve_linear("lift", grasp_xyz, lift_xyz, descend_seg.waypoints_q[-1], axis_pick, grasp_rad)
        carry_seg, axis_dest = self._solve_carry(lift_xyz, carry_end_xyz, lift_seg.waypoints_q[-1], axis_pick, grasp_rad)
        lower_seg = self._solve_linear(
            "lower_approach", carry_end_xyz, guard_top_xyz, carry_seg.waypoints_q[-1], axis_dest, grasp_rad
        )
        retreat_seg = self._solve_linear(
            "retreat", dest_world, retreat_xyz, lower_seg.waypoints_q[-1], axis_dest, open_rad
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
        return self._solve_linear("lower", start_xyz, floor_xyz, q_seed, jaw_axis, grasp_rad)

    def _solve_linear(
        self,
        phase: str,
        start_xyz: np.ndarray,
        end_xyz: np.ndarray,
        q_seed: np.ndarray,
        axis: np.ndarray,
        gripper_rad: float,
    ) -> PlannedSegment:
        """Sequentially solve and time-scale a straight Cartesian segment with clearance checks."""
        points = linear_points(start_xyz, end_xyz, self._cfg.cartesian_step_m)
        raw_qs = self._solve_sequence(points, q_seed, [axis] * len(points), gripper_rad)
        return self._time_scale_and_verify(phase, raw_qs)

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
        raw_qs = self._solve_sequence(points, q_seed, axes, gripper_rad)
        return self._time_scale_and_verify("carry", raw_qs), axes[-1]

    def _solve_sequence(
        self,
        points: tuple[np.ndarray, ...],
        q_seed: np.ndarray,
        axes: list[np.ndarray],
        gripper_rad: float,
    ) -> list[np.ndarray]:
        """Solve sequential IK waypoints along `points`, seeding each from the previous solution."""
        qs: list[np.ndarray] = []
        seed = q_seed.copy()
        for pt, axis in zip(points, axes, strict=True):
            q, _ = self.solve_guarded_waypoint(pt, seed, axis, gripper_rad)
            qs.append(q)
            seed = q
        return qs

    def _time_scale_and_verify(self, phase: str, raw_qs: list[np.ndarray]) -> PlannedSegment:
        """Apply configured `TimeScaler` and verify shifted-table clearance on every final waypoint."""
        scaled_qs = resample_joint_trajectory(
            raw_qs, max_joint_step_rad=self._cfg.arm_rate_rad, scaler=self._scaler, n_arm=self._ids.n_arm
        )
        min_clr = min(self._verify_clearance(q) for q in scaled_qs)
        xyzs = tuple(self.pinch_forward(q) for q in scaled_qs)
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
