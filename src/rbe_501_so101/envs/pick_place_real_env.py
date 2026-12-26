"""Hardware-observable 5D joint-residual Gymnasium environment (`SO101PickPlaceReal-v0`)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rbe_501_so101.config import (
    GripperConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceRLConfig,
)
from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder
from rbe_501_so101.control.residual_tracker import (
    ACTIVE_PHASES,
    ARM_DOF,
    ResidualSegmentTracker,
)
from rbe_501_so101.control.step_helpers import zero_stress_relax_delta
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.types import RobotState
from rbe_501_so101.envs.real_pick_place_backend import RealisticPickPlaceBackend
from rbe_501_so101.kinematics.geometry import GripperFrameSpec, RobotGeometry
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.planning import PhysicalTrajectoryPlanner, PlannedPickPlace, PlannedSegment, PlanningError
from rbe_501_so101.safety.monitor import SafetyAbort, SafetyMonitor
from rbe_501_so101.safety.shield import ResidualSafetyShield


@dataclass(frozen=True)
class _CachedTaskPlan:
    """Pre-planned pickup/destination trajectory reused across resets when `plan_pool_size > 0`."""

    cube_world_xy: np.ndarray
    cube_yaw_rad: float
    dest_world_xy: np.ndarray
    plan: PlannedPickPlace
    lower_full: PlannedSegment


class SO101PickPlaceRealEnv(gym.Env[np.ndarray, np.ndarray]):
    """5D joint-residual pick-and-place env sharing exact obs/planner contracts with physical hardware."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        rl_cfg: RealPickPlaceRLConfig = RealPickPlaceRLConfig(),
        pp_cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
        gripper_cfg: GripperConfig = GripperConfig(),
        render_mode: str | None = None,
    ) -> None:
        """Construct realistic MuJoCo backend, planner, table-clearance shield, and obs builder."""
        self.render_mode = render_mode
        self._env_cfg = env_cfg
        self._rl_cfg = rl_cfg
        self._pp_cfg = pp_cfg
        self._gripper_cfg = gripper_cfg
        self._open_rad = math.radians(gripper_cfg.open_deg)
        self._grasp_rad = math.radians(gripper_cfg.close_deg)

        self._backend = RealisticPickPlaceBackend(
            env_cfg,
            rl_cfg.dynamics,
            gripper_cfg,
            render_mode=render_mode,
            max_gripper_step_rad=pp_cfg.gripper_rate_rad,
        )
        sim_cfg = env_cfg.sim_config()
        nominal_model = load_sim_model(sim_cfg)
        nominal_ids = ModelIndices.from_model(nominal_model, sim_cfg)
        self._geom = RobotGeometry.from_model(
            nominal_model,
            sim_cfg,
            gripper=GripperFrameSpec(
                site_name=sim_cfg.tcp_site,
                pinch_clearance_m=gripper_cfg.pinch_clearance_m,
                held_jaw_offset_m=pp_cfg.feedforward_grasp.held_jaw_offset_m,
            ),
        )
        self._pan_xy = self._geom.pan_axis_xy_world_m
        self._pan_base_x = float(self._geom.pan_axis_xy_mount_m[0])
        safety_cfg = env_cfg.safety_config(manipulation=True)
        planner_safety = SafetyMonitor(nominal_model, nominal_ids, sim_cfg, safety_cfg, geometry=self._geom)
        self._planner = PhysicalTrajectoryPlanner.from_environment(
            env_cfg,
            pp_cfg,
            joint_limits=self._backend.joint_limits(),
            safety=planner_safety,
            geometry=self._geom,
            model=nominal_model,
            ids=nominal_ids,
        )
        # Separate nominal (unjittered) model prevents table-Z jitter from leaking into the shield.
        self._safety = SafetyMonitor(nominal_model, nominal_ids, sim_cfg, safety_cfg, geometry=self._geom)
        self._shield = ResidualSafetyShield(self._safety)
        self._obs_builder = PickPlaceObsBuilder(rl_cfg.history_len)
        self._tracker = ResidualSegmentTracker(
            pinch_fk=self._planner.pinch_forward,
            gravity_ff=self._planner.apply_gravity_ff,
            shield=self._shield,
            obs_builder=self._obs_builder,
            arm_rate_rad=pp_cfg.arm_rate_rad,
            max_residual_rad=rl_cfg.max_residual_rad,
            downward_ff_scale=pp_cfg.feedforward_grasp.downward_gravity_ff_scale,
            ff_blend_steps=pp_cfg.feedforward_grasp.ff_blend_steps,
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ARM_DOF,), dtype=np.float32)
        bound = np.finfo(np.float32).max
        self.observation_space = spaces.Box(-bound, bound, shape=(self._obs_builder.obs_dim,), dtype=np.float32)

        self._plan_pool: list[_CachedTaskPlan] = []
        self._task: _CachedTaskPlan | None = None
        self._segments: dict[str, PlannedSegment] = {}
        self._phase_idx = 0
        self._wp_idx = 0
        self._settle_left = 0
        self._state: RobotState | None = None
        self._last_action = np.zeros(ARM_DOF, dtype=float)
        self._last_residual = np.zeros(ARM_DOF, dtype=float)
        self._action_deltas_deg: list[float] = []
        self._shield_alphas: list[float] = []
        self._grasped = False
        self._descend_xy_err_mm: float | None = None
        self._descend_z_err_mm: float | None = None
        self._final_xy_err_mm: float | None = None
        self._success = False
        self._done = True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Sample episode dynamics and task plan, teleport to hover start, and return initial obs."""
        super().reset(seed=seed)
        self._backend.reset(self.np_random)
        self._task = self._acquire_task_plan(options or {})
        cube_xyz = np.array([*self._task.cube_world_xy, self._backend.rest_z], dtype=float)
        self._backend.place_object(cube_xyz, self._task.cube_yaw_rad)

        p = self._task.plan
        self._segments = {"descend": p.descend, "lift": p.lift, "carry": p.carry, "lower": self._task.lower_full}
        q_hover = self._planner.apply_gravity_ff(p.hover_cube.waypoints_q[-1])
        q_hover[-1] = self._open_rad
        self._state = self._backend.sync_to_pose(q_hover)

        self._phase_idx, self._wp_idx, self._settle_left = 0, 0, 0
        self._last_action[:] = 0.0
        self._last_residual[:] = 0.0
        self._action_deltas_deg = []
        self._shield_alphas = []
        self._grasped = False
        self._descend_xy_err_mm = None
        self._descend_z_err_mm = None
        self._final_xy_err_mm = None
        self._success = False
        self._done = False
        self._tracker.reset(self._state.qpos, self._state.q_cmd)
        return self._current_obs(), self._build_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply one bounded 5D joint residual step via the shared tracker, advance phase, and score reward."""
        if self._done or self._state is None or self._task is None:
            raise RuntimeError("Call reset() before stepping a finished episode")
        act = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        phase = ACTIVE_PHASES[self._phase_idx]
        q_ref = self._current_waypoint()

        cmd = self._tracker.compute_step_from_action(state=self._state, q_ref=q_ref, action=act, phase=phase)
        self._backend.apply_delta(cmd.delta_arm_rad)
        self._backend.set_gripper_rad(self._open_rad if phase == "descend" else self._grasp_rad)
        self._state = self._backend.step()

        reward = self._compute_step_reward(q_ref, act, cmd.shield_alpha)
        self._action_deltas_deg.append(float(np.mean(np.abs(np.rad2deg(cmd.applied_residual_rad - self._last_residual)))))
        self._shield_alphas.append(cmd.shield_alpha)
        self._last_action = act
        self._last_residual = cmd.applied_residual_rad.copy()

        terminated, bonus = self._advance_waypoint_or_phase(phase)
        reward += bonus
        self._done = terminated
        return self._current_obs(), float(reward), terminated, False, self._build_info()

    def close(self) -> None:
        """Release underlying MuJoCo simulation resources."""
        self._backend.close()

    def _acquire_task_plan(self, options: dict[str, Any]) -> _CachedTaskPlan:
        """Return a freshly planned task or draw from the cached plan pool when configured."""
        if "cube_base" in options and "dest_base" in options:
            return self._plan_explicit(options["cube_base"], options["dest_base"])
        pool_size = self._rl_cfg.plan_pool_size
        if pool_size > 0 and len(self._plan_pool) >= pool_size:
            return self._plan_pool[int(self.np_random.integers(0, len(self._plan_pool)))]
        task = self._sample_random_plan()
        if pool_size > 0:
            self._plan_pool.append(task)
        return task

    def _sample_random_plan(self) -> _CachedTaskPlan:
        """Sample valid pickup/destination poses within configured polar workspace and pre-plan."""
        c = self._rl_cfg
        for _ in range(40):
            r_p = float(self.np_random.uniform(*c.pickup_radial_range_m))
            az_p = math.radians(float(self.np_random.uniform(-c.pickup_azimuth_max_deg, c.pickup_azimuth_max_deg)))
            yaw = math.radians(float(self.np_random.uniform(-90.0, 90.0)))
            r_d = float(self.np_random.uniform(*c.dest_radial_range_m))
            az_d = math.radians(float(self.np_random.uniform(-c.dest_azimuth_max_deg, c.dest_azimuth_max_deg)))
            p_xy = np.array([self._pan_base_x + r_p * math.cos(az_p), r_p * math.sin(az_p)])
            d_xy = np.array([self._pan_base_x + r_d * math.cos(az_d), r_d * math.sin(az_d)])
            if float(np.linalg.norm(p_xy - d_xy)) < c.min_transfer_dist_m:
                continue
            try:
                z_base = self._env_cfg.cube_rest_z_base_m
                return self._plan_explicit(Pose.euler_z(yaw, [*p_xy, z_base]), Pose.euler_z(0.0, [*d_xy, z_base]))
            except PlanningError:
                continue
        raise RuntimeError("Failed to sample a valid pick-and-place task plan after 40 attempts")

    def _plan_explicit(self, cube_base: Pose, dest_base: Pose) -> _CachedTaskPlan:
        """Plan full pick-and-place plus continuous `lower_full` down to the calibrated floor."""
        q_obs = np.deg2rad(self._pp_cfg.observation_deg)
        plan = self._planner.plan_full(cube_base, dest_base, q_obs, open_rad=self._open_rad, grasp_rad=self._grasp_rad)
        lower_full = self._planner.plan_lower_full(plan, self._grasp_rad)
        return _CachedTaskPlan(
            cube_world_xy=plan.cube_world_m[:2].copy(),
            cube_yaw_rad=plan.cube_yaw_rad,
            dest_world_xy=plan.dest_world_m[:2].copy(),
            plan=plan,
            lower_full=lower_full,
        )

    def _current_waypoint(self) -> np.ndarray:
        """Current phase's reference joint waypoint."""
        seg = self._segments[ACTIVE_PHASES[self._phase_idx]]
        return seg.waypoints_q[min(self._wp_idx, len(seg.waypoints_q) - 1)]

    def _compute_step_reward(self, q_ref: np.ndarray, action: np.ndarray, shield_alpha: float = 1.0) -> float:
        """Dense joint + 3D pinch tracking reward plus smoothness, shield-clip, and table-clearance penalties."""
        assert self._state is not None
        c = self._rl_cfg
        q_err = float(np.linalg.norm(self._state.qpos[:ARM_DOF] - q_ref[:ARM_DOF]))
        p_act = self._planner.pinch_forward(self._state.qpos, held=self._grasped)
        p_ref = self._planner.pinch_forward(q_ref, held=self._grasped)
        p_err = float(np.linalg.norm(p_act - p_ref))
        r_track = c.w_joint_track * math.exp(-q_err / c.joint_track_scale_rad) + c.w_cart_track * math.exp(
            -p_err / c.cart_track_scale_m
        )
        r_smooth = -(c.w_action_delta * float(np.sum((action - self._last_action) ** 2)) + c.w_action_norm * float(np.sum(action**2)))
        r_shield = -c.w_shield_clip * (1.0 - float(shield_alpha))
        try:
            self._safety.check_command(self._state.qpos)
            r_clear = 0.0
        except SafetyAbort:
            r_clear = -c.w_table_violation
        return r_track + r_smooth + r_shield + r_clear

    def _advance_waypoint_or_phase(self, phase: str) -> tuple[bool, float]:
        """Advance waypoint index, run deterministic close/release boundaries, and check drops."""
        assert self._state is not None and self._task is not None
        if phase in ("lift", "carry", "lower") and not self._backend.grasp_state().grasped:
            self._grasped = False
            return True, -self._rl_cfg.drop_penalty

        seg = self._segments[phase]
        if self._wp_idx + 1 < len(seg.waypoints_q):
            self._wp_idx += 1
            return False, 0.0
        if phase in ("descend", "lower") and self._settle_left == 0 and self._rl_cfg.end_settle_steps > 0:
            self._settle_left = self._rl_cfg.end_settle_steps
            return False, 0.0
        if self._settle_left > 1:
            self._settle_left -= 1
            return False, 0.0
        self._settle_left = 0
        return self._finish_phase(phase)

    def _finish_phase(self, phase: str) -> tuple[bool, float]:
        """Execute deterministic grasp close or release/retreat/grade at phase boundaries."""
        if phase == "descend":
            return self._execute_close_and_check_grasp()
        if phase == "lower":
            return self._execute_release_retreat_and_grade()
        self._phase_idx += 1
        self._wp_idx = 0
        return False, 0.0

    def _execute_close_and_check_grasp(self) -> tuple[bool, float]:
        """Record descend accuracy, close the jaw deterministically, and check two-pad grasp."""
        assert self._state is not None and self._task is not None
        p_act = self._planner.pinch_forward(self._state.qpos)
        cube_xyz = np.array([*self._task.cube_world_xy, self._backend.rest_z])
        self._descend_xy_err_mm = float(np.linalg.norm(p_act[:2] - cube_xyz[:2]) * 1000.0)
        self._descend_z_err_mm = float((p_act[2] - cube_xyz[2]) * 1000.0)
        for _ in range(self._rl_cfg.close_steps):
            self._backend.set_gripper_rad(self._grasp_rad)
            self._state = self._backend.step()
        self._grasped = bool(self._backend.grasp_state().grasped)
        if not self._grasped:
            return True, -self._rl_cfg.grasp_bonus
        self._phase_idx += 1
        self._wp_idx = 0
        return False, self._rl_cfg.grasp_bonus

    def _execute_release_retreat_and_grade(self) -> tuple[bool, float]:
        """Zero-stress relax, open jaw, retreat, settle cube, and compute terminal placement reward."""
        assert self._state is not None and self._task is not None
        for _ in range(self._pp_cfg.relax_steps):
            delta = zero_stress_relax_delta(
                self._state.qpos[:ARM_DOF], self._state.q_cmd[:ARM_DOF], self._pp_cfg.arm_rate_rad
            )
            self._backend.apply_delta(delta)
            self._state = self._backend.step()
        for _ in range(self._rl_cfg.release_steps):
            self._backend.set_gripper_rad(self._open_rad)
            self._state = self._backend.step()
        for q_ret in self._task.plan.retreat.waypoints_q:
            q_ff = self._planner.apply_gravity_ff(q_ret)
            delta = np.clip(q_ff[:ARM_DOF] - self._state.q_cmd[:ARM_DOF], -self._pp_cfg.arm_rate_rad, self._pp_cfg.arm_rate_rad)
            self._backend.apply_delta(delta)
            self._backend.set_gripper_rad(self._open_rad)
            self._state = self._backend.step()
        for _ in range(self._rl_cfg.post_retreat_settle_steps):
            self._state = self._backend.step()
        return True, self._grade_placement()

    def _grade_placement(self) -> float:
        """Compute terminal XY placement error and smooth + thresholded placement reward."""
        assert self._task is not None
        c = self._rl_cfg
        obj_xy = self._backend.grasp_state().obj.p_s[:2]
        err_m = float(np.linalg.norm(obj_xy - self._task.dest_world_xy))
        self._final_xy_err_mm = err_m * 1000.0
        self._success = err_m <= c.success_tol_m
        bonus = c.place_exp_bonus * math.exp(-err_m / c.place_exp_scale_m)
        if self._success:
            bonus += c.place_success_bonus
        if err_m <= c.tight_tol_m:
            bonus += c.place_tight_bonus
        return bonus

    def _current_obs(self) -> np.ndarray:
        """Assemble the 139D hardware-observable observation via the shared tracker."""
        assert self._state is not None
        phase = ACTIVE_PHASES[self._phase_idx]
        seg = self._segments[phase]
        q_ref = self._current_waypoint()
        progress = self._wp_idx / max(len(seg.waypoints_q) - 1, 1)
        return self._tracker.build_observation(
            state=self._state,
            q_ref=q_ref,
            phase=phase,
            phase_progress=progress,
            is_grasped=self._grasped,
            ff_scale=self._tracker.current_ff_scale,
        )

    def _build_info(self) -> dict[str, Any]:
        """Return structured diagnostics for evaluation and training callbacks."""
        return {
            "phase": ACTIVE_PHASES[self._phase_idx],
            "grasped": self._grasped,
            "descend_xy_err_mm": self._descend_xy_err_mm,
            "descend_z_err_mm": self._descend_z_err_mm,
            "final_xy_error_mm": self._final_xy_err_mm,
            "success": self._success,
            "mean_abs_action_delta_deg": float(np.mean(self._action_deltas_deg)) if self._action_deltas_deg else 0.0,
            "mean_shield_alpha": float(np.mean(self._shield_alphas)) if self._shield_alphas else 1.0,
            "episode_dynamics": asdict(self._backend.episode_dynamics),
        }
