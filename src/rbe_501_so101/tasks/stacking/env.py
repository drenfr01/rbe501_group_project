"""`SO101StackReal-v0`: Multi-cube residual stacking Gymnasium env with nominal shield isolation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rbe_501_so101.backends.sim.realistic_scene import RealisticSceneBackend
from rbe_501_so101.config import (
    GripperConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
)
from rbe_501_so101.control.obs_builders import PickPlaceObsBuilder, StackingObsBuilder
from rbe_501_so101.control.residual_tracker import (
    ACTIVE_PHASES,
    ARM_DOF,
    ResidualSegmentTracker,
)
from rbe_501_so101.control.step_helpers import zero_stress_relax_delta
from rbe_501_so101.core.geometry import Pose
from rbe_501_so101.core.protocols import ObservationBuilder
from rbe_501_so101.core.types import (
    CollisionScene,
    HeldObjectSpec,
    ObjectSpec,
    ObstacleBox,
    PlannedSegment,
    PlanningError,
    RobotState,
    TrackingContext,
    TransferPlan,
)
from rbe_501_so101.kinematics.geometry import GripperFrameSpec, RobotGeometry
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.planning.planner import PhysicalTrajectoryPlanner
from rbe_501_so101.safety.monitor import SafetyMonitor
from rbe_501_so101.safety.shield import ResidualSafetyShield
from rbe_501_so101.tasks.stacking.config import OBS_SCHEMA_STACK_V1, StackingRLConfig


@dataclass(frozen=True)
class _StackEpisodePlan:
    """Cached multi-cube placement and joint transfer plan for one stacking episode."""

    base_world_xy: np.ndarray
    base_yaw_rad: float
    top_world_xy: np.ndarray
    top_yaw_rad: float
    target_level: int
    transfer: TransferPlan


class SO101StackRealEnv(gym.Env):
    """Multi-cube residual stacking env (`139D` default, `141D` opt-in, isolated nominal shield)."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        rl_cfg: StackingRLConfig = StackingRLConfig(),
        pp_cfg: PhysicalPickPlaceConfig = PhysicalPickPlaceConfig(),
        gripper_cfg: GripperConfig = GripperConfig(),
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self._env_cfg = env_cfg
        self._rl_cfg = rl_cfg
        self._pp_cfg = pp_cfg
        self._gripper_cfg = gripper_cfg
        self._sim_cfg = env_cfg.sim_config()
        side = env_cfg.cube_side_m
        self._object_specs = (
            ObjectSpec(object_id="cube_0", side_m=side, mass_kg=0.015, rgba=(0.15, 0.45, 0.85, 1.0)),
            ObjectSpec(object_id="cube_1", side_m=side, mass_kg=0.015, rgba=(0.85, 0.25, 0.20, 1.0)),
        )
        self._backend = RealisticSceneBackend(
            env_cfg,
            rl_cfg.dynamics,
            object_specs=self._object_specs,
            gripper_cfg=gripper_cfg,
            render_mode=render_mode,
        )
        # Nominal shield isolation: separate unjittered MjModel for SafetyMonitor & ResidualSafetyShield.
        nominal_model = load_sim_model(self._sim_cfg)
        nominal_ids = ModelIndices.from_model(nominal_model, self._sim_cfg)
        self._geom = RobotGeometry.from_model(
            nominal_model,
            self._sim_cfg,
            gripper=GripperFrameSpec(
                site_name=self._sim_cfg.tcp_site,
                pinch_clearance_m=gripper_cfg.pinch_clearance_m,
                held_jaw_offset_m=pp_cfg.feedforward_grasp.held_jaw_offset_m,
            ),
        )
        self._pan_xy = self._geom.pan_axis_xy_world_m
        self._safety = SafetyMonitor(
            nominal_model,
            nominal_ids,
            self._sim_cfg,
            env_cfg.safety_config(manipulation=True),
            geometry=self._geom,
        )
        self._planner = PhysicalTrajectoryPlanner.from_environment(
            env_cfg,
            pp_cfg,
            calibration_path=None,
            joint_limits=self._backend.joint_limits(),
            safety=self._safety,
            geometry=self._geom,
            model=nominal_model,
            ids=nominal_ids,
        )
        obs_builder: ObservationBuilder = (
            StackingObsBuilder(rl_cfg.history_len, max_stack_level=rl_cfg.max_stack_level)
            if rl_cfg.obs_schema == OBS_SCHEMA_STACK_V1
            else PickPlaceObsBuilder(rl_cfg.history_len)
        )
        self._obs_builder = obs_builder
        self._shield = ResidualSafetyShield(self._safety, joint_limits=self._backend.joint_limits())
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
        self._open_rad = math.radians(gripper_cfg.open_deg)
        self._grasp_rad = math.radians(gripper_cfg.close_deg)
        jaw_travel_steps = math.ceil(abs(self._open_rad - self._grasp_rad) / max(pp_cfg.gripper_rate_rad, 1e-6))
        self._close_steps = max(30, jaw_travel_steps + pp_cfg.grasp_settle_steps)
        self._open_steps = max(20, jaw_travel_steps + pp_cfg.release_settle_steps)

        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(rl_cfg.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ARM_DOF,), dtype=np.float32)

        self._plan: _StackEpisodePlan | None = None
        self._segments: dict[str, PlannedSegment] = {}
        self._state: RobotState | None = None
        self._phase_idx = 0
        self._wp_idx = 0
        self._grasped = False
        self._done = False
        self._last_action = np.zeros(ARM_DOF, dtype=float)
        self._last_residual = np.zeros(ARM_DOF, dtype=float)
        self._base_xy_before_lower = np.zeros(2, dtype=float)
        self._max_base_shift_m = 0.0
        self._shield_alphas: list[float] = []
        self._stacked_stable = False
        self._final_xy_error_mm: float | None = None
        self._plan_pool: list[_StackEpisodePlan] = []

    @property
    def backend(self) -> RealisticSceneBackend:
        """Underlying multi-cube `RealisticSceneBackend`."""
        return self._backend

    @property
    def geometry(self) -> RobotGeometry:
        """Authoritative robot-intrinsic CAD geometry queried from `MjModel`."""
        return self._geom

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Sample base & pickup cubes, pre-plan transfer, sync CollisionScene, and jump to hover."""
        super().reset(seed=seed)
        self._safety.set_collision_scene(CollisionScene())
        self._backend.reset(self.np_random)
        self._plan = self._acquire_plan(options or {})
        assert self._plan.transfer.pick is not None and self._plan.transfer.place is not None
        self._segments = {
            "descend": self._plan.transfer.pick.descend,
            "lift": self._plan.transfer.pick.lift,
            "carry": self._plan.transfer.place.carry,
            "lower": self._plan.transfer.place.lower_full,
        }
        z0 = self._backend.rest_z_for("cube_0")
        mass = float(self._backend.episode_dynamics.cube_mass_kg)
        self._backend.place_objects(
            {
                "cube_0": (np.array([*self._plan.base_world_xy, z0]), self._plan.base_yaw_rad, mass),
                "cube_1": (np.array([*self._plan.top_world_xy, z0]), self._plan.top_yaw_rad, mass),
            }
        )
        q_hover = self._plan.transfer.pick.hover.waypoints_q[-1].copy()
        q_hover[ARM_DOF] = self._open_rad
        self._state = self._backend.sync_to_pose(q_hover)
        self._set_collision_scene(held=False, exempt_base=False)
        self._tracker.reset(self._state.qpos, self._state.q_cmd)
        self._phase_idx = 0
        self._wp_idx = 0
        self._grasped = False
        self._done = False
        self._last_action = np.zeros(ARM_DOF, dtype=float)
        self._last_residual = np.zeros(ARM_DOF, dtype=float)
        self._base_xy_before_lower = self._plan.base_world_xy.copy()
        self._max_base_shift_m = 0.0
        self._shield_alphas = []
        self._stacked_stable = False
        self._final_xy_error_mm = None
        return self._current_obs(), self._build_info()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one 30 Hz residual control step with live obstacle shield and base-shift penalty."""
        if self._done or self._state is None or self._plan is None:
            raise RuntimeError("Call reset() before stepping a finished episode")
        act = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        phase = ACTIVE_PHASES[self._phase_idx]
        q_ref = self._current_waypoint()

        cmd = self._tracker.compute_step_from_action(state=self._state, q_ref=q_ref, action=act, phase=phase)
        self._backend.apply_delta(cmd.delta_arm_rad)
        self._backend.set_gripper_rad(self._open_rad if phase == "descend" else self._grasp_rad)
        self._state = self._backend.step()

        reward = self._compute_step_reward(q_ref, act, phase, cmd.shield_alpha)
        self._shield_alphas.append(cmd.shield_alpha)
        self._last_action = act
        self._last_residual = cmd.applied_residual_rad.copy()

        terminated, bonus = self._advance_phase(phase)
        reward += bonus
        self._done = terminated
        return self._current_obs(), float(reward), terminated, False, self._build_info()

    def close(self) -> None:
        """Release underlying MuJoCo simulation resources."""
        self._backend.close()

    def _set_collision_scene(self, *, held: bool, exempt_base: bool) -> None:
        """Update the nominal shield's live `CollisionScene` with `cube_0` and held `cube_1`."""
        side = self._env_cfg.cube_side_m
        half = np.full(3, side / 2.0, dtype=float)
        base_pos = self._backend.object_state("cube_0").p_s
        base_yaw = self._backend.object_pose("cube_0").pose.yaw
        obs_box = ObstacleBox("cube_0", base_pos.copy(), half, yaw_rad=base_yaw)
        held_spec = HeldObjectSpec("cube_1", half) if held else None
        exempt = frozenset({"cube_0"}) if exempt_base else frozenset()
        self._safety.set_collision_scene(
            CollisionScene(static_obstacles=(obs_box,), held_object=held_spec, exempt_ids=exempt)
        )

    def _acquire_plan(self, options: dict[str, Any]) -> _StackEpisodePlan:
        """Return an explicit or sampled stacking plan (optionally cached in `plan_pool`)."""
        if "base_world_xy" in options and "top_world_xy" in options:
            return self._plan_explicit(
                np.asarray(options["base_world_xy"], dtype=float),
                float(options.get("base_yaw_rad", 0.0)),
                np.asarray(options["top_world_xy"], dtype=float),
                float(options.get("top_yaw_rad", 0.0)),
            )
        pool_size = self._rl_cfg.plan_pool_size
        if pool_size > 0 and len(self._plan_pool) >= pool_size:
            return self._plan_pool[int(self.np_random.integers(0, len(self._plan_pool)))]
        plan = self._sample_random_plan()
        if pool_size > 0:
            self._plan_pool.append(plan)
        return plan

    def _sample_random_plan(self) -> _StackEpisodePlan:
        """Sample separated base & pickup cube poses inside workspace and pre-plan stacking transfer."""
        c = self._rl_cfg
        for _ in range(50):
            r_b = float(self.np_random.uniform(*c.base_radial_range_m))
            az_b = math.radians(float(self.np_random.uniform(-c.base_azimuth_max_deg, c.base_azimuth_max_deg)))
            r_p = float(self.np_random.uniform(*c.pickup_radial_range_m))
            az_p = math.radians(float(self.np_random.uniform(-c.pickup_azimuth_max_deg, c.pickup_azimuth_max_deg)))
            base_xy = self._pan_xy + np.array([r_b * math.cos(az_b), r_b * math.sin(az_b)])
            top_xy = self._pan_xy + np.array([r_p * math.cos(az_p), r_p * math.sin(az_p)])
            if float(np.linalg.norm(base_xy - top_xy)) < c.min_separation_m:
                continue
            base_yaw = math.radians(float(self.np_random.uniform(-45.0, 45.0)))
            top_yaw = math.radians(float(self.np_random.uniform(-45.0, 45.0)))
            try:
                return self._plan_explicit(base_xy, base_yaw, top_xy, top_yaw)
            except PlanningError:
                continue
        # Fallback deterministic pair well inside workspace
        return self._plan_explicit(np.array([0.02, 0.04]), 0.0, np.array([0.02, -0.06]), 0.0)

    def _plan_explicit(
        self, base_xy: np.ndarray, base_yaw: float, top_xy: np.ndarray, top_yaw: float
    ) -> _StackEpisodePlan:
        """Plan joint 4-branch stacking transfer for `cube_1` onto `cube_0`."""
        side = self._env_cfg.cube_side_m
        z0 = self._env_cfg.table_z_world_m + side / 2.0
        target_z = z0 + side
        carry_z = target_z + self._rl_cfg.carry_clearance_m
        q_obs = np.deg2rad(self._pp_cfg.observation_deg)
        transfer = self._planner.plan_transfer(
            Pose.euler_z(top_yaw, [float(top_xy[0]), float(top_xy[1]), z0]),
            Pose.euler_z(base_yaw, [float(base_xy[0]), float(base_xy[1]), target_z]),
            q_obs,
            object_id="cube_1",
            open_rad=self._open_rad,
            grasp_rad=self._grasp_rad,
            carry_z_world_m=carry_z,
            target_yaw_rad=base_yaw,
            support_id="cube_0",
        )
        return _StackEpisodePlan(
            base_world_xy=base_xy.copy(),
            base_yaw_rad=base_yaw,
            top_world_xy=top_xy.copy(),
            top_yaw_rad=top_yaw,
            target_level=1,
            transfer=transfer,
        )

    def _current_waypoint(self) -> np.ndarray:
        seg = self._segments[ACTIVE_PHASES[self._phase_idx]]
        return seg.waypoints_q[min(self._wp_idx, len(seg.waypoints_q) - 1)]

    def _compute_step_reward(self, q_ref: np.ndarray, action: np.ndarray, phase: str, shield_alpha: float) -> float:
        """Dense tracking + smoothness + shield-clip + strict base-cube disturbance penalty."""
        assert self._state is not None
        c = self._rl_cfg
        q_err = float(np.linalg.norm(self._state.qpos[:ARM_DOF] - q_ref[:ARM_DOF]))
        p_err = float(
            np.linalg.norm(
                self._planner.pinch_forward(self._state.qpos, held=self._grasped)
                - self._planner.pinch_forward(q_ref, held=self._grasped)
            )
        )
        r_track = c.w_joint_track * math.exp(-q_err / c.joint_track_scale_rad) + c.w_cart_track * math.exp(
            -p_err / c.cart_track_scale_m
        )
        r_smooth = -(
            c.w_action_delta * float(np.sum((action - self._last_action) ** 2))
            + c.w_action_norm * float(np.sum(action**2))
        )
        r_shield = -c.w_shield_clip * (1.0 - float(shield_alpha))
        r_base = 0.0
        if phase == "lower":
            shift = self._update_base_shift()
            if shift > c.base_disturbance_tol_m:
                r_base = -c.w_base_disturbance * ((shift - c.base_disturbance_tol_m) / 0.01)
        return float(r_track + r_smooth + r_shield + r_base)

    def _update_base_shift(self) -> float:
        """Measure lateral shift of `cube_0` relative to its pre-lower position."""
        now_xy = self._backend.object_state("cube_0").p_s[:2]
        shift = float(np.linalg.norm(now_xy - self._base_xy_before_lower))
        self._max_base_shift_m = max(self._max_base_shift_m, shift)
        return shift

    def _advance_phase(self, phase: str) -> tuple[bool, float]:
        """Advance waypoint index or trigger scripted close/release transitions."""
        seg = self._segments[phase]
        self._wp_idx += 1
        if self._wp_idx < len(seg.waypoints_q):
            return False, 0.0
        self._wp_idx = 0
        if phase == "descend":
            return self._handle_close()
        if phase == "lift":
            if not self._backend.grasp_state("cube_1").grasped:
                return True, self._rl_cfg.r_drop_penalty
            self._phase_idx += 1
            return False, 0.0
        if phase == "carry":
            if not self._backend.grasp_state("cube_1").grasped:
                return True, self._rl_cfg.r_drop_penalty
            self._base_xy_before_lower = self._backend.object_state("cube_0").p_s[:2].copy()
            self._set_collision_scene(held=True, exempt_base=True)
            self._phase_idx += 1
            return False, 0.0
        return self._handle_release_and_grade()

    def _handle_close(self) -> tuple[bool, float]:
        """Close jaw on `cube_1`, confirm physical grasp, and update `CollisionScene`."""
        assert self._state is not None
        q_hold = self._segments["descend"].waypoints_q[-1]
        ff_scale = self._pp_cfg.feedforward_grasp.downward_gravity_ff_scale
        for _ in range(self._close_steps):
            q_ff = self._planner.apply_gravity_ff(q_hold, scale=ff_scale)
            delta = np.clip(q_ff[:ARM_DOF] - self._state.q_cmd[:ARM_DOF], -self._pp_cfg.arm_rate_rad, self._pp_cfg.arm_rate_rad)
            self._backend.apply_delta(delta)
            self._backend.set_gripper_rad(self._grasp_rad)
            self._state = self._backend.step()
        self._grasped = bool(self._backend.grasp_state("cube_1").grasped)
        if not self._grasped:
            return True, self._rl_cfg.r_drop_penalty
        self._set_collision_scene(held=True, exempt_base=False)
        self._phase_idx += 1
        return False, self._rl_cfg.r_grasp_success

    def _handle_release_and_grade(self) -> tuple[bool, float]:
        """Relax, open jaw, retreat cleanly above tower, settle, and grade stack stability."""
        assert self._state is not None and self._plan is not None and self._plan.transfer.place is not None
        # Zero-stress relax
        for _ in range(self._pp_cfg.relax_steps):
            delta = zero_stress_relax_delta(self._state.qpos[:ARM_DOF], self._state.q_cmd[:ARM_DOF], self._pp_cfg.arm_rate_rad)
            self._backend.apply_delta(delta)
            self._backend.set_gripper_rad(self._grasp_rad)
            self._state = self._backend.step()
            self._update_base_shift()
        # Open jaw
        arm_hold = self._state.q_cmd[:ARM_DOF].copy()
        for _ in range(self._open_steps):
            delta = np.clip(arm_hold - self._state.q_cmd[:ARM_DOF], -self._pp_cfg.arm_rate_rad, self._pp_cfg.arm_rate_rad)
            self._backend.apply_delta(delta)
            self._backend.set_gripper_rad(self._open_rad)
            self._state = self._backend.step()
            self._update_base_shift()
        # Retreat cleanly above placed cube
        for q_ref in self._plan.transfer.place.retreat.waypoints_q:
            q_ff = self._planner.apply_gravity_ff(q_ref)
            delta = np.clip(q_ff[:ARM_DOF] - self._state.q_cmd[:ARM_DOF], -self._pp_cfg.arm_rate_rad, self._pp_cfg.arm_rate_rad)
            self._backend.apply_delta(delta)
            self._backend.set_gripper_rad(self._open_rad)
            self._state = self._backend.step()
            self._update_base_shift()
        # Settle & grade stability
        for _ in range(15):
            self._backend.apply_delta(np.zeros(ARM_DOF, dtype=float))
            self._backend.set_gripper_rad(self._open_rad)
            self._state = self._backend.step()
            self._update_base_shift()

        c = self._rl_cfg
        base_pos = self._backend.object_state("cube_0").p_s
        top_pos = self._backend.object_state("cube_1").p_s
        xy_err_m = float(np.linalg.norm(top_pos[:2] - base_pos[:2]))
        self._final_xy_error_mm = xy_err_m * 1000.0
        stable = self._backend.is_stacked_stable("cube_1", "cube_0", xy_tol_m=c.xy_tol_m, speed_tol=c.speed_tol_m_s)
        expected_z = self._backend.rest_z_for("cube_0") + self._env_cfg.cube_side_m
        z_ok = abs(float(top_pos[2]) - expected_z) <= c.z_tol_m
        base_ok = self._max_base_shift_m <= max(c.base_disturbance_tol_m * 2.5, 0.005)
        self._stacked_stable = bool(stable and z_ok and base_ok)
        bonus = c.r_stack_success if self._stacked_stable else 0.0
        if self._max_base_shift_m > c.base_disturbance_tol_m:
            bonus -= c.w_base_disturbance * ((self._max_base_shift_m - c.base_disturbance_tol_m) / 0.01)
        return True, float(bonus)

    def _current_obs(self) -> np.ndarray:
        """Build canonical 139D obs or opt-in 141D `stack_v1` obs via shared `ObservationBuilder`."""
        assert self._state is not None and self._plan is not None
        phase = ACTIVE_PHASES[min(self._phase_idx, len(ACTIVE_PHASES) - 1)]
        seg = self._segments[phase]
        q_ref = self._current_waypoint()
        progress = float(self._wp_idx / max(len(seg.waypoints_q) - 1, 1))
        support_top_z = self._env_cfg.table_z_world_m + self._plan.target_level * self._env_cfg.cube_side_m
        ctx = TrackingContext(support_top_z_m=support_top_z, target_level=self._plan.target_level)
        return self._tracker.build_observation(
            state=self._state,
            q_ref=q_ref,
            phase=phase,
            phase_progress=progress,
            is_grasped=self._grasped,
            context=ctx,
            ff_scale=self._tracker.current_ff_scale,
        )

    def _build_info(self) -> dict[str, Any]:
        mean_alpha = float(np.mean(self._shield_alphas)) if self._shield_alphas else 1.0
        return {
            "grasped": self._grasped,
            "stacked_stable": self._stacked_stable,
            "success": self._stacked_stable,
            "final_xy_error_mm": self._final_xy_error_mm,
            "max_base_shift_mm": self._max_base_shift_m * 1000.0,
            "mean_shield_alpha": mean_alpha,
            "obs_schema": self._rl_cfg.obs_schema,
        }
