"""Hardware-identified MuJoCo pick-and-place backend with stiction, delay, stiffness, mass, and table jitter."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import mujoco
import numpy as np

from rbe_501_so101.config import (
    ContactSolverConfig,
    GripperConfig,
    IKConfig,
    ObjectConfig,
    PerturbationConfig,
    PhysicalEnvironmentConfig,
    RealPickPlaceDynamicsConfig,
    ServoEffectsConfig,
    resolve_project_path,
)
from rbe_501_so101.envs.calibration import ActuatorCalibration
from rbe_501_so101.envs.model_indices import table_clearance_z
from rbe_501_so101.envs.perturbed_backend import PerturbedBackend
from rbe_501_so101.envs.pick_lift_backend import MujocoPickLiftBackend
from rbe_501_so101.envs.servo_effects import ServoEffectsBackend, StictionParams
from rbe_501_so101.envs.types import GraspState, JointLimits, RobotState
from rbe_501_so101.kinematics import PositionIKSolver
from rbe_501_so101.kinematics.gravity import GravityTorqueModel


@dataclass(frozen=True)
class SampledEpisodeDynamics:
    """Physical dynamics realized on the current episode (for logging and privileged critic obs)."""

    kp_scale: float
    stiction_scale: float
    delay_steps: int
    cube_mass_kg: float
    table_z_offset_m: float


class RealisticPickPlaceBackend:
    """Wrap `MujocoPickLiftBackend` with calibrated STS3215 stiction, delay, stiffness, mass, and table jitter."""

    def __init__(
        self,
        env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
        dyn_cfg: RealPickPlaceDynamicsConfig = RealPickPlaceDynamicsConfig(),
        gripper_cfg: GripperConfig = GripperConfig(),
        contact_cfg: ContactSolverConfig = ContactSolverConfig(),
        render_mode: str | None = None,
    ) -> None:
        """Build the shifted-table MuJoCo model and wrap its arm with servo and sensing effects."""
        self._env_cfg = env_cfg
        self._dyn_cfg = dyn_cfg
        self._sim_cfg = env_cfg.sim_config(parked_bodies=())
        self._gripper_cfg = gripper_cfg
        self._obj_cfg = ObjectConfig(side_m=env_cfg.cube_side_m)
        self.inner = MujocoPickLiftBackend(self._sim_cfg, gripper_cfg, self._obj_cfg, contact_cfg, render_mode=render_mode)
        self._table_geom_id = self.inner.model.geom(self._sim_cfg.table_top_geom).id
        self._base_table_geom_z = float(self.inner.model.geom_pos[self._table_geom_id, 2])
        self._base_cal = self._load_calibration()
        self._servo = self._build_servo_wrapper()
        self._arm = self._build_perturbation_wrapper()
        self._scratch = mujoco.MjData(self.inner.model)
        self._p_b = np.asarray(gripper_cfg.pinch_point_b(self._obj_cfg.side_m), dtype=float)
        self._state: RobotState | None = None
        self._episode = SampledEpisodeDynamics(
            dyn_cfg.nominal_kp_scale,
            dyn_cfg.nominal_stiction_scale,
            dyn_cfg.nominal_delay_steps,
            float(np.mean(dyn_cfg.cube_mass_range_kg)),
            0.0,
        )

    @property
    def model(self) -> mujoco.MjModel:
        """Underlying MuJoCo model."""
        return self.inner.model

    @property
    def data(self) -> mujoco.MjData:
        """Underlying MuJoCo simulation data."""
        return self.inner.data

    @property
    def ids(self):
        """Cached joint/actuator/site index mapping."""
        return self.inner.ids

    @property
    def episode_dynamics(self) -> SampledEpisodeDynamics:
        """Sampled domain-randomization parameters active for the current episode."""
        return self._episode

    @property
    def base_table_geom_z(self) -> float:
        """Unperturbed MuJoCo world Z center of the tabletop geom."""
        return self._base_table_geom_z

    @property
    def current_table_geom_z(self) -> float:
        """Current episode's MuJoCo world Z center of the tabletop geom."""
        return float(self.inner.model.geom_pos[self._table_geom_id, 2])

    @property
    def rest_z(self) -> float:
        """Current episode's world Z of the cube center resting on the tabletop."""
        return table_clearance_z(self.inner.model, self._sim_cfg.table_top_geom, self._obj_cfg.side_m / 2.0)

    def reset(self, rng: np.random.Generator) -> RobotState:
        """Sample episode dynamics, apply scaled actuator stiffness and table jitter, and reset wrappers."""
        d = self._dyn_cfg
        kp_scale = float(rng.uniform(*d.kp_scale_range))
        delay_steps = int(rng.integers(d.delay_steps_range[0], d.delay_steps_range[1] + 1))
        cube_mass_kg = float(rng.uniform(*d.cube_mass_range_kg))
        table_z_offset = float(rng.uniform(-d.table_z_jitter_m, d.table_z_jitter_m)) if d.table_z_jitter_m > 0 else 0.0

        self.inner.model.geom_pos[self._table_geom_id, 2] = self._base_table_geom_z + table_z_offset
        self._arm.delay_steps = delay_steps
        self._state = self._arm.reset(rng)
        self._apply_scaled_kp(kp_scale)
        self._episode = SampledEpisodeDynamics(
            kp_scale=kp_scale,
            stiction_scale=float(self._servo._scale),
            delay_steps=delay_steps,
            cube_mass_kg=cube_mass_kg,
            table_z_offset_m=table_z_offset,
        )
        return self._state

    def sync_to_pose(self, q_full: np.ndarray) -> RobotState:
        """Teleport MuJoCo and servo/delay queues cleanly to `q_full` (for replay or hover-start resets)."""
        q = np.asarray(q_full, dtype=float).copy()
        n = self.inner.ids.n_arm
        self.inner.data.qpos[self.inner.ids.qpos_adr] = q
        self.inner.data.qvel[self.inner.ids.dof_adr] = 0.0
        self.inner.data.ctrl[self.inner.ids.actuator_ids] = q
        self.inner._q_cmd = q.copy()
        mujoco.mj_forward(self.inner.model, self.inner.data)
        self._servo._command = q[:n].copy()
        self._servo._goal = q[:n].copy()
        self._servo._target = q[:n].copy()
        self._servo._inner_cmd = q.copy()
        self._servo._q = q.copy()
        self._arm._queue.clear()
        for _ in range(self._arm.delay_steps):
            self._arm._queue.append(np.zeros(n))
        self._arm._pending = np.zeros(n)
        self._arm._prev_q = q.copy()
        self._state = RobotState(qpos=q, qvel=np.zeros_like(q), q_cmd=q.copy(), tcp_pos=self._arm._fk.forward(q))
        return self._state

    def joint_limits(self) -> JointLimits:
        """Arm joint limits exposed by the servo wrapper."""
        return self._arm.joint_limits()

    def apply_delta(self, delta_arm_rad: np.ndarray) -> None:
        """Queue one arm command increment through delay and stiction effects."""
        self._arm.apply_delta(delta_arm_rad)

    def apply_gripper_delta(self, delta_rad: float) -> None:
        """Advance the moving jaw directly on the underlying MuJoCo backend."""
        self.inner.apply_gripper_delta(delta_rad)

    def set_gripper_rad(self, target_rad: float, max_step_rad: float) -> None:
        """Move the gripper command toward `target_rad` within `max_step_rad`."""
        current = float(self.inner._q_cmd[self.inner.ids.n_arm])
        delta = float(np.clip(target_rad - current, -max_step_rad, max_step_rad))
        self.inner.apply_gripper_delta(delta)

    def step(self) -> RobotState:
        """Advance one 30 Hz control period and return sensed robot state."""
        self._state = self._arm.step()
        return self._state

    def place_object(self, p_s: np.ndarray, yaw_rad: float, mass_kg: float | None = None) -> None:
        """Place the cube at `p_s` with `yaw_rad` and episode (or explicit) mass."""
        mass = self._episode.cube_mass_kg if mass_kg is None else float(mass_kg)
        self.inner.place_object(p_s, yaw_rad, mass)

    def grasp_state(self) -> GraspState:
        """Return privileged object/contact state paired with sensed arm kinematics."""
        state = self.inner.grasp_state()
        if self._state is None:
            return state
        self._scratch.qpos[self.inner.ids.qpos_adr] = self._state.qpos
        mujoco.mj_kinematics(self.inner.model, self._scratch)
        site = self.inner.ids.tcp_site
        rot = self._scratch.site_xmat[site].reshape(3, 3)
        pinch = self._scratch.site_xpos[site] + rot @ self._p_b
        return replace(state, robot=self._state, p_pinch=pinch)

    def close(self) -> None:
        """Release underlying MuJoCo resources."""
        self._arm.close()

    def __getattr__(self, name: str) -> Any:
        """Forward remaining read-only attributes (e.g. `pan_axis_xy`, `object_mass_kg`) to inner backend."""
        return getattr(self.inner, name)

    def _load_calibration(self) -> ActuatorCalibration | None:
        """Load base actuator calibration when enabled."""
        if not self._dyn_cfg.use_actuator_calibration:
            return None
        return ActuatorCalibration.load(resolve_project_path(self._dyn_cfg.calibration_path))

    def _build_servo_wrapper(self) -> ServoEffectsBackend:
        """Create `ServoEffectsBackend` configured from `RealPickPlaceDynamicsConfig`."""
        d = self._dyn_cfg
        if self._base_cal is not None:
            params = StictionParams.from_calibration(self._base_cal, self._sim_cfg.arm_joints)
        else:
            zeros = np.zeros(len(self._sim_cfg.arm_joints), dtype=float)
            params = StictionParams(zeros, zeros)
        servo_cfg = ServoEffectsConfig(
            stiction=d.enable_stiction,
            stiction_scale_range=d.stiction_scale_range,
            stiction_transition_ratio=d.stiction_transition_ratio,
            relative_clip_rad=d.relative_clip_rad,
        )
        return ServoEffectsBackend(self.inner, params, servo_cfg, GravityTorqueModel(self.inner.model, self.inner.ids))

    def _build_perturbation_wrapper(self) -> PerturbedBackend:
        """Create `PerturbedBackend` with STS3215 quantization and controllable per-episode delay."""
        d = self._dyn_cfg
        fk = PositionIKSolver(self.inner.model, self.inner.ids, self._sim_cfg, IKConfig())
        pert_cfg = PerturbationConfig(
            delay_steps=d.nominal_delay_steps,
            quantization_rad=d.quantization_rad,
            randomize_delay=False,
        )
        return PerturbedBackend(self._servo, pert_cfg, self._sim_cfg.control_dt, fk)

    def _apply_scaled_kp(self, kp_scale: float) -> None:
        """Apply `kp_scale * base_cal` to MuJoCo actuators after inner reset."""
        if self._base_cal is None:
            return
        scaled = ActuatorCalibration(
            joints=tuple(
                replace(j, kp_nm_per_rad=j.kp_nm_per_rad * kp_scale if j.kp_nm_per_rad is not None else None)
                for j in self._base_cal.joints
            ),
            source=self._base_cal.source,
        )
        scaled.apply(self.inner.model, self._sim_cfg)
