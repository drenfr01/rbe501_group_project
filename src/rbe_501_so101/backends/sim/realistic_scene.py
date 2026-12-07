"""Multi-cube realistic MuJoCo backend with calibrated servo stiction, delay, and table jitter (Layer 2)."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import mujoco
import numpy as np

from rbe_501_so101.backends.sim.scene_backend import DEFAULT_MAX_GRIPPER_STEP_RAD, MujocoSceneBackend
from rbe_501_so101.core.calibration_models import (
    CALIBRATION_SCHEMA_VERSION,
    ActuatorCalibrationModel,
    JointActuatorCalibration,
)
from rbe_501_so101.core.config import (
    ContactSolverConfig,
    GripperConfig,
    PerturbationConfig,
    ServoEffectsConfig,
    SimConfig,
    resolve_project_path,
)
from rbe_501_so101.core.geometry import FramePose
from rbe_501_so101.core.protocols import ForwardKinematics
from rbe_501_so101.core.types import GraspState, JointLimits, ObjectSpec, ObjectState, RobotState
from rbe_501_so101.kinematics.config import IKConfig
from rbe_501_so101.kinematics.gravity import GravityTorqueModel
from rbe_501_so101.kinematics.ik import PositionIKSolver

KP_GAIN_COL = 0
KP_BIAS_COL = 1
KV_BIAS_COL = 2


class _EnvConfigLike(Protocol):
    """Minimal environment config needed to build a shifted-table multi-cube scene."""

    @property
    def cube_side_m(self) -> float: ...

    def sim_config(self, *, parked_bodies: tuple[str, ...] = ("cube",)) -> SimConfig: ...


class _DynamicsConfigLike(Protocol):
    """Minimal dynamics randomization config accepted by `RealisticSceneBackend`."""

    @property
    def kp_scale_range(self) -> tuple[float, float]: ...
    @property
    def stiction_scale_range(self) -> tuple[float, float]: ...
    @property
    def stiction_transition_ratio(self) -> float: ...
    @property
    def delay_steps_range(self) -> tuple[int, int]: ...
    @property
    def relative_clip_rad(self) -> float | None: ...
    @property
    def quantization_rad(self) -> float: ...
    @property
    def cube_mass_range_kg(self) -> tuple[float, float]: ...
    @property
    def table_z_jitter_m(self) -> float: ...
    @property
    def enable_stiction(self) -> bool: ...
    @property
    def use_actuator_calibration(self) -> bool: ...
    @property
    def calibration_path(self) -> str: ...
    @property
    def nominal_kp_scale(self) -> float: ...
    @property
    def nominal_stiction_scale(self) -> float: ...
    @property
    def nominal_delay_steps(self) -> int: ...


@dataclass(frozen=True)
class SampledSceneDynamics:
    """Realized per-episode dynamics for logging and analysis."""

    kp_scale: float
    stiction_scale: float
    delay_steps: int
    cube_mass_kg: float
    table_z_offset_m: float


class _ServoLayer:
    """Internal STS3215 stiction hysteresis + relative goal clip decorator (Layer 2 self-contained)."""

    def __init__(
        self,
        inner: MujocoSceneBackend,
        half_band: np.ndarray,
        load_slope: np.ndarray,
        cfg: ServoEffectsConfig,
        gravity: GravityTorqueModel,
    ) -> None:
        self.inner = inner
        self._half_band_base = half_band
        self._load_slope = load_slope
        self._has_slope = bool(np.any(load_slope != 0.0))
        self._cfg = cfg
        self._gravity = gravity
        self.scale = 1.0
        n = inner.ids.n_arm
        self._command = np.zeros(n, dtype=float)
        self._goal = np.zeros(n, dtype=float)
        self._target = np.zeros(n, dtype=float)
        self._inner_cmd = np.zeros(n + 1, dtype=float)
        self._q = np.zeros(n + 1, dtype=float)

    @property
    def command(self) -> np.ndarray:
        """Controller's commanded arm + gripper vector."""
        return np.append(self._command, self._inner_cmd[len(self._command) :])

    def reset(self, rng: np.random.Generator) -> RobotState:
        """Reset inner scene and sample stiction scale."""
        state = self.inner.reset(rng)
        self.scale = float(rng.uniform(*self._cfg.stiction_scale_range))
        self._sync_buffers(state)
        return self._observe(state)

    def sync_to_pose(self, q_full: np.ndarray) -> RobotState:
        """Teleport inner scene and align servo hysteresis buffers to `q_full`."""
        state = self.inner.sync_to_pose(q_full)
        self._sync_buffers(state)
        return self._observe(state)

    def apply_delta(self, delta_arm_rad: np.ndarray) -> None:
        """Integrate arm delta within inner joint limits."""
        lim = self.inner.joint_limits()
        self._command = np.clip(self._command + np.asarray(delta_arm_rad, dtype=float), lim.lower, lim.upper)

    def step(self) -> RobotState:
        """Advance inner scene with clipped + stiction-filtered servo goal."""
        self._goal = self._servo_goal()
        self.inner.apply_delta(self._goal - self._inner_cmd[: len(self._goal)])
        return self._observe(self.inner.step())

    def _sync_buffers(self, state: RobotState) -> None:
        n = self.inner.ids.n_arm
        self._command = state.q_cmd[:n].copy()
        self._goal = self._command.copy()
        self._target = self._command.copy()

    def _servo_goal(self) -> np.ndarray:
        n = len(self._command)
        target = self._command
        if self._cfg.relative_clip_rad is not None:
            clip = self._cfg.relative_clip_rad
            target = np.clip(target, self._q[:n] - clip, self._q[:n] + clip)
        if not self._cfg.stiction:
            return target.copy()
        band = self._half_band_base
        if self._has_slope:
            band = band + self._load_slope * np.abs(self._gravity.torque(self._q))
        goal = _hysteresis(self._goal, self._target, target, self.scale * band, self._cfg.stiction_transition_ratio)
        self._target = target.copy()
        return goal

    def _observe(self, state: RobotState) -> RobotState:
        self._inner_cmd = state.q_cmd.copy()
        self._q = state.qpos.copy()
        return RobotState(qpos=state.qpos, qvel=state.qvel, q_cmd=self.command, tcp_pos=state.tcp_pos)


class _DelayQuantLayer:
    """Internal whole-step command delay + encoder quantization wrapper."""

    def __init__(self, inner: _ServoLayer, cfg: PerturbationConfig, dt: float, fk: ForwardKinematics) -> None:
        self.inner = inner
        self._cfg = cfg
        self._dt = dt
        self._fk = fk
        self.delay_steps = cfg.delay_steps
        self._queue: deque[np.ndarray] = deque()
        self._pending = np.zeros(0, dtype=float)
        self._prev_q: np.ndarray | None = None

    def reset(self, rng: np.random.Generator) -> RobotState:
        state = self.inner.reset(rng)
        n = self.inner.inner.ids.n_arm
        self._queue = deque(np.zeros(n, dtype=float) for _ in range(self.delay_steps))
        self._pending = np.zeros(n, dtype=float)
        self._prev_q = None
        return self._perturb(state)

    def sync_to_pose(self, q_full: np.ndarray) -> RobotState:
        state = self.inner.sync_to_pose(q_full)
        q = state.qpos.copy()
        n = self.inner.inner.ids.n_arm
        self._queue = deque(np.zeros(n, dtype=float) for _ in range(self.delay_steps))
        self._pending = np.zeros(n, dtype=float)
        self._prev_q = q.copy()
        return RobotState(qpos=q, qvel=np.zeros_like(q), q_cmd=state.q_cmd.copy(), tcp_pos=self._fk.forward(q))

    @property
    def command(self) -> np.ndarray:
        """Latest issued command including queued and pending deltas."""
        cmd = self._issued_command(self.inner.command)
        n = len(self._pending)
        if n > 0:
            lim = self.inner.inner.joint_limits()
            cmd[:n] = np.clip(cmd[:n] + self._pending, lim.lower, lim.upper)
        return cmd

    def apply_delta(self, delta_arm_rad: np.ndarray) -> None:
        self._pending = self._pending + np.asarray(delta_arm_rad, dtype=float)

    def step(self) -> RobotState:
        self._queue.append(self._pending)
        self._pending = np.zeros_like(self._pending)
        self.inner.apply_delta(self._queue.popleft())
        return self._perturb(self.inner.step())

    def _perturb(self, state: RobotState) -> RobotState:
        q_cmd = self._issued_command(state.q_cmd)
        if self._cfg.quantization_rad <= 0.0:
            return RobotState(qpos=state.qpos, qvel=state.qvel, q_cmd=q_cmd, tcp_pos=state.tcp_pos)
        q = np.round(state.qpos / self._cfg.quantization_rad) * self._cfg.quantization_rad
        qvel = np.zeros_like(q) if self._prev_q is None else (q - self._prev_q) / self._dt
        self._prev_q = q
        return RobotState(qpos=q, qvel=qvel, q_cmd=q_cmd, tcp_pos=self._fk.forward(q))

    def _issued_command(self, inner_cmd: np.ndarray) -> np.ndarray:
        if not self._queue:
            return inner_cmd.copy()
        lim = self.inner.inner.joint_limits()
        cmd = inner_cmd.copy()
        n = len(lim.lower)
        cmd[:n] = np.clip(cmd[:n] + np.sum(self._queue, axis=0), lim.lower, lim.upper)
        return cmd


class RealisticSceneBackend:
    """Multi-cube `SimWorldBackend` adding hardware-identified stiction, delay, stiffness, and jitter."""

    def __init__(
        self,
        env_cfg: _EnvConfigLike,
        dyn_cfg: _DynamicsConfigLike,
        object_specs: tuple[ObjectSpec, ...] | None = None,
        gripper_cfg: GripperConfig = GripperConfig(),
        contact_cfg: ContactSolverConfig = ContactSolverConfig(),
        render_mode: str | None = None,
        max_gripper_step_rad: float = DEFAULT_MAX_GRIPPER_STEP_RAD,
    ) -> None:
        self._env_cfg = env_cfg
        self._dyn_cfg = dyn_cfg
        self._sim_cfg = env_cfg.sim_config(parked_bodies=())
        self._gripper_cfg = gripper_cfg
        specs = object_specs if object_specs is not None else (ObjectSpec("cube_0", side_m=env_cfg.cube_side_m),)
        self._specs = specs
        self.inner = MujocoSceneBackend(
            self._sim_cfg,
            gripper_cfg,
            object_specs=specs,
            contact_cfg=contact_cfg,
            render_mode=render_mode,
            max_gripper_step_rad=max_gripper_step_rad,
        )
        self._table_geom_id = int(self.inner.model.geom(self._sim_cfg.table_top_geom).id)
        self._base_table_geom_z = float(self.inner.model.geom_pos[self._table_geom_id, 2])
        self._base_cal = self._load_calibration()
        self._servo = self._build_servo_layer()
        fk = PositionIKSolver(self.inner.model, self.inner.ids, self._sim_cfg, IKConfig())
        pert_cfg = PerturbationConfig(
            delay_steps=dyn_cfg.nominal_delay_steps,
            quantization_rad=dyn_cfg.quantization_rad,
            randomize_delay=False,
        )
        self._arm = _DelayQuantLayer(self._servo, pert_cfg, self._sim_cfg.control_dt, fk)
        self._scratch = mujoco.MjData(self.inner.model)
        self._state: RobotState | None = None
        self._episode = SampledSceneDynamics(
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
        """Underlying MuJoCo data."""
        return self.inner.data

    @property
    def ids(self):
        """Cached joint/actuator/site index mapping."""
        return self.inner.ids

    @property
    def command(self) -> np.ndarray:
        """Current controller command vector (arm joints, then gripper) for `SimJointBus` compatibility."""
        cmd = self._arm.command.copy()
        cmd[self.inner.ids.n_arm] = self.inner.command[self.inner.ids.n_arm]
        return cmd

    @property
    def episode_dynamics(self) -> SampledSceneDynamics:
        """Sampled domain-randomization parameters active for the current episode."""
        return self._episode

    @property
    def max_gripper_step_rad(self) -> float:
        """Maximum gripper step per control period (rad)."""
        return self.inner.max_gripper_step_rad

    @property
    def object_ids(self) -> tuple[str, ...]:
        """IDs of all manipulable objects in this scene."""
        return self.inner.object_ids

    def rest_z_for(self, object_id: str) -> float:
        """Current episode's tabletop resting center Z (m) for `object_id`."""
        return self.inner.rest_z_for(object_id)

    def reset(self, rng: np.random.Generator) -> RobotState:
        """Sample episode dynamics, apply scaled stiffness and table jitter, and reset wrappers."""
        d = self._dyn_cfg
        kp_scale = float(rng.uniform(*d.kp_scale_range))
        delay_steps = int(rng.integers(d.delay_steps_range[0], d.delay_steps_range[1] + 1))
        cube_mass_kg = float(rng.uniform(*d.cube_mass_range_kg))
        table_z_offset = float(rng.uniform(-d.table_z_jitter_m, d.table_z_jitter_m)) if d.table_z_jitter_m > 0 else 0.0

        self.inner.model.geom_pos[self._table_geom_id, 2] = self._base_table_geom_z + table_z_offset
        self._arm.delay_steps = delay_steps
        self._state = self._arm.reset(rng)
        self._apply_scaled_kp(kp_scale)
        self._episode = SampledSceneDynamics(
            kp_scale=kp_scale,
            stiction_scale=float(self._servo.scale),
            delay_steps=delay_steps,
            cube_mass_kg=cube_mass_kg,
            table_z_offset_m=table_z_offset,
        )
        return self._state

    def sync_to_pose(self, q_full: np.ndarray) -> RobotState:
        """Teleport MuJoCo and servo/delay queues cleanly to `q_full`."""
        self._state = self._arm.sync_to_pose(q_full)
        return self._state

    def joint_limits(self) -> JointLimits:
        """Arm joint limits in radians."""
        return self.inner.joint_limits()

    def gripper_limits_rad(self) -> tuple[float, float]:
        """Gripper limits in sim radians."""
        return self.inner.gripper_limits_rad()

    def apply_delta(self, delta_arm_rad: np.ndarray) -> None:
        """Queue one arm command increment through delay and stiction effects."""
        self._arm.apply_delta(delta_arm_rad)

    def apply_gripper_delta(self, delta_rad: float) -> None:
        """Advance moving jaw directly on the underlying MuJoCo scene."""
        self.inner.apply_gripper_delta(delta_rad)

    def set_gripper_rad(self, target_rad: float, max_step_rad: float | None = None) -> None:
        """Advance gripper toward `target_rad` within `max_step_rad`."""
        self.inner.set_gripper_rad(target_rad, max_step_rad)

    def step(self) -> RobotState:
        """Advance one 30 Hz control period and return sensed robot state."""
        self._state = self._arm.step()
        return self._state

    def place_objects(self, placements: Mapping[str, tuple[np.ndarray, float, float]]) -> None:
        """Place multiple named objects at rest."""
        self.inner.place_objects(placements)

    def object_state(self, object_id: str) -> ObjectState:
        """Return world-frame `ObjectState` of `object_id`."""
        return self.inner.object_state(object_id)

    def object_pose(self, object_id: str) -> FramePose:
        """Return world-frame `FramePose` of `object_id`."""
        return self.inner.object_pose(object_id)

    def object_poses(self) -> dict[str, FramePose]:
        """Return world-frame `FramePose` for all tracked scene objects."""
        return self.inner.object_poses()

    def object_velocity(self, object_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return world-frame `(linear, angular)` velocity for `object_id`."""
        return self.inner.object_velocity(object_id)

    def grasp_state(self, object_id: str = "cube_0") -> GraspState:
        """Return object/contact state paired with sensed arm kinematics."""
        state = self.inner.grasp_state(object_id)
        if self._state is None:
            return state
        self._scratch.qpos[self.inner.ids.qpos_adr] = self._state.qpos
        mujoco.mj_kinematics(self.inner.model, self._scratch)
        site = self.inner.ids.tcp_site
        rot = self._scratch.site_xmat[site].reshape(3, 3)
        side = next(s.side_m for s in self._specs if s.object_id == object_id)
        p_b = np.asarray(self._gripper_cfg.pinch_point_b(side), dtype=float)
        pinch = self._scratch.site_xpos[site] + rot @ p_b
        return replace(state, robot=self._state, p_pinch=pinch)

    def is_stacked_stable(
        self,
        top_id: str,
        bottom_id: str,
        *,
        xy_tol_m: float = 0.006,
        z_tol_m: float = 0.003,
        speed_tol: float = 0.02,
        tilt_tol_rad: float = 0.15,
    ) -> bool:
        """Delegate stacking stability check to inner `MujocoSceneBackend`."""
        return self.inner.is_stacked_stable(
            top_id,
            bottom_id,
            xy_tol_m=xy_tol_m,
            z_tol_m=z_tol_m,
            speed_tol=speed_tol,
            tilt_tol_rad=tilt_tol_rad,
        )

    def close(self) -> None:
        """Release MuJoCo resources."""
        self.inner.close()

    def _load_calibration(self) -> ActuatorCalibrationModel | None:
        if not self._dyn_cfg.use_actuator_calibration:
            return None
        path = resolve_project_path(self._dyn_cfg.calibration_path)
        if not path.is_file():
            return None
        return _load_actuator_model(path)

    def _build_servo_layer(self) -> _ServoLayer:
        d = self._dyn_cfg
        arm_joints = self._sim_cfg.arm_joints
        if self._base_cal is not None:
            entries = {e.joint: e for e in self._base_cal.joints}
            band = np.array([getattr(entries.get(j), "stiction_half_band_rad", None) or 0.0 for j in arm_joints], dtype=float)
            slope = np.array([getattr(entries.get(j), "stiction_load_slope_rad_per_nm", None) or 0.0 for j in arm_joints], dtype=float)
        else:
            band = np.zeros(len(arm_joints), dtype=float)
            slope = np.zeros(len(arm_joints), dtype=float)
        servo_cfg = ServoEffectsConfig(
            stiction=d.enable_stiction,
            stiction_scale_range=d.stiction_scale_range,
            stiction_transition_ratio=d.stiction_transition_ratio,
            relative_clip_rad=d.relative_clip_rad,
        )
        return _ServoLayer(self.inner, band, slope, servo_cfg, GravityTorqueModel(self.inner.model, self.inner.ids))

    def _apply_scaled_kp(self, kp_scale: float) -> None:
        if self._base_cal is None:
            return
        for entry in self._base_cal.joints:
            if entry.kp_nm_per_rad is not None:
                act_id = int(self.inner.model.actuator(entry.joint + self._sim_cfg.actuator_suffix).id)
                kp_new = float(entry.kp_nm_per_rad) * kp_scale
                kp_old = float(self.inner.model.actuator_gainprm[act_id, KP_GAIN_COL])
                self.inner.model.actuator_gainprm[act_id, KP_GAIN_COL] = kp_new
                self.inner.model.actuator_biasprm[act_id, KP_BIAS_COL] = -kp_new
                self.inner.model.actuator_biasprm[act_id, KV_BIAS_COL] *= float(np.sqrt(kp_new / kp_old))
            if entry.frictionloss_nm is not None:
                dof = int(self.inner.model.joint(entry.joint).dofadr[0])
                self.inner.model.dof_frictionloss[dof] = float(entry.frictionloss_nm)


def _load_actuator_model(path: Path) -> ActuatorCalibrationModel:
    """Read schema-v1 actuator calibration JSON into `ActuatorCalibrationModel`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return ActuatorCalibrationModel(
        joints=tuple(JointActuatorCalibration(**j) for j in data["joints"]),
        source=data.get("source", ""),
        schema=int(data.get("schema", CALIBRATION_SCHEMA_VERSION)),
        position_p_gain=data.get("position_p_gain"),
    )


def _hysteresis(
    goal: np.ndarray, prev_command: np.ndarray, command: np.ndarray, half_band: np.ndarray, ratio: float
) -> np.ndarray:
    """Smooth Dahl-type backlash hysteresis matching `ServoEffectsBackend`."""
    if ratio <= 0.0:
        return np.clip(goal, command - half_band, command + half_band)
    move = command - prev_command
    sign = np.where(move < 0.0, -1.0, 1.0)
    band = np.maximum(half_band, np.finfo(float).tiny)
    u0 = np.clip(1.0 - sign * (prev_command - goal) / band, 0.0, 2.0)
    dist, linear = np.abs(move), np.maximum(u0 - ratio, 0.0) * band
    u = np.where(dist <= linear, u0 - dist / band, np.minimum(u0, ratio) * np.exp(-(dist - linear) / (ratio * band)))
    return np.where(half_band > 0.0, command - sign * band * (1.0 - u), command)
