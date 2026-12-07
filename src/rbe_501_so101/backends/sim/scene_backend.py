"""Multi-object MuJoCo scene backend implementing `SimWorldBackend` (Layer 2)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import mujoco
import numpy as np

from rbe_501_so101.backends.sim.config import (
    DEFAULT_MAX_GRIPPER_STEP_RAD as DEFAULT_MAX_GRIPPER_STEP_RAD,
)
from rbe_501_so101.backends.sim.config import (
    FREE_DOF_DIM as FREE_DOF_DIM,
)
from rbe_501_so101.backends.sim.config import (
    FREE_QPOS_DIM as FREE_QPOS_DIM,
)
from rbe_501_so101.backends.sim.config import (
    SOLID_CUBE_INERTIA_DIVISOR as SOLID_CUBE_INERTIA_DIVISOR,
)
from rbe_501_so101.backends.sim.grasp_model import FIXED_PAD_GEOM, MOVING_PAD_GEOM, build_multi_cube_grasp_model
from rbe_501_so101.core.config import (
    ContactSolverConfig,
    GripperConfig,
    RenderConfig,
    SimConfig,
)
from rbe_501_so101.core.geometry import FrameId, FramePose, Pose
from rbe_501_so101.core.types import GraspState, JointLimits, ObjectSpec, ObjectState, RobotState
from rbe_501_so101.kinematics.model_indices import ModelIndices, disable_body_collisions, park_body, table_clearance_z

POSITION = slice(0, 3)
QUATERNION = slice(3, 7)


@dataclass(frozen=True)
class _ObjectAddresses:
    """Cached MuJoCo indices and spec for one free-joint manipulable cube."""

    spec: ObjectSpec
    body_id: int
    geom_id: int
    qpos_adr: int
    dof_adr: int
    rest_z: float


def cube_inertia(mass_kg: float, side_m: float) -> np.ndarray:
    """Principal inertia of a solid cube: I = m s^2 / 6 about each axis."""
    return np.full(3, mass_kg * side_m**2 / SOLID_CUBE_INERTIA_DIVISOR)


def yaw_quaternion(yaw_rad: float) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation by `yaw_rad` about world +Z."""
    half = yaw_rad / 2.0
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=float)


class MujocoSceneBackend:
    """Multi-cube MuJoCo backend implementing `core.protocols.SimWorldBackend`."""

    def __init__(
        self,
        sim_cfg: SimConfig = SimConfig(parked_bodies=()),
        gripper_cfg: GripperConfig = GripperConfig(),
        object_specs: tuple[ObjectSpec, ...] = (ObjectSpec("cube_0", side_m=0.0254),),
        contact_cfg: ContactSolverConfig = ContactSolverConfig(),
        render_mode: str | None = None,
        render_cfg: RenderConfig = RenderConfig(),
        max_gripper_step_rad: float = DEFAULT_MAX_GRIPPER_STEP_RAD,
    ) -> None:
        self._sim_cfg = sim_cfg
        self._gripper_cfg = gripper_cfg
        self._object_specs = object_specs
        self._render_mode = render_mode
        self._render_cfg = render_cfg
        self._max_gripper_step_rad = float(max_gripper_step_rad)
        self.model = build_multi_cube_grasp_model(sim_cfg, gripper_cfg, object_specs, contact_cfg)
        self.data = mujoco.MjData(self.model)
        self._scratch = mujoco.MjData(self.model)
        self._ids = ModelIndices.from_model(self.model, sim_cfg)
        self._apply_torque_caps()
        self._park_legacy_cube_if_present()
        self._limits = self._read_arm_limits()
        self._gripper_range = self.model.jnt_range[self._ids.joint_ids[self._ids.n_arm]].copy()
        self._home = np.deg2rad(np.asarray(sim_cfg.initial_deg, dtype=float))
        self._q_cmd = self._home.copy()
        self._pads = frozenset(self.model.geom(name).id for name in (FIXED_PAD_GEOM, MOVING_PAD_GEOM))
        self._objects = self._cache_objects(object_specs)
        self._default_side = object_specs[0].side_m
        self._p_b = np.asarray(gripper_cfg.pinch_point_b(self._default_side), dtype=float)
        self._pan_axis_xy = self._read_pan_axis_xy()
        self._renderer: mujoco.Renderer | None = None

    @property
    def ids(self) -> ModelIndices:
        """Cached joint/actuator/site index mapping."""
        return self._ids

    @property
    def command(self) -> np.ndarray:
        """Current commanded joint angles (arm joints, then gripper), as a copy."""
        return self._q_cmd.copy()

    @property
    def object_ids(self) -> tuple[str, ...]:
        """Ordered IDs of all manipulable cubes in the scene."""
        return tuple(self._objects.keys())

    @property
    def pan_axis_xy(self) -> np.ndarray:
        """World XY of the shoulder-pan axis."""
        return self._pan_axis_xy

    @property
    def max_gripper_step_rad(self) -> float:
        """Maximum gripper command change allowed per control step (rad)."""
        return self._max_gripper_step_rad

    def rest_z_for(self, object_id: str) -> float:
        """Current tabletop resting center Z (m) for `object_id`."""
        spec = self._require_object(object_id).spec
        return table_clearance_z(self.model, self._sim_cfg.table_top_geom, spec.side_m / 2.0)

    def reset(self, rng: np.random.Generator) -> RobotState:
        """Reset MuJoCo data and return arm to home pose."""
        del rng
        mujoco.mj_resetData(self.model, self.data)
        self._park_legacy_cube_if_present()
        self._q_cmd = self._home.copy()
        self.data.qpos[self._ids.qpos_adr] = self._q_cmd
        self.data.ctrl[self._ids.actuator_ids] = self._q_cmd
        mujoco.mj_forward(self.model, self.data)
        return self._state()

    def sync_to_pose(self, q_full: np.ndarray) -> RobotState:
        """Teleport joints, commands, and zero velocities cleanly to `q_full`."""
        q = np.asarray(q_full, dtype=float).copy()
        self.data.qpos[self._ids.qpos_adr] = q
        self.data.qvel[self._ids.dof_adr] = 0.0
        self.data.ctrl[self._ids.actuator_ids] = q
        self._q_cmd = q.copy()
        mujoco.mj_forward(self.model, self.data)
        return self._state()

    def apply_delta(self, delta_arm_rad: np.ndarray) -> None:
        """Integrate a relative arm command and clip to joint limits."""
        n = self._ids.n_arm
        self._q_cmd[:n] = np.clip(self._q_cmd[:n] + delta_arm_rad, self._limits.lower, self._limits.upper)

    def apply_gripper_delta(self, delta_rad: float) -> None:
        """Integrate a relative gripper command and clip to jaw limits."""
        n = self._ids.n_arm
        self._q_cmd[n] = float(np.clip(self._q_cmd[n] + delta_rad, *self._gripper_range))

    def set_gripper_rad(self, target_rad: float, max_step_rad: float | None = None) -> None:
        """Advance the gripper command toward `target_rad` within `max_step_rad`."""
        cap = self._max_gripper_step_rad if max_step_rad is None else float(max_step_rad)
        low, high = self.gripper_limits_rad()
        clamped = float(np.clip(target_rad, low, high))
        current = float(self._q_cmd[self._ids.n_arm])
        self.apply_gripper_delta(float(np.clip(clamped - current, -cap, cap)))

    def gripper_limits_rad(self) -> tuple[float, float]:
        """Safe `(lower, upper)` gripper limits in sim radians."""
        return (float(self._gripper_range[0]), float(self._gripper_range[1]))

    def step(self) -> RobotState:
        """Hold current command for one control period and return robot state."""
        self.data.ctrl[self._ids.actuator_ids] = self._q_cmd
        for _ in range(self._sim_cfg.n_substeps):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        return self._state()

    def joint_limits(self) -> JointLimits:
        """Return arm joint position limits in radians."""
        return self._limits

    def place_objects(self, placements: Mapping[str, tuple[np.ndarray, float, float]]) -> None:
        """Place multiple named objects by `(xyz_world_m, yaw_rad, mass_kg)`."""
        for obj_id, (xyz, yaw_rad, mass_kg) in placements.items():
            self._place_one(obj_id, xyz, yaw_rad, mass_kg)
        mujoco.mj_forward(self.model, self.data)

    def place_object(
        self, p_s: np.ndarray, yaw_rad: float, mass_kg: float, object_id: str | None = None
    ) -> None:
        """Convenience helper placing a single named object (defaults to first object)."""
        target_id = object_id or self._object_specs[0].object_id
        self._place_one(target_id, p_s, yaw_rad, mass_kg)
        mujoco.mj_forward(self.model, self.data)

    def object_state(self, object_id: str) -> ObjectState:
        """Return world-frame `ObjectState` for `object_id`."""
        addr = self._require_object(object_id)
        return ObjectState(
            p_s=self.data.xpos[addr.body_id].copy(),
            rest_z=self.rest_z_for(object_id),
            mass_kg=float(self.model.body_mass[addr.body_id]),
        )

    def object_pose(self, object_id: str) -> FramePose:
        """Return world-frame SE(3) `FramePose` for `object_id`."""
        addr = self._require_object(object_id)
        rot = self.data.xmat[addr.body_id].reshape(3, 3)
        pos = self.data.xpos[addr.body_id]
        return FramePose(FrameId.WORLD, Pose.of(rot, pos))

    def object_poses(self) -> dict[str, FramePose]:
        """Return world-frame `FramePose` for every tracked scene object."""
        return {obj_id: self.object_pose(obj_id) for obj_id in self._objects}

    def object_velocity(self, object_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return `(linear_vel_m_s, angular_vel_rad_s)` in world frame for `object_id`."""
        addr = self._require_object(object_id)
        qvel = self.data.qvel[addr.dof_adr : addr.dof_adr + FREE_DOF_DIM]
        return qvel[:3].copy(), qvel[3:].copy()

    def grasp_state(self, object_id: str = "cube_0") -> GraspState:
        """Return robot state, pinch point, target object state, and two-pad contact flag."""
        addr = self._require_object(object_id)
        robot = self._state()
        r_sb = self.data.site_xmat[self._ids.tcp_site].reshape(3, 3)
        p_b = np.asarray(self._gripper_cfg.pinch_point_b(addr.spec.side_m), dtype=float)
        p_pinch = robot.tcp_pos + r_sb @ p_b
        grasped = self._pads <= self._geoms_touching(addr.geom_id)
        return GraspState(robot=robot, p_pinch=p_pinch, obj=self.object_state(object_id), grasped=grasped)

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
        """True iff `top_id` rests stably upright on `bottom_id` within XY, Z, speed, and tilt tolerances."""
        top_addr = self._require_object(top_id)
        bot_addr = self._require_object(bottom_id)
        top_pose = self.object_pose(top_id)
        bot_pose = self.object_pose(bottom_id)
        xy_err = float(np.linalg.norm(top_pose.position[:2] - bot_pose.position[:2]))
        expected_z = float(bot_pose.position[2]) + 0.5 * (bot_addr.spec.side_m + top_addr.spec.side_m)
        z_err = abs(float(top_pose.position[2]) - expected_z)
        if xy_err > xy_tol_m or z_err > z_tol_m:
            return False
        min_cos = math.cos(tilt_tol_rad)
        if float(top_pose.matrix[2, 2]) < min_cos or float(bot_pose.matrix[2, 2]) < min_cos:
            return False
        for obj_id in (top_id, bottom_id):
            lin, ang = self.object_velocity(obj_id)
            if float(np.linalg.norm(lin)) > speed_tol or float(np.linalg.norm(ang)) > speed_tol * 10.0:
                return False
        return True

    def close(self) -> None:
        """Release offscreen renderer resources if created."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _require_object(self, object_id: str) -> _ObjectAddresses:
        """Resolve `_ObjectAddresses` or raise `KeyError` with known object IDs."""
        if object_id not in self._objects:
            raise KeyError(f"Unknown scene object '{object_id}'; known: {sorted(self._objects)}")
        return self._objects[object_id]

    def _place_one(self, object_id: str, xyz: np.ndarray, yaw_rad: float, mass_kg: float) -> None:
        """Update mass/inertia and teleport one object body to rest at `(xyz, yaw_rad)`."""
        addr = self._require_object(object_id)
        if abs(float(self.model.body_mass[addr.body_id]) - float(mass_kg)) > 1e-12:
            self.model.body_mass[addr.body_id] = float(mass_kg)
            self.model.body_inertia[addr.body_id] = cube_inertia(float(mass_kg), addr.spec.side_m)
            mujoco.mj_setConst(self.model, self._scratch)
        qpos = self.data.qpos[addr.qpos_adr : addr.qpos_adr + FREE_QPOS_DIM]
        qpos[POSITION] = np.asarray(xyz, dtype=float)
        qpos[QUATERNION] = yaw_quaternion(float(yaw_rad))
        self.data.qvel[addr.dof_adr : addr.dof_adr + FREE_DOF_DIM] = 0.0

    def _geoms_touching(self, geom_id: int) -> set[int]:
        """IDs of every geom currently in contact with `geom_id`."""
        touching: set[int] = set()
        for contact in self.data.contact[: self.data.ncon]:
            if contact.geom1 == geom_id:
                touching.add(int(contact.geom2))
            elif contact.geom2 == geom_id:
                touching.add(int(contact.geom1))
        return touching

    def _cache_objects(self, specs: tuple[ObjectSpec, ...]) -> dict[str, _ObjectAddresses]:
        """Cache body, geom, qpos, and dof addresses for every spawned `ObjectSpec`."""
        table_geom = self._sim_cfg.table_top_geom
        out: dict[str, _ObjectAddresses] = {}
        for spec in specs:
            body_id = int(self.model.body(spec.object_id).id)
            geom_id = int(self.model.geom(f"{spec.object_id}_geom").id)
            joint = int(self.model.body_jntadr[body_id])
            out[spec.object_id] = _ObjectAddresses(
                spec=spec,
                body_id=body_id,
                geom_id=geom_id,
                qpos_adr=int(self.model.jnt_qposadr[joint]),
                dof_adr=int(self.model.jnt_dofadr[joint]),
                rest_z=table_clearance_z(self.model, table_geom, spec.side_m / 2.0),
            )
        return out

    def _state(self) -> RobotState:
        """Snapshot of joint positions, velocities, commands, and TCP position."""
        return RobotState(
            qpos=self.data.qpos[self._ids.qpos_adr].copy(),
            qvel=self.data.qvel[self._ids.dof_adr].copy(),
            q_cmd=self._q_cmd.copy(),
            tcp_pos=self.data.site_xpos[self._ids.tcp_site].copy(),
        )

    def _apply_torque_caps(self) -> None:
        """Limit every actuated joint to the configured servo stall torque."""
        stall = self._sim_cfg.stall_torque_nm
        self.model.jnt_actfrcrange[self._ids.joint_ids] = (-stall, stall)
        self.model.jnt_actfrclimited[self._ids.joint_ids] = 1

    def _park_legacy_cube_if_present(self) -> None:
        """Disable and park the legacy `cube` body if still present in the compiled XML."""
        try:
            disable_body_collisions(self.model, "cube")
            park_body(self.model, self.data, "cube")
        except KeyError:
            return

    def _read_arm_limits(self) -> JointLimits:
        """Arm joint position ranges from the MuJoCo model."""
        arm_range = self.model.jnt_range[self._ids.arm_joint_ids]
        return JointLimits(lower=arm_range[:, 0].copy(), upper=arm_range[:, 1].copy())

    def _read_pan_axis_xy(self) -> np.ndarray:
        """World XY anchor of the shoulder-pan axis at the reference pose."""
        data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, data)
        return data.xanchor[self.model.joint(self._sim_cfg.radial_axis_joint).id][:2].copy()
