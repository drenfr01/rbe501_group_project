"""Position-only damped least-squares inverse kinematics for the SO-101 gripper site."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import mujoco
import numpy as np

from rbe_501_so101.core.config import SimConfig
from rbe_501_so101.core.types import JointLimits
from rbe_501_so101.kinematics.config import PAN_PROBE_RAD as PAN_PROBE_RAD
from rbe_501_so101.kinematics.config import IKConfig
from rbe_501_so101.kinematics.model_indices import ModelIndices

CARTESIAN_DIM = 3
PAN_INDEX = 0
POSTURE_SLICE = slice(1, 4)


def wrapped_angle_delta(start: float, end: float) -> float:
    """Smallest signed change from `start` to `end`, wrapped into (-pi, pi]."""
    return float(((end - start + np.pi) % (2 * np.pi)) - np.pi)


@dataclass(frozen=True)
class IKResult:
    """Outcome of an IK solve: full joint vector (arm + gripper), error, iterations."""

    q: np.ndarray
    error_m: float
    iterations: int
    tolerance_m: float

    def converged(self) -> bool:
        """Return True if the residual position error is within the solver tolerance."""
        return self.error_m < self.tolerance_m


class PositionIKSolver:
    """Solves world XYZ targets for the arm joints on a scratch kinematic state.

    `solve` first iterates from the caller's start pose, then restarts from
    seed postures with the pan joint aimed at the target (front or back), and
    returns the best result. Orientation is unconstrained, the gripper angle
    is left unchanged, and physics is never advanced.

    Pan-aiming assumes the mount faces world +x at pan = 0, which matches the
    current `robot_mount` placement.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        ids: ModelIndices,
        sim_cfg: SimConfig,
        cfg: IKConfig,
        joint_limits: JointLimits | None = None,
    ) -> None:
        self._model = model
        self._ids = ids
        self._cfg = cfg
        self._data = mujoco.MjData(model)
        self._arm_range = (
            np.column_stack([joint_limits.lower, joint_limits.upper])
            if joint_limits is not None
            else model.jnt_range[ids.arm_joint_ids].copy()
        )
        self._jac = np.zeros((CARTESIAN_DIM, model.nv))
        self._axis_xy = self._pan_axis_xy(sim_cfg.radial_axis_joint)
        self._pan_sign = self._measure_pan_sign(np.deg2rad(sim_cfg.initial_deg))

    @property
    def arm_range(self) -> np.ndarray:
        """Arm joint lower/upper bounds `(n_arm, 2)` in radians."""
        return self._arm_range.copy()

    @classmethod
    def from_config(cls, sim_cfg: SimConfig, cfg: IKConfig) -> Self:
        """Build a solver with its own copy of the configured model."""
        model = mujoco.MjModel.from_xml_path(str(sim_cfg.model_path))
        return cls(model, ModelIndices.from_model(model, sim_cfg), sim_cfg, cfg)

    def forward(self, q: np.ndarray) -> np.ndarray:
        """Return the gripper-site world position for a full joint vector."""
        self._data.qpos[self._ids.qpos_adr] = q
        mujoco.mj_kinematics(self._model, self._data)
        return self._data.site_xpos[self._ids.tcp_site].copy()

    def solve(self, target: np.ndarray, q_init: np.ndarray) -> IKResult:
        """Return the first converged (or else the best) solution over all starts."""
        best: IKResult | None = None
        for start in self._starts(target, np.asarray(q_init, dtype=float)):
            result = self.solve_from(target, start)
            if best is None or result.error_m < best.error_m:
                best = result
            if best.converged():
                break
        return best

    def joint_goal(self, target: np.ndarray, q_init: np.ndarray) -> np.ndarray:
        """Arm joint angles of the best solution (the `JointGoalSolver` protocol)."""
        return self.solve(target, q_init).q[: self._ids.n_arm].copy()

    def solve_from(self, target: np.ndarray, q_init: np.ndarray) -> IKResult:
        """Iterate damped least squares from a single start pose."""
        q = np.asarray(q_init, dtype=float).copy()
        error = target - self.forward(q)
        iteration = 0
        while np.linalg.norm(error) >= self._cfg.tolerance_m and iteration < self._cfg.max_iterations:
            q = self._update(q, error)
            error = target - self.forward(q)
            iteration += 1
        return IKResult(
            q=q,
            error_m=float(np.linalg.norm(error)),
            iterations=iteration,
            tolerance_m=self._cfg.tolerance_m,
        )

    def _starts(self, target: np.ndarray, q_init: np.ndarray) -> Iterator[np.ndarray]:
        """The caller's pose, then every (seed posture, pan candidate) pair."""
        yield q_init
        for posture in self._cfg.seed_postures_deg:
            for pan in self._pan_candidates(target):
                start = q_init.copy()
                start[PAN_INDEX] = pan
                start[POSTURE_SLICE] = np.deg2rad(posture)
                yield start

    def _pan_candidates(self, target: np.ndarray) -> list[float]:
        """Pan angles facing the target directly or from behind, within limits."""
        offset = np.asarray(target)[:2] - self._axis_xy
        facing = self._pan_sign * float(np.arctan2(offset[1], offset[0]))
        low, high = self._arm_range[PAN_INDEX]
        return [p for p in (facing, facing + np.pi, facing - np.pi) if low <= p <= high]

    def _update(self, q: np.ndarray, error: np.ndarray) -> np.ndarray:
        """One clipped damped-least-squares step on the arm joints."""
        mujoco.mj_comPos(self._model, self._data)
        mujoco.mj_jacSite(self._model, self._data, self._jac, None, self._ids.tcp_site)
        jac = self._jac[:, self._ids.arm_dof_adr]
        damping = self._cfg.damping**2 * np.eye(CARTESIAN_DIM)
        dq = self._cfg.step_gain * jac.T @ np.linalg.solve(jac @ jac.T + damping, error)
        dq = np.clip(dq, -self._cfg.max_step_rad, self._cfg.max_step_rad)
        n_arm = self._ids.n_arm
        q[:n_arm] = np.clip(q[:n_arm] + dq, self._arm_range[:, 0], self._arm_range[:, 1])
        return q

    def _pan_axis_xy(self, joint_name: str) -> np.ndarray:
        """World XY of the pan axis at the model's reference pose."""
        mujoco.mj_kinematics(self._model, self._data)
        return self._data.xanchor[self._model.joint(joint_name).id][:2].copy()

    def _measure_pan_sign(self, home: np.ndarray) -> float:
        """+1 if positive pan rotates the TCP counter-clockwise about +z, else -1."""
        azimuths = [self._tcp_azimuth(home, pan) for pan in (0.0, PAN_PROBE_RAD)]
        return float(np.sign(wrapped_angle_delta(azimuths[0], azimuths[1])))

    def _tcp_azimuth(self, home: np.ndarray, pan: float) -> float:
        """Azimuth of the TCP about the pan axis at the given pan angle."""
        q = home.copy()
        q[PAN_INDEX] = pan
        offset = self.forward(q)[:2] - self._axis_xy
        return float(np.arctan2(offset[1], offset[0]))
