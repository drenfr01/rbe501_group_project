"""Experimental position-first IK with a cube-face jaw-axis objective."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from rbe_501_so101.core.types import JointLimits
from rbe_501_so101.kinematics.config import JawIKConfig as JawIKConfig
from rbe_501_so101.kinematics.pinch_ik import PinchIKResult, PinchIKSolver, skew


def nearest_face_axis(cube_yaw: float, bearing: float) -> np.ndarray:
    """Select the equivalent square-face normal nearest the nominal jaw direction."""
    yaw = bearing + (cube_yaw - bearing + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return np.array([np.cos(yaw), np.sin(yaw), 0.])


@dataclass(frozen=True)
class JawIKResult(PinchIKResult):
    """Report position, actual approach tilt and signed-axis alignment separately."""

    axis_error_rad: float
    jaw_cfg: JawIKConfig

    def converged(self) -> bool:
        """Require reachable position and jaw direction while limiting approach tilt."""
        return (self.error_m < self.cfg.tolerance_m
                and self.axis_error_rad < self.jaw_cfg.solve_axis_tolerance_rad
                and self.tilt_rad <= self.jaw_cfg.maximum_tilt_rad)


class JawIKSolver(PinchIKSolver):
    """Use three position and two jaw-axis constraints, with a weak approach preference."""

    def __init__(
        self,
        model,
        ids,
        cfg,
        p_b,
        cube_yaw: Callable[[], float],
        jaw_cfg: JawIKConfig = JawIKConfig(),
        joint_limits: JointLimits | None = None,
    ) -> None:
        """Keep an independent MuJoCo scratch state and an explicit oracle callback."""
        super().__init__(model, ids, cfg, p_b, joint_limits=joint_limits)
        self.cube_yaw, self.jaw_cfg = cube_yaw, jaw_cfg
        self.desired_axis: np.ndarray | None = None
        self.last_result: JawIKResult | None = None

    def solve_nominal(self, goal: np.ndarray, q_init: np.ndarray, top_down: bool = True) -> PinchIKResult:
        """Solve nominal pinch-point IK without jaw-axis orientation constraints."""
        return super().solve(goal, q_init, top_down)

    def reset_axis(self) -> None:
        """Read the initial cube orientation once for the next acquisition."""
        self.desired_axis = None
        self.last_result = None

    def axis_jacobian(self, axis: np.ndarray) -> np.ndarray:
        """d(axis)/dq = -[axis] J_omega using MuJoCo's site angular Jacobian."""
        return -skew(axis) @ self._jacobian()[:3]

    def _axis_error_rad(self, axis: np.ndarray) -> float:
        """Compute jaw-axis alignment error (3D or XY-projected horizontal heading)."""
        assert self.desired_axis is not None
        if not self.jaw_cfg.planar_axis:
            return float(np.arccos(np.clip(axis @ self.desired_axis, -1.0, 1.0)))
        xy_norm = float(np.linalg.norm(axis[:2]))
        axis_hat = axis[:2] / max(xy_norm, 1e-9)
        return float(np.arccos(np.clip(axis_hat @ self.desired_axis[:2], -1.0, 1.0)))

    def _axis_residual_and_jac(self, axis: np.ndarray, jac_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(axis_error_vec, axis_jacobian)` in 3D or normalized horizontal XY."""
        assert self.desired_axis is not None
        j_axis = -skew(axis) @ jac_w
        if not self.jaw_cfg.planar_axis:
            return self.desired_axis - axis, j_axis
        xy = axis[:2]
        norm = max(float(np.linalg.norm(xy)), 1e-9)
        hat = xy / norm
        proj = (np.eye(2) - np.outer(hat, hat)) / norm
        return self.desired_axis[:2] - hat, proj @ j_axis[:2]

    def _oriented_result(self, q: np.ndarray, goal: np.ndarray) -> JawIKResult:
        """Measure true angles with acos, including inverted approach configurations."""
        position = self.forward(q)
        rotation = self._data.site_xmat[self._ids.tcp_site].reshape(3, 3)
        axis_error = self._axis_error_rad(rotation[:, 0])
        tilt = float(np.arccos(np.clip(-rotation[2, 2], -1, 1)))
        return JawIKResult(q.copy(), float(np.linalg.norm(goal - position)), tilt,
                           True, self._cfg, axis_error, self.jaw_cfg)

    def _oriented_step(self, q: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Weighted DLS keeps Cartesian position more important than orientation."""
        position = self.forward(q)
        rotation = self._data.site_xmat[self._ids.tcp_site].reshape(3, 3)
        jac = self._jacobian()
        axis, approach = rotation[:, 0], rotation[:, 2]
        cfg = self.jaw_cfg
        axis_err, j_axis = self._axis_residual_and_jac(axis, jac[:3])
        error = np.concatenate([goal - position, cfg.axis_weight_m * axis_err,
                                cfg.approach_weight_m * (np.array([0., 0., -1.]) - approach)])
        matrix = np.vstack([jac[3:], cfg.axis_weight_m * j_axis,
                            -cfg.approach_weight_m * skew(approach) @ jac[:3]])
        delta = matrix.T @ np.linalg.solve(matrix @ matrix.T + cfg.damping**2 * np.eye(matrix.shape[0]), error)
        delta = np.clip(self._cfg.step_gain * delta, -self._cfg.max_step_rad, self._cfg.max_step_rad)
        q[:self._ids.n_arm] = np.clip(q[:self._ids.n_arm] + delta, self._arm_range[:, 0], self._arm_range[:, 1])
        return q

    def _oriented_from(self, goal: np.ndarray, start: np.ndarray) -> JawIKResult:
        """Try one initial posture without changing the commanded gripper angle."""
        q = start.copy()
        for _ in range(self.jaw_cfg.iterations):
            result = self._oriented_result(q, goal)
            if result.converged():
                return result
            q = self._oriented_step(q, goal)
        return self._oriented_result(q, goal)

    def solve(self, goal: np.ndarray, q_init: np.ndarray, top_down: bool) -> PinchIKResult:
        """Preserve free-position raising/lifting; apply the oracle objective to acquisition."""
        if not top_down:
            return super().solve(goal, q_init, False)
        seeded = self._try_seeded_oriented(goal, q_init)
        if seeded is not None:
            self.last_result = seeded
            return seeded
        nominal = super().solve(goal, q_init, True)
        self._ensure_desired_axis(nominal.q)
        candidates = [nominal.q, q_init.copy(), *self._restarts(goal, q_init)]
        best = self._best_oriented_candidate(goal, candidates)
        self.last_result = best
        return best

    def _try_seeded_oriented(self, goal: np.ndarray, q_init: np.ndarray) -> JawIKResult | None:
        """Return an immediately converged oriented solution from `q_init` when an axis is cached."""
        if self.desired_axis is None:
            return None
        seeded = self._oriented_from(goal, q_init)
        if seeded.converged() and seeded.tilt_rad <= self._cfg.tilt_tolerance_rad:
            return seeded
        return None

    def _ensure_desired_axis(self, q_nominal: np.ndarray) -> None:
        """Lazily align `desired_axis` to the cube face nearest the nominal jaw heading."""
        if self.desired_axis is not None:
            return
        _, rotation = self.tcp_pose(q_nominal)
        bearing = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        self.desired_axis = nearest_face_axis(self.cube_yaw(), bearing)

    def _best_oriented_candidate(self, goal: np.ndarray, candidates: list[np.ndarray]) -> JawIKResult:
        """Evaluate candidate seed postures until convergence or lowest normalized error."""
        best = self._oriented_from(goal, candidates[0])
        for start in candidates[1:]:
            if best.converged():
                break
            result = self._oriented_from(goal, start)
            if self._candidate_score(result) < self._candidate_score(best):
                best = result
        return best

    def _candidate_score(self, res: JawIKResult) -> float:
        """Dimensionless weighted sum of Cartesian position and jaw-axis errors."""
        return res.error_m / self._cfg.tolerance_m + res.axis_error_rad / self.jaw_cfg.axis_tolerance_rad
