"""Binary-search residual safety shield projecting raw actions into safe commands (Layer 2)."""

from __future__ import annotations

import numpy as np

from rbe_501_so101.core.protocols import SafetyChecker
from rbe_501_so101.core.types import JointLimits, SafetyAbort
from rbe_501_so101.safety.config import DEFAULT_SHIELD_ITERATIONS


class ResidualSafetyShield:
    """Scale a 5D arm residual by the largest `alpha in [0, 1]` whose next command is safe."""

    def __init__(
        self,
        safety: SafetyChecker,
        *,
        joint_limits: JointLimits | None = None,
        search_iterations: int = DEFAULT_SHIELD_ITERATIONS,
    ) -> None:
        if search_iterations < 1:
            raise ValueError("search_iterations must be >= 1")
        self._safety = safety
        self._limits = joint_limits
        self._iterations = search_iterations

    def project(
        self,
        q_ff: np.ndarray,
        q_cmd: np.ndarray,
        residual: np.ndarray,
        arm_rate_rad: float,
    ) -> tuple[np.ndarray, float]:
        """Return `(safe_residual, alpha)` where `alpha in [0, 1]` clears joint & safety checks."""
        res = np.asarray(residual, dtype=float)
        if not np.any(res) or self._is_candidate_safe(q_ff, q_cmd, res, arm_rate_rad):
            return res.copy(), 1.0
        lo, hi = 0.0, 1.0
        for _ in range(self._iterations):
            mid = 0.5 * (lo + hi)
            if self._is_candidate_safe(q_ff, q_cmd, res * mid, arm_rate_rad):
                lo = mid
            else:
                hi = mid
        return res * lo, float(lo)

    def _is_candidate_safe(
        self,
        q_ff: np.ndarray,
        q_cmd: np.ndarray,
        residual: np.ndarray,
        arm_rate_rad: float,
    ) -> bool:
        """Check whether the rate-limited next command satisfies joint limits and `SafetyChecker`."""
        n = len(residual)
        delta = np.clip(q_ff[:n] + residual - q_cmd[:n], -arm_rate_rad, arm_rate_rad)
        cand = np.asarray(q_cmd, dtype=float).copy()
        cand[:n] = q_cmd[:n] + delta
        if self._limits is not None:
            if np.any(cand[:n] < self._limits.lower - 1e-12) or np.any(cand[:n] > self._limits.upper + 1e-12):
                return False
        try:
            self._safety.check_command(cand)
            return True
        except SafetyAbort:
            return False
