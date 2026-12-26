"""Pure-NumPy shared step helpers used identically by skills, controllers, and RL envs (Layer 0)."""

from __future__ import annotations

import numpy as np

DOWNWARD_FF_PHASES: frozenset[str] = frozenset(
    {"descend", "close", "lower_approach", "lower_guarded", "lower"}
)


def target_ff_scale_for_phase(phase: str, downward_ff_scale: float) -> float:
    """Return the steady-state gravity-FF scale for `phase`."""
    return float(downward_ff_scale) if phase in DOWNWARD_FF_PHASES else 1.0


def blend_ff_scale(step_idx: int, from_scale: float, to_scale: float, blend_steps: int) -> float:
    """Linearly ramp gravity-FF scale from `from_scale` to `to_scale` over `blend_steps` ticks."""
    if blend_steps <= 1:
        return float(to_scale)
    alpha = min(1.0, max(0.0, float(step_idx + 1) / float(blend_steps)))
    return float(from_scale + alpha * (to_scale - from_scale))


def zero_stress_relax_delta(
    arm_qpos: np.ndarray,
    arm_q_cmd: np.ndarray,
    max_step: float,
) -> np.ndarray:
    """Compute one rate-limited zero-stress relax arm step pulling `q_cmd` onto `qpos`."""
    q = np.asarray(arm_qpos, dtype=float)
    cmd = np.asarray(arm_q_cmd, dtype=float)
    cap = float(max_step)
    return np.clip(q - cmd, -cap, cap)
