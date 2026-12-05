"""Shared hardware-observable observation builder and residual policy protocol for sim and real deployment."""

from __future__ import annotations

from collections import deque
from typing import Protocol, runtime_checkable

import numpy as np

ARM_DOF = 5
FRAME_DIM = ARM_DOF * 4  # qpos(5), qvel(5), q_cmd - qpos(5), last_residual_rad(5)
ACTIVE_PHASES: tuple[str, ...] = ("descend", "lift", "carry", "lower")
CONTEXT_DIM = ARM_DOF * 2 + 3 + len(ACTIVE_PHASES) + 2  # (q_ref-qpos)(5), g_ff(5), (p_ref-p_act)(3), phase_oh(4), progress(1), grasped(1)

# Fixed physical scales keep all 139 features stationary O(1) for off-policy SAC (no VecNormalize drift).
OBS_SCALE_QPOS = 2.0
OBS_SCALE_QVEL = 2.0
OBS_SCALE_LAG = 0.15
OBS_SCALE_RESIDUAL = 0.15
OBS_SCALE_REF_ERR = 0.20
OBS_SCALE_GFF = 0.15
OBS_SCALE_CART_ERR = 0.02


@runtime_checkable
class ResidualPolicy(Protocol):
    """Contract shared by zero-residual baseline and trained SB3 policies in sim and on hardware."""

    def reset(self) -> None:
        """Reset any stateful policy internals at the start of an episode or trial."""
        ...

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return a 5D normalized residual action in `[-1, 1]` for the current observation."""
        ...


class ZeroResidualPolicy:
    """No-op `ResidualPolicy` returning zeros (reproduces the pure classical Phase 1 baseline)."""

    def reset(self) -> None:
        """No internal state to reset."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return a zero 5D normalized residual vector."""
        return np.zeros(ARM_DOF, dtype=np.float32)


class RealPickPlaceObservationBuilder:
    """Build flat 100% hardware-observable `K`-frame-stacked encoder observations with fixed O(1) scaling."""

    def __init__(self, history_len: int = 6) -> None:
        """Initialize a fixed-length rolling buffer of `history_len` fast encoder frames."""
        if history_len < 1:
            raise ValueError("history_len must be >= 1")
        self._history_len = history_len
        self._frames: deque[np.ndarray] = deque(maxlen=history_len)
        self.reset(np.zeros(ARM_DOF), np.zeros(ARM_DOF))

    @property
    def history_len(self) -> int:
        """Number of stacked fast-changing encoder frames."""
        return self._history_len

    @property
    def obs_dim(self) -> int:
        """Total flat observation vector length."""
        return self._history_len * FRAME_DIM + CONTEXT_DIM

    def reset(self, qpos_arm: np.ndarray, q_cmd_arm: np.ndarray) -> None:
        """Pre-fill the frame buffer with stationary scaled frames at the episode's initial pose."""
        q = np.asarray(qpos_arm, dtype=np.float32)[:ARM_DOF]
        cmd = np.asarray(q_cmd_arm, dtype=np.float32)[:ARM_DOF]
        init_frame = _pack_frame(q, np.zeros(ARM_DOF, dtype=np.float32), cmd, np.zeros(ARM_DOF, dtype=np.float32))
        self._frames.clear()
        for _ in range(self._history_len):
            self._frames.append(init_frame.copy())

    def build(
        self,
        *,
        qpos: np.ndarray,
        qvel: np.ndarray,
        q_cmd: np.ndarray,
        last_residual_rad: np.ndarray,
        q_ref: np.ndarray,
        g_ff: np.ndarray,
        cart_err_m: np.ndarray,
        phase: str,
        phase_progress: float,
        is_cube_grasped: bool,
    ) -> np.ndarray:
        """Push the latest scaled encoder frame and return the flat `float32` observation vector."""
        q = np.asarray(qpos, dtype=np.float32)[:ARM_DOF]
        qd = np.asarray(qvel, dtype=np.float32)[:ARM_DOF]
        cmd = np.asarray(q_cmd, dtype=np.float32)[:ARM_DOF]
        res = np.asarray(last_residual_rad, dtype=np.float32)[:ARM_DOF]
        self._frames.append(_pack_frame(q, qd, cmd, res))

        ref = np.asarray(q_ref, dtype=np.float32)[:ARM_DOF]
        ff = np.asarray(g_ff, dtype=np.float32)[:ARM_DOF]
        cart = np.asarray(cart_err_m, dtype=np.float32)[:3]
        phase_oh = _phase_one_hot(phase)
        scalars = np.array([float(np.clip(phase_progress, 0.0, 1.0)), 1.0 if is_cube_grasped else 0.0], dtype=np.float32)
        return np.concatenate(
            [
                *self._frames,
                (ref - q) / OBS_SCALE_REF_ERR,
                ff / OBS_SCALE_GFF,
                cart / OBS_SCALE_CART_ERR,
                phase_oh,
                scalars,
            ]
        ).astype(np.float32, copy=False)


def _pack_frame(q: np.ndarray, qd: np.ndarray, cmd: np.ndarray, res: np.ndarray) -> np.ndarray:
    """Scale one 20D encoder frame into stationary O(1) coordinates."""
    return np.concatenate([q / OBS_SCALE_QPOS, qd / OBS_SCALE_QVEL, (cmd - q) / OBS_SCALE_LAG, res / OBS_SCALE_RESIDUAL])


def _phase_one_hot(phase: str) -> np.ndarray:
    """Encode an active manipulation phase as a 4D one-hot float32 vector."""
    vec = np.zeros(len(ACTIVE_PHASES), dtype=np.float32)
    if phase in ACTIVE_PHASES:
        vec[ACTIVE_PHASES.index(phase)] = 1.0
    return vec
