"""Shared 30 Hz residual segment tracker and 139D hardware-observable observation builder (Layer 2)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np

from rbe_501_so101.control.config import ResidualObsScaleConfig
from rbe_501_so101.control.step_helpers import blend_ff_scale, target_ff_scale_for_phase
from rbe_501_so101.core.config import ARM_DOF as ARM_DOF
from rbe_501_so101.core.enums import ObsSchema, RlResidualPhase
from rbe_501_so101.core.protocols import ObservationBuilder, ResidualPolicy, ResidualShield
from rbe_501_so101.core.types import ObsBuildInput, RobotState, SafetyAbort, TrackingCommand, TrackingContext

_OBS_SCALES = ResidualObsScaleConfig()
FRAME_DIM = ARM_DOF * 4  # qpos(5), qvel(5), q_cmd - qpos(5), last_residual_rad(5)
ACTIVE_PHASES: tuple[RlResidualPhase, ...] = (
    RlResidualPhase.DESCEND,
    RlResidualPhase.LIFT,
    RlResidualPhase.CARRY,
    RlResidualPhase.LOWER,
)
CONTEXT_DIM = ARM_DOF * 2 + 3 + len(ACTIVE_PHASES) + 2

# Fixed physical scales keep all 139 features stationary O(1) for off-policy SAC (no VecNormalize drift).
OBS_SCALE_QPOS = _OBS_SCALES.qpos_scale
OBS_SCALE_QVEL = _OBS_SCALES.qvel_scale
OBS_SCALE_LAG = _OBS_SCALES.lag_scale
OBS_SCALE_RESIDUAL = _OBS_SCALES.residual_scale
OBS_SCALE_REF_ERR = _OBS_SCALES.ref_err_scale
OBS_SCALE_GFF = _OBS_SCALES.gff_scale
OBS_SCALE_CART_ERR = _OBS_SCALES.cart_err_scale
OBS_SCHEMA_PICK_PLACE_V1 = ObsSchema.REAL_PICK_PLACE_V1


class ZeroResidualPolicy:
    """No-op `ResidualPolicy` returning zeros (reproduces the pure classical baseline)."""

    def reset(self) -> None:
        """No internal state to reset."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return a zero 5D normalized residual vector."""
        return np.zeros(ARM_DOF, dtype=np.float32)


class RealPickPlaceObservationBuilder:
    """Build flat 100% hardware-observable `K`-frame-stacked encoder observations with fixed O(1) scaling."""

    def __init__(self, history_len: int = 6) -> None:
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


class ResidualSegmentTracker:
    """Shared 30 Hz step controller used identically by Gym training envs and physical runners."""

    def __init__(
        self,
        *,
        pinch_fk: Callable[..., np.ndarray],
        gravity_ff: Callable[..., np.ndarray],
        shield: ResidualShield,
        obs_builder: ObservationBuilder | RealPickPlaceObservationBuilder,
        arm_rate_rad: float,
        max_residual_rad: float,
        policy: ResidualPolicy | None = None,
        downward_ff_scale: float = 1.0,
        ff_blend_steps: int = 3,
    ) -> None:
        self._pinch_fk = pinch_fk
        self._gravity_ff = gravity_ff
        self._shield = shield
        self._obs_builder = obs_builder
        self._arm_rate_rad = float(arm_rate_rad)
        self._max_residual_rad = float(max_residual_rad)
        self._policy = policy
        self._downward_ff_scale = float(downward_ff_scale)
        self._ff_blend_steps = max(1, int(ff_blend_steps))
        self._last_residual = np.zeros(ARM_DOF, dtype=float)
        self._active_phase: str | None = None
        self._phase_ff_from = 1.0
        self._phase_ff_step = 0
        self._current_ff_scale = 1.0

    @property
    def last_residual_rad(self) -> np.ndarray:
        """Most recently applied (shield-projected) 5D arm residual in radians."""
        return self._last_residual.copy()

    @property
    def obs_dim(self) -> int:
        """Dimension of observations produced by the underlying builder."""
        return self._obs_builder.obs_dim

    def reset(
        self,
        qpos: np.ndarray | None = None,
        q_cmd: np.ndarray | None = None,
        *,
        policy: ResidualPolicy | None = None,
    ) -> None:
        """Reset last residual, FF ramp state, observation frame history, and policy state."""
        self._last_residual = np.zeros(ARM_DOF, dtype=float)
        self._active_phase = None
        self._phase_ff_from = 1.0
        self._phase_ff_step = 0
        self._current_ff_scale = 1.0
        q_arr = np.zeros(ARM_DOF, dtype=float) if qpos is None else qpos
        cmd_arr = q_arr if q_cmd is None else q_cmd
        self._obs_builder.reset(q_arr, cmd_arr)
        active_policy = policy if policy is not None else self._policy
        if active_policy is not None:
            reset_fn = getattr(active_policy, "reset", None)
            if callable(reset_fn):
                reset_fn()

    def _call_pinch_fk(self, q: np.ndarray, *, held: bool) -> np.ndarray:
        """Call `pinch_fk(q, held=...)`, falling back cleanly for legacy 1-arg callables."""
        try:
            return np.asarray(self._pinch_fk(q, held=held), dtype=float)
        except TypeError:
            return np.asarray(self._pinch_fk(q), dtype=float)

    def _call_gravity_ff(self, q_ref: np.ndarray, *, scale: float) -> np.ndarray:
        """Call `gravity_ff(q_ref, scale=...)`, falling back cleanly for legacy 1-arg callables."""
        try:
            return np.asarray(self._gravity_ff(q_ref, scale=scale), dtype=float)
        except TypeError:
            return np.asarray(self._gravity_ff(q_ref), dtype=float)

    def _ff_scale_for_step(self, phase: str) -> float:
        """Compute smoothly blended gravity-FF scale for the current phase and step."""
        target = target_ff_scale_for_phase(phase, self._downward_ff_scale)
        if phase != self._active_phase:
            self._phase_ff_from = self._current_ff_scale
            self._active_phase = phase
            self._phase_ff_step = 0
        scale = blend_ff_scale(self._phase_ff_step, self._phase_ff_from, target, self._ff_blend_steps)
        self._phase_ff_step += 1
        self._current_ff_scale = scale
        return scale

    def build_observation(
        self,
        *,
        state: RobotState,
        q_ref: np.ndarray,
        phase: str,
        phase_progress: float,
        is_grasped: bool,
        context: TrackingContext | None = None,
        ff_scale: float | None = None,
    ) -> np.ndarray:
        """Assemble the hardware-observable vector for the current robot state and waypoint."""
        scale = target_ff_scale_for_phase(phase, self._downward_ff_scale) if ff_scale is None else ff_scale
        q_ff = self._call_gravity_ff(q_ref, scale=scale)
        g_ff = q_ff[:ARM_DOF] - q_ref[:ARM_DOF]
        pinch_actual = self._call_pinch_fk(state.qpos, held=is_grasped)
        cart_err_m = self._call_pinch_fk(q_ref, held=is_grasped) - pinch_actual
        if isinstance(self._obs_builder, RealPickPlaceObservationBuilder):
            return self._obs_builder.build(
                qpos=state.qpos,
                qvel=state.qvel,
                q_cmd=state.q_cmd,
                last_residual_rad=self._last_residual,
                q_ref=q_ref,
                g_ff=g_ff,
                cart_err_m=cart_err_m,
                phase=phase,
                phase_progress=phase_progress,
                is_cube_grasped=is_grasped,
            )
        step_in = ObsBuildInput(
            state=state,
            q_ref=q_ref,
            g_ff=g_ff,
            cart_err_m=cart_err_m,
            last_residual_rad=self._last_residual,
            phase=phase,
            phase_progress=phase_progress,
            is_grasped=is_grasped,
            pinch_z_actual_m=float(pinch_actual[2]),
            context=context if context is not None else TrackingContext(),
        )
        return self._obs_builder.build(step_in)

    def compute_step_from_action(
        self,
        *,
        state: RobotState,
        q_ref: np.ndarray,
        action: np.ndarray | None,
        phase: str = "",
        ff_scale: float | None = None,
    ) -> TrackingCommand:
        """Compute one rate-limited, safety-shielded arm delta from a normalized 5D action."""
        scale = self._ff_scale_for_step(phase) if ff_scale is None else ff_scale
        q_ff = self._call_gravity_ff(q_ref, scale=scale)
        if action is None:
            raw_res = np.zeros(ARM_DOF, dtype=float)
            applied_res = raw_res.copy()
            alpha = 1.0
        else:
            raw = np.asarray(action, dtype=float).reshape(ARM_DOF)
            if not np.all(np.isfinite(raw)):
                raise SafetyAbort(f"Residual policy returned non-finite action in phase '{phase}': {raw}")
            raw_res = np.clip(raw, -1.0, 1.0) * self._max_residual_rad
            applied_res, alpha = self._shield.project(q_ff, state.q_cmd, raw_res, self._arm_rate_rad)
        self._last_residual = applied_res.copy()
        delta = np.clip(
            q_ff[:ARM_DOF] + applied_res - state.q_cmd[:ARM_DOF],
            -self._arm_rate_rad,
            self._arm_rate_rad,
        )
        return TrackingCommand(
            delta_arm_rad=delta,
            raw_residual_rad=raw_res,
            applied_residual_rad=applied_res,
            shield_alpha=float(alpha),
        )

    def compute_step(
        self,
        *,
        state: RobotState,
        q_ref: np.ndarray,
        phase: str,
        phase_progress: float,
        is_grasped: bool,
        context: TrackingContext | None = None,
        policy: ResidualPolicy | None = None,
    ) -> TrackingCommand:
        """Query injected (or override) `policy` on the built observation and return a safe command."""
        ff_scale = self._ff_scale_for_step(phase)
        active_policy = policy if policy is not None else self._policy
        if active_policy is None:
            return self.compute_step_from_action(
                state=state, q_ref=q_ref, action=None, phase=phase, ff_scale=ff_scale
            )
        obs = self.build_observation(
            state=state,
            q_ref=q_ref,
            phase=phase,
            phase_progress=phase_progress,
            is_grasped=is_grasped,
            context=context,
            ff_scale=ff_scale,
        )
        return self.compute_step_from_action(
            state=state,
            q_ref=q_ref,
            action=active_policy.predict(obs),
            phase=phase,
            ff_scale=ff_scale,
        )


def _pack_frame(q: np.ndarray, qd: np.ndarray, cmd: np.ndarray, res: np.ndarray) -> np.ndarray:
    """Scale one 20D encoder frame into stationary O(1) coordinates."""
    return np.concatenate(
        [q / OBS_SCALE_QPOS, qd / OBS_SCALE_QVEL, (cmd - q) / OBS_SCALE_LAG, res / OBS_SCALE_RESIDUAL]
    )


def _phase_one_hot(phase: str) -> np.ndarray:
    """Encode an active manipulation phase as a 4D one-hot float32 vector."""
    vec = np.zeros(len(ACTIVE_PHASES), dtype=np.float32)
    if phase in ACTIVE_PHASES:
        vec[ACTIVE_PHASES.index(phase)] = 1.0
    return vec
