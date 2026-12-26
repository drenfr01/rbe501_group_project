"""Task-tagged RL policy repository enforcing schema & task compatibility (Layer 3)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rbe_501_so101.core.types import PolicyMetadata

POLICY_REPO_SCHEMA = 2
ARM_DOF = 5
CONTROL_DT_TOLERANCE_S = 1e-3


class PolicyCompatibilityError(ValueError):
    """Raised when loading a checkpoint with incompatible task, `obs_schema`, or `obs_dim`."""


class SB3TaskResidualPolicy:
    """`ResidualPolicy` wrapper over a loaded SB3 `SAC` model and frozen `VecNormalize` stats."""

    def __init__(
        self,
        model: SAC,
        vec_norm: VecNormalize | None,
        metadata: PolicyMetadata,
    ) -> None:
        self._model = model
        self._vec_norm = vec_norm
        self.metadata = metadata
        self.obs_dim = int(metadata.obs_dim)
        self.history_len = int(metadata.history_len)
        self.max_residual_rad = float(metadata.max_residual_rad)

    def reset(self) -> None:
        """Stateless policy; no hidden state to reset."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Normalize `obs` if stats are attached and return deterministic 5D action in `[-1, 1]`."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape != (self.obs_dim,):
            raise ValueError(f"Expected obs shape {(self.obs_dim,)}, got {arr.shape}")
        normed = self._vec_norm.normalize_obs(arr) if self._vec_norm is not None else arr
        action, _ = self._model.predict(normed, deterministic=True)
        return np.clip(np.asarray(action, dtype=np.float32).reshape(ARM_DOF), -1.0, 1.0)


@dataclass(frozen=True)
class TaskPolicyRepository:
    """Repository owning task-tagged `run_config.json`, SAC checkpoints, and `VecNormalize` stats."""

    run_dir: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_dir", Path(self.run_dir))

    @property
    def metadata_path(self) -> Path:
        """Path to task-tagged `run_config.json`."""
        return self.run_dir / "run_config.json"

    def model_path(self, tag: str = "best") -> Path:
        """Path to SB3 `.zip` checkpoint for `tag` (`best` or `final`)."""
        return self.run_dir / f"sac_{tag}.zip"

    def vec_norm_path(self, tag: str = "best") -> Path:
        """Path to frozen `VecNormalize` stats for `tag`."""
        return self.run_dir / f"vecnormalize_{tag}.pkl"

    def save_metadata(
        self,
        *,
        task: str,
        obs_schema: str,
        obs_dim: int,
        history_len: int,
        max_residual_rad: float,
        calibration_provenance: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        max_stack_level: int = 1,
        downward_ff_scale: float = 1.0,
        held_jaw_offset_m: float = 0.0,
        control_dt_s: float = 1.0 / 30.0,
        vecnormalize_sha256: str | None = None,
    ) -> Path:
        """Write task-tagged checkpoint metadata to `run_config.json`."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": POLICY_REPO_SCHEMA,
            "task": task,
            "obs_schema": obs_schema,
            "obs_dim": int(obs_dim),
            "history_len": int(history_len),
            "max_residual_rad": float(max_residual_rad),
            "max_stack_level": int(max_stack_level),
            "downward_ff_scale": float(downward_ff_scale),
            "held_jaw_offset_m": float(held_jaw_offset_m),
            "control_dt_s": float(control_dt_s),
            "vecnormalize_sha256": vecnormalize_sha256,
            "calibration_provenance": dict(calibration_provenance or {}),
            "extra": dict(extra or {}),
        }
        self.metadata_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return self.metadata_path

    def load_metadata(self) -> PolicyMetadata:
        """Load `PolicyMetadata` from `run_config.json` (supporting legacy v1 schemas)."""
        raw = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        rl_cfg = raw.get("rl_cfg", {})
        history_len = int(raw.get("history_len", rl_cfg.get("history_len", 4)))
        max_res = float(raw.get("max_residual_rad", rl_cfg.get("max_residual_rad", 0.05235987755982989)))
        obs_dim = int(raw.get("obs_dim", 139))
        return PolicyMetadata(
            task=str(raw.get("task", "pick_place")),
            obs_schema=str(raw.get("obs_schema", "real_pick_place_v1")),
            obs_dim=obs_dim,
            schema=int(raw.get("schema", 1)),
            history_len=history_len,
            max_residual_rad=max_res,
            calibration_provenance=dict(raw.get("calibration_provenance", {})),
            extra=dict(raw.get("extra", {})),
            max_stack_level=int(raw.get("max_stack_level", rl_cfg.get("max_stack_level", 1))),
            downward_ff_scale=float(raw.get("downward_ff_scale", 1.0)),
            held_jaw_offset_m=float(raw.get("held_jaw_offset_m", 0.0)),
            control_dt_s=float(raw.get("control_dt_s", 1.0 / 30.0)),
            vecnormalize_sha256=raw.get("vecnormalize_sha256"),
        )

    def validate_compatibility(
        self,
        *,
        expected_task: str,
        expected_obs_schema: str | None = None,
        expected_obs_dim: int | None = None,
        expected_control_dt_s: float | None = None,
        allow_transfer: bool = False,
    ) -> PolicyMetadata:
        """Verify checkpoint task, `obs_schema`, `obs_dim`, and `control_dt_s` before deployment or fine-tuning."""
        meta = self.load_metadata()
        if expected_obs_dim is not None and meta.obs_dim != int(expected_obs_dim):
            raise PolicyCompatibilityError(
                f"Checkpoint obs_dim mismatch: checkpoint has {meta.obs_dim}, expected {expected_obs_dim}"
            )
        if expected_obs_schema is not None and meta.obs_schema != expected_obs_schema:
            raise PolicyCompatibilityError(
                f"Checkpoint obs_schema mismatch: checkpoint has '{meta.obs_schema}', expected '{expected_obs_schema}'"
            )
        if expected_control_dt_s is not None and abs(meta.control_dt_s - float(expected_control_dt_s)) > CONTROL_DT_TOLERANCE_S:
            raise PolicyCompatibilityError(
                f"Checkpoint control_dt_s mismatch: checkpoint has {meta.control_dt_s:.5f} s, "
                f"expected {float(expected_control_dt_s):.5f} s"
            )
        if meta.task != expected_task and not allow_transfer:
            raise PolicyCompatibilityError(
                f"Checkpoint task mismatch: checkpoint is '{meta.task}', expected '{expected_task}'. "
                "Pass allow_transfer=True to permit compatible zero-shot transfer."
            )
        return meta

    def vec_norm_sha256(self, tag: str = "best") -> str | None:
        """Return SHA-256 hex digest of `vecnormalize_<tag>.pkl` if saved on disk, else `None`."""
        path = self.vec_norm_path(tag)
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

    def save_checkpoint(self, model: SAC, vec_norm: VecNormalize | None, *, tag: str = "best") -> Path:
        """Persist SAC model weights and optional frozen `VecNormalize` stats."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_path(tag)
        model.save(str(path))
        if vec_norm is not None:
            vec_norm.save(str(self.vec_norm_path(tag)))
        return path

    def _resolve_checkpoint_paths(self, tag: str) -> tuple[Path, Path | None]:
        """Resolve canonical (`sac_<tag>.zip`) or legacy v1 (`<tag>/model.zip`) checkpoint paths."""
        candidates = (
            (self.model_path(tag), self.vec_norm_path(tag)),
            (self.run_dir / tag / "model.zip", self.run_dir / tag / "vec_normalize.pkl"),
            (self.run_dir / tag / "model.zip", self.run_dir / tag / "vecnormalize.pkl"),
            (self.model_path("final"), self.vec_norm_path("final")),
            (self.run_dir / "final" / "model.zip", self.run_dir / "final" / "vec_normalize.pkl"),
        )
        for model_file, norm_file in candidates:
            if model_file.is_file():
                return model_file, (norm_file if norm_file.is_file() else None)
        raise FileNotFoundError(f"No SAC checkpoint found in {self.run_dir} for tag '{tag}'")

    def load_policy(
        self,
        tag: str = "best",
        *,
        expected_task: str | None = None,
        expected_obs_schema: str | None = None,
        expected_obs_dim: int | None = None,
        expected_control_dt_s: float | None = None,
        allow_transfer: bool = False,
        dummy_env_factory: Any = None,
    ) -> SB3TaskResidualPolicy:
        """Load and validate a SAC checkpoint + `VecNormalize` stats as a `ResidualPolicy`."""
        meta = (
            self.validate_compatibility(
                expected_task=expected_task,
                expected_obs_schema=expected_obs_schema,
                expected_obs_dim=expected_obs_dim,
                expected_control_dt_s=expected_control_dt_s,
                allow_transfer=allow_transfer,
            )
            if expected_task is not None
            else self.load_metadata()
        )
        if expected_task is None and expected_control_dt_s is not None and (
            abs(meta.control_dt_s - float(expected_control_dt_s)) > CONTROL_DT_TOLERANCE_S
        ):
            raise PolicyCompatibilityError(
                f"Checkpoint control_dt_s mismatch: checkpoint has {meta.control_dt_s:.5f} s, "
                f"expected {float(expected_control_dt_s):.5f} s"
            )
        model_file, norm_file = self._resolve_checkpoint_paths(tag)
        model = SAC.load(str(model_file), device="cpu")
        vec_norm = self._load_vec_norm_fail_closed(norm_file, meta, dummy_env_factory)
        return SB3TaskResidualPolicy(model=model, vec_norm=vec_norm, metadata=meta)

    @staticmethod
    def _load_vec_norm_fail_closed(
        norm_file: Path | None,
        meta: PolicyMetadata,
        dummy_env_factory: Any,
    ) -> VecNormalize | None:
        """Load `VecNormalize` stats strictly, failing closed on missing, mismatched SHA, or unloadable stats."""
        if meta.vecnormalize_sha256 is not None and norm_file is None:
            raise PolicyCompatibilityError(
                f"Expected VecNormalize stats (sha256={meta.vecnormalize_sha256}) are missing on disk"
            )
        if norm_file is None:
            return None
        if meta.vecnormalize_sha256 is not None:
            actual_sha = hashlib.sha256(norm_file.read_bytes()).hexdigest()
            if actual_sha != meta.vecnormalize_sha256:
                raise PolicyCompatibilityError(
                    f"VecNormalize SHA-256 mismatch: got {actual_sha}, expected {meta.vecnormalize_sha256}"
                )
        if dummy_env_factory is None:
            raise PolicyCompatibilityError(
                f"VecNormalize stats found at {norm_file} require dummy_env_factory (fail-closed)"
            )
        try:
            vec_norm = VecNormalize.load(str(norm_file), DummyVecEnv([dummy_env_factory]))
        except Exception as exc:
            raise PolicyCompatibilityError(f"Failed to load VecNormalize stats from {norm_file}: {exc}") from exc
        vec_norm.training = False
        vec_norm.norm_reward = False
        return vec_norm
