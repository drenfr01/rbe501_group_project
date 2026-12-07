"""Training, evaluation, and baseline policies for SO-101 RL tasks (lazy exports avoid eager torch loads)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CheckpointRepository": ("rbe_501_so101.rl.checkpoints", "CheckpointRepository"),
    "RealPickPlaceDynamicsConfig": ("rbe_501_so101.rl.config", "RealPickPlaceDynamicsConfig"),
    "RealPickPlaceRLConfig": ("rbe_501_so101.rl.config", "RealPickPlaceRLConfig"),
    "RealPickPlaceTrainConfig": ("rbe_501_so101.rl.config", "RealPickPlaceTrainConfig"),
    "SacTuning": ("rbe_501_so101.rl.config", "SacTuning"),
    "SimAcceptanceGateConfig": ("rbe_501_so101.rl.config", "SimAcceptanceGateConfig"),
    "TrainConfig": ("rbe_501_so101.rl.config", "TrainConfig"),
    "EpisodeStats": ("rbe_501_so101.rl.evaluation", "EpisodeStats"),
    "PolicyReport": ("rbe_501_so101.rl.evaluation", "PolicyReport"),
    "evaluate": ("rbe_501_so101.rl.evaluation", "evaluate"),
    "evaluate_baselines": ("rbe_501_so101.rl.evaluation", "evaluate_baselines"),
    "evaluate_trained": ("rbe_501_so101.rl.evaluation", "evaluate_trained"),
    "load_trained_policy": ("rbe_501_so101.rl.evaluation", "load_trained_policy"),
    "make_eval_env": ("rbe_501_so101.rl.evaluation", "make_eval_env"),
    "passes": ("rbe_501_so101.rl.evaluation", "passes"),
    "run_episode": ("rbe_501_so101.rl.evaluation", "run_episode"),
    "run_evaluation": ("rbe_501_so101.rl.evaluation", "run_evaluation"),
    "summarize": ("rbe_501_so101.rl.evaluation", "summarize"),
    "EvalPolicy": ("rbe_501_so101.rl.policies", "EvalPolicy"),
    "IKHoldPolicy": ("rbe_501_so101.rl.policies", "IKHoldPolicy"),
    "RandomPolicy": ("rbe_501_so101.rl.policies", "RandomPolicy"),
    "TrainedPolicy": ("rbe_501_so101.rl.policies", "TrainedPolicy"),
    "build_model": ("rbe_501_so101.rl.training", "build_model"),
    "make_env_factory": ("rbe_501_so101.rl.training", "make_env_factory"),
    "make_vec_env": ("rbe_501_so101.rl.training", "make_vec_env"),
    "train_seed": ("rbe_501_so101.rl.training", "train_seed"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily resolve RL exports so importing `rl.config` does not eagerly load PyTorch/SB3."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    return getattr(import_module(module_name), attr_name)
