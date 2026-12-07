#!/usr/bin/env python3
"""Unified multi-task SAC residual training and evaluation CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from rbe_501_so101.app.registry import default_task_registry
from rbe_501_so101.control.residual_tracker import OBS_SCHEMA_PICK_PLACE_V1, RealPickPlaceObservationBuilder
from rbe_501_so101.rl.train import TaskTrainConfig, train_task_sac


def _parse_args() -> argparse.Namespace:
    registry = default_task_registry()
    parser = argparse.ArgumentParser(description="Train a residual SAC policy for any registered task.")
    parser.add_argument("--task", required=True, choices=registry.list_tasks(), help="Registered task name.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Output directory for checkpoints and metadata.")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Total SAC training timesteps.")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of vectorized training environments.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Number of post-training evaluation episodes.")
    parser.add_argument("--subproc", action="store_true", help="Use SubprocVecEnv instead of DummyVecEnv.")
    return parser.parse_args()


def main() -> int:
    """Train and evaluate a residual SAC policy for the selected `TaskPlugin`."""
    args = _parse_args()
    registry = default_task_registry()
    plugin = registry.get(args.task)
    rl_cfg = plugin.default_rl_config()
    obs_schema = getattr(rl_cfg, "obs_schema", OBS_SCHEMA_PICK_PLACE_V1)
    obs_dim = getattr(rl_cfg, "obs_dim", RealPickPlaceObservationBuilder(rl_cfg.history_len).obs_dim)

    def _factory_for_seed(seed: int):
        return plugin.build_env_factory(rl_cfg=rl_cfg, seed=seed)

    train_cfg = TaskTrainConfig(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        seed=args.seed,
        eval_episodes=args.eval_episodes,
        use_subproc=args.subproc,
    )
    repo, summary = train_task_sac(
        task_name=plugin.name,
        run_dir=args.run_dir,
        env_factory=_factory_for_seed,
        obs_schema=obs_schema,
        obs_dim=obs_dim,
        history_len=rl_cfg.history_len,
        max_residual_rad=rl_cfg.max_residual_rad,
        train_cfg=train_cfg,
    )
    print(
        f"[{plugin.name}] trained {args.timesteps} steps -> {repo.run_dir} | "
        f"grasp={summary.grasp_rate:.2%} success={summary.success_rate:.2%} "
        f"mean_alpha={summary.mean_shield_alpha:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
