"""Train or evaluate hardware-observable 5D residual SAC policies on `SO101PickPlaceReal-v0`."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from rbe_501_so101.config import (
    PROJECT_ROOT,
    RealPickPlaceRLConfig,
    RealPickPlaceTrainConfig,
    SimAcceptanceGateConfig,
)
from rbe_501_so101.rl.real_pick_place_train import (
    RealPickPlacePolicyRepository,
    evaluate_sim_acceptance_gate,
    format_acceptance_report,
    train_real_pick_place_sac,
)


def parse_args() -> argparse.Namespace:
    """Parse training and evaluation CLI flags."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None, help="Output checkpoint directory.")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Total SAC environment timesteps.")
    parser.add_argument("--n-envs", type=int, default=4, help="Parallel worker environments.")
    parser.add_argument("--gradient-steps", type=int, default=2, help="SAC gradient steps per rollout step.")
    parser.add_argument("--dummy-vec", action="store_true", help="Use DummyVecEnv instead of SubprocVecEnv.")
    parser.add_argument("--pool-size", type=int, default=64, help="Cached trajectory pool size per worker.")
    parser.add_argument("--eval-freq", type=int, default=10_000, help="Validation period in total env steps.")
    parser.add_argument("--eval-episodes", type=int, default=20, help="Episodes per nominal/DR validation check.")
    parser.add_argument("--gate-episodes", type=int, default=30, help="Episodes per slice for final acceptance gate.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument("--eval-only", type=Path, default=None, help="Evaluate an existing run directory only.")
    parser.add_argument("--tag", type=str, default="best", help="Checkpoint tag to load for --eval-only.")
    return parser.parse_args()


def main() -> int:
    """Run training or standalone paired evaluation and print the acceptance gate report."""
    args = parse_args()
    gate_cfg = SimAcceptanceGateConfig(n_eval_episodes=args.gate_episodes)

    if args.eval_only is not None:
        repo = RealPickPlacePolicyRepository(args.eval_only)
        rl_cfg = repo.load_rl_config()
        policy = repo.load_policy(args.tag)
        result = evaluate_sim_acceptance_gate(policy, rl_cfg, gate_cfg)
        print(format_acceptance_report(result))
        return 0 if result.passed else 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.run_dir or (PROJECT_ROOT / "models" / "real_pick_place" / f"sac_{stamp}_s{args.seed}")
    repo = RealPickPlacePolicyRepository(run_dir)
    rl_cfg = RealPickPlaceRLConfig()
    train_cfg = RealPickPlaceTrainConfig(
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        gradient_steps=args.gradient_steps,
        use_subproc=not args.dummy_vec,
        plan_pool_size=args.pool_size,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
    )
    print(f"Training SAC on SO101PickPlaceReal-v0 -> {run_dir}", flush=True)
    result = train_real_pick_place_sac(repo, rl_cfg, train_cfg, gate_cfg)
    print(format_acceptance_report(result))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
