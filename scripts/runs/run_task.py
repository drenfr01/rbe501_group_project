#!/usr/bin/env python3
"""Unified multi-task physics SIL (`--sim`) and supervised hardware (`--live`) runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from rbe_501_so101.app.registry import default_task_registry
from rbe_501_so101.app.wiring import build_task_runner
from rbe_501_so101.core.types import RungMode
from rbe_501_so101.tasks.pick_place.repository import TaskTrialRepository

RUNG_MAP: dict[str, RungMode] = {
    "a": RungMode.HOVER,
    "b": RungMode.PICK_LIFT,
    "c": RungMode.FULL,
}


def _parse_args() -> argparse.Namespace:
    registry = default_task_registry()
    parser = argparse.ArgumentParser(description="Run any registered SO-101 manipulation task.")
    parser.add_argument("--task", required=True, choices=registry.list_tasks(), help="Registered task name.")
    parser.add_argument("--rung", default="a", choices=sorted(RUNG_MAP), help="Execution ladder rung (a, b, c).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sim", action="store_true", help="Run closed-loop physics SIL via RealisticSceneBackend.")
    mode.add_argument("--live", action="store_true", help="Run supervised live hardware session.")
    parser.add_argument("--policy", type=Path, default=None, help="Optional RL policy run directory.")
    parser.add_argument("--allow-transfer", action="store_true", help="Permit compatible 139D cross-task policy transfer.")
    parser.add_argument("--seed", type=int, default=0, help="Simulation seed for --sim mode.")
    parser.add_argument("--trials-dir", type=Path, default=None, help="Root directory for task-partitioned trial JSON.")
    return parser.parse_args()


def main() -> int:
    """Parse CLI arguments, execute the requested task rung, and save trial telemetry."""
    args = _parse_args()
    registry = default_task_registry()
    plugin = registry.get(args.task)
    mode = "sim" if args.sim else "live"
    runner = build_task_runner(
        args.task,
        mode=mode,
        seed=args.seed,
        policy_dir=args.policy,
        allow_transfer=args.allow_transfer,
        registry=registry,
    )
    try:
        result = runner.run(rung=RUNG_MAP[args.rung])
    finally:
        runner.close()

    trials_root = args.trials_dir if args.trials_dir is not None else plugin.default_trials_dir
    saved = TaskTrialRepository(trials_root).save(result, tag=mode)
    xy_str = "n/a" if result.final_xy_error_mm is None else f"{result.final_xy_error_mm:.2f} mm"
    print(
        f"[{result.task}] rung={result.rung} mode={mode} success={result.success} "
        f"xy_err={xy_str} reason='{result.failure_reason}' saved={saved}"
    )
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
