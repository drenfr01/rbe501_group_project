#!/usr/bin/env python3
"""Unified multi-task 3-axis physics SIL (`--sim`), shadow (`--dry-run`), and live runner."""

from __future__ import annotations

import argparse
from pathlib import Path

from rbe_501_so101.app.registries import (
    default_controller_registry,
    default_perception_registry,
    default_planner_registry,
)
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
    tasks = default_task_registry()
    perceptions = default_perception_registry()
    planners = default_planner_registry()
    controllers = default_controller_registry()

    parser = argparse.ArgumentParser(description="Run any registered SO-101 manipulation task.")
    parser.add_argument("--task", required=True, choices=tasks.list_tasks(), help="Registered task name.")
    parser.add_argument("--rung", default="a", choices=sorted(RUNG_MAP), help="Execution ladder rung (a, b, c).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sim", action="store_true", help="Run closed-loop physics SIL via RealisticSceneBackend.")
    mode.add_argument("--live", action="store_true", help="Run supervised live hardware session.")
    parser.add_argument("--perception", default="hybrid", choices=perceptions.list_keys(), help="Perception backend.")
    parser.add_argument("--planner", default="fsm", choices=planners.list_keys(), help="System-2 planner backend.")
    parser.add_argument("--controller", default=None, choices=controllers.list_keys(), help="System-1 controller.")
    parser.add_argument("--lowering", default="auto", choices=("auto", "guarded", "trajectory"), help="Lowering strategy.")
    parser.add_argument("--goal", default=None, help="Natural-language goal (requires --planner != fsm).")
    parser.add_argument("--downward-ff-scale", type=float, default=None, help="Downward gravity-FF scale in [0, 1].")
    parser.add_argument("--policy", type=Path, default=None, help="Optional RL policy run directory.")
    parser.add_argument("--allow-transfer", action="store_true", help="Permit compatible cross-task policy transfer.")
    parser.add_argument("--dry-run", action="store_true", help="Shadow mode: skip opening live motor bus.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip live pre-flight hardware/camera check.")
    parser.add_argument("--seed", type=int, default=0, help="Simulation seed for --sim mode.")
    parser.add_argument("--trials-dir", type=Path, default=None, help="Root directory for task-partitioned trial JSON.")
    args = parser.parse_args()
    if args.goal is not None and args.planner == "fsm":
        parser.error("--goal cannot be used with --planner fsm")
    return args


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
        perception=args.perception,
        planner_name=args.planner,
        controller=args.controller,
        lowering=args.lowering,
        downward_ff_scale=args.downward_ff_scale,
        dry_run=args.dry_run,
        skip_preflight=args.skip_preflight,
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
        f"category={result.failure_category} xy_err={xy_str} reason='{result.failure_reason}' saved={saved}"
    )
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
