"""Consolidated Rung 0 physical gripper calibration CLI (passive geometry + powered grasp sweep)."""

from __future__ import annotations

import argparse

from scripts.sim2real.collect.calibrate_gripper import main as _run_gripper_calibration
from scripts.sim2real.collect.calibrate_gripper import parse_args as _parse_gripper_args


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for physical or simulated gripper calibration."""
    return _parse_gripper_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run Stage 1 passive + Stage 2 powered gripper calibration and write schema-v1 JSON."""
    _run_gripper_calibration(argv)


if __name__ == "__main__":
    main()
