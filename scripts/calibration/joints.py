"""Consolidated joint mapping CLI: export `joint_mapping.json`, mirror arm, or verify poses."""

from __future__ import annotations

import argparse
from pathlib import Path

from rbe_501_so101.calibration.config import HardwareConfig
from rbe_501_so101.calibration.joint_mapping import (
    JointMappingRepository,
    joint_mapping_from_hardware_config,
)
from rbe_501_so101.core.config import DEFAULT_JOINT_MAPPING_FILE, resolve_project_path


def build_parser() -> argparse.ArgumentParser:
    """Define subcommands for exporting, mirroring, or pose-checking the joint mapping."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Write schema-v1 data/calibration/joint_mapping.json from HardwareConfig")
    exp.add_argument("--out", type=Path, default=resolve_project_path(DEFAULT_JOINT_MAPPING_FILE))
    exp.add_argument("--p-gain", type=int, default=HardwareConfig().position_p_gain)

    sub.add_parser("mirror", help="Mirror live physical arm readings in the MuJoCo viewer")
    sub.add_parser("pose-check", help="Run interactive multi-pose joint mapping verification")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for joint calibration subcommands."""
    return build_parser().parse_args(argv)


def export_joint_mapping(out_path: Path, p_gain: int | None = None) -> Path:
    """Serialize `HardwareConfig` joint mapping calibration to schema-v1 JSON."""
    hw = HardwareConfig()
    cal = joint_mapping_from_hardware_config(hw)
    if p_gain is not None and p_gain != cal.position_p_gain:
        from dataclasses import replace

        cal = replace(cal, position_p_gain=p_gain)
    return JointMappingRepository(out_path).save(cal)


def main(argv: list[str] | None = None) -> None:
    """Dispatch `export`, `mirror`, or `pose-check`."""
    args, remainder = build_parser().parse_known_args(argv)
    if args.command == "export":
        saved = export_joint_mapping(args.out, p_gain=args.p_gain)
        print(f"Wrote schema-v1 joint mapping calibration to {saved}")
    elif args.command == "mirror":
        from scripts.sim2real.collect.mirror_arm import main as mirror_main

        mirror_main(remainder)
    elif args.command == "pose-check":
        from scripts.sim2real.collect.pose_check import main as pose_check_main

        pose_check_main(remainder)


if __name__ == "__main__":
    main()
