"""Consolidated Phase 0 sag collection and offline actuator calibration CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from rbe_501_so101.calibration.config import HardwareConfig
from rbe_501_so101.core.config import DEFAULT_CALIBRATION_FILE, resolve_project_path


def build_parser() -> argparse.ArgumentParser:
    """Define subcommands for collecting a sag session or fitting schema-v1 actuator calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("collect", help="Run Phase 0 gravity-sag data collection on real or simulated arm")

    fit = sub.add_parser("fit", help="Fit stiffness & stiction from a saved sag session and write schema-v1 JSON")
    fit.add_argument("session", type=Path, help="session.json or session folder")
    fit.add_argument("--out", type=Path, default=None, help="Experiment report directory")
    fit.add_argument("--calibration-out", type=Path, default=Path(DEFAULT_CALIBRATION_FILE))
    fit.add_argument("--p-gain", type=int, default=HardwareConfig().position_p_gain)
    fit.add_argument("--report-figures", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for sag calibration subcommands."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Dispatch sag data collection or offline stiffness/stiction calibration fitting."""
    args, remainder = build_parser().parse_known_args(argv)
    if args.command == "collect":
        from scripts.sim2real.collect.sag_check import main as collect_main

        collect_main(remainder)
        return

    from rbe_501_so101.calibration.config import SagFitConfig
    from rbe_501_so101.hardware.sag_analysis import calibration_from_analysis
    from rbe_501_so101.provenance import begin_run, experiment_dir
    from rbe_501_so101.reports import publish_figure
    from scripts.sim2real.analyze import analyze_sag

    out = resolve_project_path(args.out) if args.out else experiment_dir(SagFitConfig().experiment_suffix)
    manifest = begin_run(out)
    session_path = resolve_project_path(args.session)
    analysis = analyze_sag.analyze(session_path)
    cal_out = resolve_project_path(args.calibration_out)
    plot = analyze_sag.write_outputs(analysis, out, cal_out, str(session_path))
    calibration_from_analysis(analysis, str(session_path), position_p_gain=args.p_gain).save(cal_out)
    if args.report_figures:
        publish_figure(plot, analyze_sag.PLOT_NAME)
    manifest.finalize(out)
    print(f"wrote {out} and schema-v1 actuator calibration to {cal_out} (position_p_gain={args.p_gain})")


if __name__ == "__main__":
    main()
