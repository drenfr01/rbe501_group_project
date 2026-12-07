"""Run staged physical vision-guided pick-and-place trials (Rungs A / B / C).

Defaults to safe `--sim` dry-run mode (never opens `/dev/so101_follower` unless `--live` is passed).
Example (safe sim dry-run):
    python3 -m scripts.sim2real.collect.run_physical_pick_place --rung a --sim
Example (physical hardware, after Rung 0 gripper calibration & explicit supervision):
    python3 -m scripts.sim2real.collect.run_physical_pick_place --rung a --live
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from rbe_501_so101.config import (
    CubeDetectorMode,
    DEFAULT_GRIPPER_CALIBRATION_FILE,
    DEFAULT_PHYSICAL_SETUP_FILE,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceRLConfig,
    resolve_project_path,
)
from rbe_501_so101.app.wiring import build_physical_planner, load_calibration_bundle
from rbe_501_so101.envs.real_pick_place_obs import ResidualPolicy
from rbe_501_so101.rl.real_pick_place_train import RealPickPlacePolicyRepository
from rbe_501_so101.hardware.bus import LeRobotJointBus
from rbe_501_so101.hardware.clock import SystemClock
from rbe_501_so101.hardware.environment_config import PhysicalEnvironmentRepository
from rbe_501_so101.hardware.gripper_calibration import (
    GripperCalibration,
    GripperCalibrationRepository,
    PassiveJawSample,
    PoweredGraspStep,
    derive_gripper_calibration,
)
from rbe_501_so101.hardware.pick_place_runner import (
    PhaseTransitionRecord,
    PhysicalPickPlaceRunner,
    RungMode,
    TrialArtifactRepository,
)
from rbe_501_so101.hardware.session import build_real_backend, open_bus
from rbe_501_so101.perception.cube_localizer import build_cube_localizer
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import SceneEstimate
from rbe_501_so101.perception.physical_setup import PhysicalSetup
from rbe_501_so101.perception.stationary_capture import (
    StationaryCaptureConfig,
    StationarySceneCapturer,
    UsbEstimateSource,
)

RUNG_CHOICES: dict[str, RungMode] = {
    "a": RungMode.HOVER,
    "b": RungMode.PICK_LIFT,
    "c": RungMode.FULL,
}


class _SyntheticEstimateSource:
    """Deterministic estimate source for `--sim` dry runs without a live USB camera."""

    def __init__(self, pickup_xy: tuple[float, float], dest_xy: tuple[float, float], yaw_deg: float) -> None:
        self._estimate = SceneEstimate(
            base_from_cube=Pose.euler_z(math.radians(yaw_deg), [pickup_xy[0], pickup_xy[1], 0.01761]),
            base_from_destination=Pose.euler_z(0.0, [dest_xy[0], dest_xy[1], 0.01761]),
            base_from_camera=Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
            cube_tag_ids=(1,),
            anchor_ids=(0, 6),
            timestamp_s=0.0,
        )

    def capture_estimate(self) -> SceneEstimate:
        """Return the configured synthetic desk estimate."""
        return self._estimate


def format_transition(rec: PhaseTransitionRecord) -> str:
    """Format one concise live console line for a phase transition."""
    extras = ", ".join(f"{k}={v:.2f}" for k, v in rec.metrics.items())
    suffix = f" ({extras})" if extras else ""
    return f"[t={rec.t_s:5.2f}s step={rec.step:4d}] {rec.from_phase} -> {rec.to_phase} [{rec.reason}]{suffix}"


def _default_sim_gripper_cal() -> GripperCalibration:
    """Fallback synthetic gripper calibration for `--sim` dry runs before Rung 0 file exists."""
    passive = (
        PassiveJawSample("empty_closed", 0.0, 4.0),
        PassiveJawSample("cube_touch", 25.4, 38.0),
        PassiveJawSample("open_mid", 40.0, 62.0),
        PassiveJawSample("full_open", 55.0, 95.0),
    )
    powered = (PoweredGraspStep(30.0, 35.0, 0.25, 0.35, held_firmly=True),)
    return derive_gripper_calibration("sim", 25.4, passive, powered, empty_at_grasp_cmd_pct=27.0)


def _load_gripper_cal(path: Path, live: bool) -> GripperCalibration:
    """Require a real Rung 0 calibration file for `--live`, allowing fallback only in `--sim`."""
    resolved = resolve_project_path(path)
    if resolved.exists():
        return GripperCalibrationRepository(resolved).load()
    if live:
        raise FileNotFoundError(
            f"Rung 0 gripper calibration missing at {resolved}. Run scripts.sim2real.collect.calibrate_gripper first."
        )
    return _default_sim_gripper_cal()


def _confirm_live_motion(rung: RungMode, policy_label: str) -> None:
    """Require explicit operator confirmation before enabling torque on physical hardware."""
    prompt = f"READY FOR LIVE PHYSICAL MOTION ({rung} | {policy_label}) on /dev/so101_follower? Type 'YES' to proceed: "
    if input(prompt).strip() != "YES":
        raise SystemExit("Aborted by operator before opening physical motor bus.")


def _load_residual_policy(
    policy_dir: Path | None, tag: str
) -> tuple[ResidualPolicy | None, RealPickPlaceRLConfig, dict[str, object] | None, str]:
    """Load an optional trained SAC residual policy and its matching `RealPickPlaceRLConfig`."""
    if policy_dir is None:
        return None, RealPickPlaceRLConfig(), None, "CLASSICAL BASELINE"
    resolved = resolve_project_path(policy_dir)
    repo = RealPickPlacePolicyRepository(resolved)
    rl_cfg = repo.load_rl_config()
    policy = repo.load_policy(tag, device="cpu")
    info = {
        "policy_dir": str(policy_dir),
        "policy_tag": tag,
        "history_len": rl_cfg.history_len,
        "max_residual_deg": round(math.degrees(rl_cfg.max_residual_rad), 3),
    }
    label = f"RL RESIDUAL ({policy_dir.name}/{tag}, +/-{info['max_residual_deg']:.1f} deg cap)"
    return policy, rl_cfg, info, label


def build_parser() -> argparse.ArgumentParser:
    """Define CLI arguments for safe sim dry runs or supervised live hardware trials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rung", choices=("a", "b", "c"), required=True, help="Hardware ladder rung (a=hover, b=pick-lift, c=full)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true", help="Run against simulated MuJoCo bus (default safe mode)")
    mode.add_argument("--live", action="store_true", help="Energize physical /dev/so101_follower + live USB camera")
    parser.add_argument("--setup", type=Path, default=Path(DEFAULT_PHYSICAL_SETUP_FILE))
    parser.add_argument("--gripper-cal", type=Path, default=Path(DEFAULT_GRIPPER_CALIBRATION_FILE))
    parser.add_argument("--policy", type=Path, default=None, help="Optional trained residual RL run directory (omit for classical baseline)")
    parser.add_argument("--policy-tag", default="best", help="Checkpoint tag inside --policy directory (default: best)")
    parser.add_argument(
        "--cube-detector",
        choices=tuple(m.value for m in CubeDetectorMode),
        default=CubeDetectorMode.HYBRID.value,
        help="Cube localization strategy for stationary captures (default: hybrid)",
    )
    parser.add_argument("--max-retries", type=int, default=0, help="0 for paper benchmarks; 1-2 for recovery demos")
    parser.add_argument("--tag", default="", help="Optional suffix tag for the saved trial directory")
    parser.add_argument("--out-dir", type=Path, default=PhysicalPickPlaceConfig().trials_dir)
    parser.add_argument("--no-save", action="store_true", help="Skip writing trial JSON artifact")
    return parser


def _photo_provenance(snapshot) -> dict[str, object] | None:
    """Summarize cube detector source and confidence for console/JSON output."""
    if snapshot is None:
        return None
    return {"source": snapshot.cube_source, "confidence": round(snapshot.cube_confidence, 4)}


def _print_trial_outcome(result, saved: str | None) -> None:
    """Print clear human-readable pass/abort banner, anomaly details, and JSON summary."""
    if result.success:
        extra = f" (final_xy_error={result.final_xy_error_mm:.2f} mm)" if result.final_xy_error_mm is not None else ""
        print(f"\n[PASS] {result.rung} succeeded in {len(result.steps)} steps{extra}", flush=True)
    else:
        last_phase = result.transitions[-1].from_phase if result.transitions else "init"
        print(f"\n[ABORT] {result.rung} stopped in phase '{last_phase}': {result.failure_reason}", flush=True)
    for label, snap in (("Photo 1", result.photo1), ("Photo 2", result.photo2)):
        if snap is not None:
            print(f"  [{label}] cube_source={snap.cube_source} (conf={snap.cube_confidence:.3f})", flush=True)
    for anomaly in result.anomalies[:10]:
        print(
            f"  [anomaly:{anomaly.severity}] step={anomaly.step} phase={anomaly.phase} "
            f"{anomaly.kind}: {anomaly.detail}",
            flush=True,
        )
    if len(result.anomalies) > 10:
        print(f"  ... and {len(result.anomalies) - 10} more anomalies (see artifact JSON)", flush=True)
    print(json.dumps({
        "rung": str(result.rung), "success": result.success, "failure_reason": result.failure_reason,
        "retries_used": result.retries_used, "final_xy_error_mm": result.final_xy_error_mm,
        "photo1": _photo_provenance(result.photo1), "photo2": _photo_provenance(result.photo2),
        "policy": result.policy_info,
        "anomalies": len(result.anomalies), "steps": len(result.steps), "artifact": saved,
    }, indent=2))


def _build_live_estimate_source(
    setup_path: Path,
    env_cfg: PhysicalEnvironmentConfig,
    pp_cfg: PhysicalPickPlaceConfig,
    snapshot_path: Path,
) -> UsbEstimateSource:
    """Build a `UsbEstimateSource` wired with the configured `CubeLocalizer` strategy."""
    setup = PhysicalSetup.load(setup_path, "joint")
    cube_localizer = build_cube_localizer(pp_cfg.cube_detector_mode, setup.plane, pp_cfg.cube_cv, env_cfg)
    return UsbEstimateSource(
        setup_path,
        env_cfg,
        snapshot_path=snapshot_path,
        cube_localizer=cube_localizer,
        cube_detector_mode=pp_cfg.cube_detector_mode,
        cube_cv_cfg=pp_cfg.cube_cv,
    )


def main(argv: list[str] | None = None) -> int:
    """Execute one physical or simulated pick-and-place trial and print structured summary."""
    args = build_parser().parse_args(argv)
    rung = RUNG_CHOICES[args.rung]
    live = bool(args.live)
    setup_resolved = resolve_project_path(args.setup)
    if setup_resolved.exists():
        load_calibration_bundle(
            setup_path=setup_resolved,
            gripper_path=args.gripper_cal,
            require_live_vision=live,
            require_gripper=live,
        )
        env_cfg = PhysicalEnvironmentRepository(setup_resolved).load()
    else:
        env_cfg = PhysicalEnvironmentConfig()
    pp_cfg = PhysicalPickPlaceConfig(trials_dir=args.out_dir, cube_detector_mode=CubeDetectorMode(args.cube_detector))
    gripper_cal = _load_gripper_cal(args.gripper_cal, live=live)
    residual_policy, rl_cfg, policy_info, policy_label = _load_residual_policy(args.policy, args.policy_tag)

    snapshot_path = args.out_dir / pp_cfg.debug_capture_filename
    if live:
        _confirm_live_motion(rung, policy_label)
        hw_cfg = env_cfg.hardware_config(manipulation=True)
        bus = LeRobotJointBus.connect(hw_cfg, stagger_status_reads=True)
        clock = SystemClock()
        source = _build_live_estimate_source(resolve_project_path(args.setup), env_cfg, pp_cfg, snapshot_path)
    else:
        hw_cfg = env_cfg.hardware_config(manipulation=True)
        bus, clock = open_bus(sim=True, hw=hw_cfg, sim_cfg=env_cfg.sim_config())
        source = _SyntheticEstimateSource((0.22618, -0.10467), (0.20212, 0.07857), -91.5)

    backend = build_real_backend(
        bus, clock, hw=hw_cfg, sim_cfg=env_cfg.sim_config(),
        safety_cfg=env_cfg.safety_config(manipulation=True), home_deg=pp_cfg.observation_deg,
    )
    planner = build_physical_planner(env_cfg, pp_cfg, joint_limits=backend.joint_limits())
    capturer = StationarySceneCapturer(source, StationaryCaptureConfig.from_pick_place(pp_cfg))
    runner = PhysicalPickPlaceRunner(
        backend, capturer, planner, gripper_cal, env_cfg, pp_cfg,
        on_transition=lambda rec: print(format_transition(rec), flush=True),
        residual_policy=residual_policy,
        residual_rl_cfg=rl_cfg,
        policy_info=policy_info,
    )
    try:
        result = runner.run(rung, max_retries=args.max_retries)
    finally:
        if hasattr(source, "close"):
            source.close()
        backend.close()

    saved = None if args.no_save else str(TrialArtifactRepository(args.out_dir).save(result, tag=args.tag))
    if live and snapshot_path.exists():
        print(f"Latest park photo: {snapshot_path}", flush=True)
    _print_trial_outcome(result, saved)
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
