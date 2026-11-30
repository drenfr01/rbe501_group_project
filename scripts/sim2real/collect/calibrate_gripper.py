"""Rung 0 physical gripper calibration: Stage 1 (passive) + Stage 2 (powered sweep).

Stage 1 (Torque OFF — passive reads only):
  Connects to the raw Feetech bus with torque disabled (never calling
  `SO101Follower.connect()`, which would re-enable torque), letting you move
  the jaw gently by hand to record true geometry:
    - empty closed stop (0 mm)
    - light touch on the physical cube (default 25.4 mm)
    - 1–2 wider openings (e.g., 40 mm) + full open stop

Stage 2 (Torque ON — arm held fixed, gripper steps inward by 2%):
  Holds all 5 arm joints stationary and steps only `gripper.pos` inward from
  the passive touch angle while monitoring `Present_Load`, stopping immediately
  if load exceeds `max_safe_load_fraction` (60%). Then verifies an empty close
  at the chosen grasp command to guarantee a clean grasp-detection window.

Writes `data/calibration/gripper_calibration.json`. Use `--sim` for a dry run.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from rbe_501_so101.config import (
    DEFAULT_GRIPPER_CALIBRATION_FILE,
    GripperCalibrationConfig,
    HardwareConfig,
    PhysicalEnvironmentConfig,
    SimConfig,
    resolve_project_path,
)
from rbe_501_so101.hardware.bus import follower_config_kwargs
from rbe_501_so101.hardware.gripper_calibration import (
    GripperCalibrationRepository,
    PassiveJawSample,
    PoweredGraspStep,
    PoweredSweepRunner,
    derive_gripper_calibration,
)
from rbe_501_so101.hardware.session import open_bus, robot_id_for


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI options for physical or simulated gripper calibration."""
    hw = HardwareConfig()
    phys = PhysicalEnvironmentConfig()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=hw.port)
    parser.add_argument("--robot-id", default=hw.robot_id)
    parser.add_argument("--p-gain", type=int, default=hw.position_p_gain)
    parser.add_argument("--cube-mm", type=float, default=phys.cube_side_m * 1000.0)
    parser.add_argument("--out", type=Path, default=resolve_project_path(DEFAULT_GRIPPER_CALIBRATION_FILE))
    parser.add_argument("--sim", action="store_true", help="dry run against the simulated MuJoCo bus")
    return parser.parse_args(argv)


def _read_passive_average(read_fn, cfg: GripperCalibrationConfig) -> float:
    """Average `passive_samples` encoder readings spaced by `passive_read_interval_s`."""
    values: list[float] = []
    for _ in range(cfg.passive_samples):
        values.append(float(read_fn()))
        time.sleep(cfg.passive_read_interval_s)
    return float(np.mean(values))


def _prompt_passive_samples(read_fn, cube_mm: float, cfg: GripperCalibrationConfig) -> tuple[PassiveJawSample, ...]:
    """Prompt the operator to position the unpowered jaw at key physical widths."""
    prompts = (
        ("empty_closed", 0.0, "Gently close jaws until they touch (no squeeze), then press Enter: "),
        ("cube_touch", cube_mm, f"Rest jaws lightly flush on the {cube_mm:.1f} mm cube (no flex), then press Enter: "),
        ("open_mid", 40.0, "Open jaws to ~40 mm (or type actual mm before Enter): "),
        ("full_open", 65.0, "Open jaws to full stop (or type actual mm before Enter): "),
    )
    samples: list[PassiveJawSample] = []
    for label, default_mm, prompt in prompts:
        raw = input(prompt).strip()
        gap_mm = float(raw) if raw else default_mm
        pct = _read_passive_average(read_fn, cfg)
        print(f"  recorded {label}: gap={gap_mm:.1f} mm -> gripper={pct:.2f}%")
        samples.append(PassiveJawSample(label=label, gap_mm=gap_mm, position_pct=pct))
    return tuple(samples)


def run_stage1_passive(
    hw: HardwareConfig, cube_mm: float, cfg: GripperCalibrationConfig, sim: bool
) -> tuple[PassiveJawSample, ...]:
    """Stage 1: torque-off manual jaw range & cube contact measurement."""
    print("\n=== Stage 1: Passive Jaw Geometry (Torque OFF) ===")
    if sim:
        return (
            PassiveJawSample("empty_closed", 0.0, 2.0),
            PassiveJawSample("cube_touch", cube_mm, 34.0),
            PassiveJawSample("open_mid", 40.0, 56.0),
            PassiveJawSample("full_open", 65.0, 96.0),
        )
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(**follower_config_kwargs(hw)))
    robot.bus.connect()
    try:
        robot.bus.disable_torque()
        gripper = SimConfig().gripper_joint
        return _prompt_passive_samples(
            lambda: robot.bus.sync_read("Present_Position")[gripper], cube_mm, cfg
        )
    finally:
        robot.bus.disconnect(disable_torque=True)


def _ask_tug_verdict(step: PoweredGraspStep) -> bool:
    """Display step telemetry and ask the operator whether the cube passed a gentle tug test."""
    print(
        f"  cmd={step.cmd_pct:5.1f}%  meas={step.measured_pct:5.1f}%  "
        f"load(mean/max)={step.mean_load_fraction:.0%}/{step.max_load_fraction:.0%}"
    )
    ans = input("  Held firmly on gentle tug? [y/n]: ").strip().lower()
    return ans in ("y", "yes")


def run_stage2_powered(
    hw: HardwareConfig,
    passive: tuple[PassiveJawSample, ...],
    cube_mm: float,
    cfg: GripperCalibrationConfig,
    sim: bool,
) -> tuple[tuple[PoweredGraspStep, ...], float]:
    """Stage 2: powered inward grasp sweep + empty-close verification with arm held fixed."""
    print("\n=== Stage 2: Powered Grasp Sweep (Arm Held Fixed) ===")
    ordered = sorted(passive, key=lambda s: s.gap_mm)
    empty_pct = ordered[0].position_pct
    contact_pct = min(ordered, key=lambda s: abs(s.gap_mm - cube_mm)).position_pct
    open_pct = min(ordered[-1].position_pct, contact_pct + cfg.open_clearance_pct)

    bus, clock = open_bus(sim, hw)
    try:
        runner = PoweredSweepRunner(bus, clock, cfg)
        runner.latch_arm_pose()
        runner.command_gripper(open_pct)
        if not sim:
            input(f"Gripper opened to {open_pct:.1f}%. Place the {cube_mm:.1f} mm cube between jaws and press Enter: ")
        steps = runner.sweep_inward(
            start_pct=contact_pct,
            floor_pct=empty_pct,
            confirm_firm=(lambda _s: True) if sim else _ask_tug_verdict,
        )
        firm_steps = [s for s in steps if s.held_firmly and s.max_load_fraction <= cfg.max_safe_load_fraction]
        if not firm_steps:
            raise RuntimeError("No safe firm grasp step was confirmed; aborting calibration save.")
        chosen_cmd = max(firm_steps, key=lambda s: s.cmd_pct).cmd_pct

        runner.command_gripper(open_pct)
        if not sim:
            input("Remove the cube for empty-close verification, then press Enter: ")
        empty_at_grasp = empty_pct + 2.0 if sim else runner.command_gripper(chosen_cmd)
        print(f"  empty close at grasp_cmd={chosen_cmd:.1f}% -> measured={empty_at_grasp:.2f}%")
        runner.command_gripper(open_pct)
        return steps, empty_at_grasp
    finally:
        bus.set_torque(False)
        bus.close()


def main(argv: list[str] | None = None) -> None:
    """Run Stage 1 + Stage 2 physical gripper calibration and save JSON."""
    args = parse_args(argv)
    hw = replace(HardwareConfig(), port=args.port, robot_id=args.robot_id, position_p_gain=args.p_gain)
    cfg = GripperCalibrationConfig()
    passive = run_stage1_passive(hw, args.cube_mm, cfg, args.sim)
    steps, empty_at_grasp = run_stage2_powered(hw, passive, args.cube_mm, cfg, args.sim)
    calibration = derive_gripper_calibration(
        robot_id=robot_id_for(args.sim, hw),
        cube_width_mm=args.cube_mm,
        passive_samples=passive,
        powered_steps=steps,
        empty_at_grasp_cmd_pct=empty_at_grasp,
        cfg=cfg,
    )
    saved = GripperCalibrationRepository(args.out).save(calibration)
    print(f"\nSaved gripper calibration to {saved}:")
    print(f"  open_cmd_pct          = {calibration.open_cmd_pct:.2f}%")
    print(f"  grasp_cmd_pct         = {calibration.grasp_cmd_pct:.2f}%")
    print(f"  held_cube_measured    = {calibration.held_cube_measured_pct:.2f}%")
    print(f"  empty_at_grasp_cmd    = {calibration.empty_at_grasp_cmd_pct:.2f}%")
    print(f"  grasp_window_pct      = [{calibration.jaw_cube_min_pct:.2f}%, {calibration.jaw_cube_max_pct:.2f}%]")
    print(f"  max_hold_load         = {calibration.max_hold_load_fraction:.0%}")


if __name__ == "__main__":
    main()
