"""Physical gripper calibration models, repository, and safe powered-sweep runner."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Self, runtime_checkable

import numpy as np

from rbe_501_so101.config import (
    DEFAULT_GRIPPER_CALIBRATION_FILE,
    GripperCalibrationConfig,
    SimConfig,
    resolve_project_path,
)
from rbe_501_so101.hardware.bus import JointBus
from rbe_501_so101.hardware.clock import Clock
from rbe_501_so101.hardware.joint_mapping import pos_key


@dataclass(frozen=True)
class PassiveJawSample:
    """One torque-off physical jaw width measurement and averaged encoder reading."""

    label: str
    gap_mm: float
    position_pct: float


@dataclass(frozen=True)
class PoweredGraspStep:
    """One powered closing step with measured angle, motor load, and tug-test verdict."""

    cmd_pct: float
    measured_pct: float
    mean_load_fraction: float
    max_load_fraction: float
    held_firmly: bool


@dataclass(frozen=True)
class GripperCalibration:
    """Measured physical jaw geometry, safe grasp target, and cube-held detection window."""

    schema: int
    robot_id: str
    cube_width_mm: float
    empty_closed_pct: float
    cube_contact_pct: float
    full_open_pct: float
    open_cmd_pct: float
    grasp_cmd_pct: float
    held_cube_measured_pct: float
    empty_at_grasp_cmd_pct: float
    jaw_cube_min_pct: float
    jaw_cube_max_pct: float
    max_hold_load_fraction: float
    passive_samples: tuple[PassiveJawSample, ...]
    powered_steps: tuple[PoweredGraspStep, ...]

    def is_cube_grasped(self, measured_pct: float) -> bool:
        """True when the measured jaw angle sits inside the calibrated held-cube window."""
        return self.jaw_cube_min_pct <= measured_pct <= self.jaw_cube_max_pct

    def gap_mm_from_pct(self, position_pct: float) -> float:
        """Estimate physical jaw opening (mm) by piecewise linear interpolation of passive samples."""
        ordered = sorted(self.passive_samples, key=lambda s: s.position_pct)
        pcts = [s.position_pct for s in ordered]
        gaps = [s.gap_mm for s in ordered]
        return float(np.interp(position_pct, pcts, gaps))

    def pct_from_gap_mm(self, gap_mm: float) -> float:
        """Estimate LeRobot gripper percent from a target jaw width (mm)."""
        ordered = sorted(self.passive_samples, key=lambda s: s.gap_mm)
        gaps = [s.gap_mm for s in ordered]
        pcts = [s.position_pct for s in ordered]
        return float(np.interp(gap_mm, gaps, pcts))

    def to_dict(self) -> dict[str, object]:
        """Serialize calibration record to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> Self:
        """Deserialize a calibration dictionary into typed frozen dataclasses."""
        passive = tuple(PassiveJawSample(**s) for s in raw["passive_samples"])  # type: ignore[arg-type]
        powered = tuple(PoweredGraspStep(**s) for s in raw["powered_steps"])  # type: ignore[arg-type]
        fields = {k: v for k, v in raw.items() if k not in ("passive_samples", "powered_steps")}
        return cls(**fields, passive_samples=passive, powered_steps=powered)  # type: ignore[arg-type]


@runtime_checkable
class GripperCalibrationSource(Protocol):
    """Repository protocol for loading and saving physical gripper calibrations."""

    def load(self) -> GripperCalibration:
        """Load the stored gripper calibration."""
        ...

    def save(self, calibration: GripperCalibration) -> Path:
        """Persist a gripper calibration and return the saved path."""
        ...


class GripperCalibrationRepository:
    """JSON repository for `data/calibration/gripper_calibration.json`."""

    def __init__(self, path: Path | str = DEFAULT_GRIPPER_CALIBRATION_FILE) -> None:
        """Bind repository to a JSON path without performing I/O."""
        self.path = resolve_project_path(path)

    def load(self) -> GripperCalibration:
        """Read and deserialize the saved `GripperCalibration` JSON."""
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return GripperCalibration.from_dict(raw)

    def save(self, calibration: GripperCalibration) -> Path:
        """Write formatted `GripperCalibration` JSON to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(calibration.to_dict(), indent=2) + "\n", encoding="utf-8")
        return self.path


def derive_gripper_calibration(
    robot_id: str,
    cube_width_mm: float,
    passive_samples: tuple[PassiveJawSample, ...],
    powered_steps: tuple[PoweredGraspStep, ...],
    empty_at_grasp_cmd_pct: float,
    cfg: GripperCalibrationConfig = GripperCalibrationConfig(),
) -> GripperCalibration:
    """Derive safe open/grasp commands and grasp-detection bounds from Stage 1 + Stage 2 data."""
    empty_pct, contact_pct, full_open_pct = _extract_passive_landmarks(passive_samples, cube_width_mm)
    chosen = select_grasp_step(powered_steps, cfg)
    separation = chosen.measured_pct - empty_at_grasp_cmd_pct
    if separation < cfg.min_detection_separation_pct:
        raise ValueError(
            f"Insufficient separation ({separation:.2f}%) between held cube ({chosen.measured_pct:.2f}%) "
            f"and empty close ({empty_at_grasp_cmd_pct:.2f}%)"
        )
    midpoint = (empty_at_grasp_cmd_pct + chosen.measured_pct) / 2.0
    jaw_min = max(midpoint, chosen.measured_pct - cfg.detection_margin_pct)
    jaw_max = min(full_open_pct, max(contact_pct, chosen.measured_pct) + cfg.detection_margin_pct)
    open_cmd = min(full_open_pct, contact_pct + cfg.open_clearance_pct)
    return GripperCalibration(
        schema=cfg.schema_version,
        robot_id=robot_id,
        cube_width_mm=float(cube_width_mm),
        empty_closed_pct=empty_pct,
        cube_contact_pct=contact_pct,
        full_open_pct=full_open_pct,
        open_cmd_pct=open_cmd,
        grasp_cmd_pct=chosen.cmd_pct,
        held_cube_measured_pct=chosen.measured_pct,
        empty_at_grasp_cmd_pct=float(empty_at_grasp_cmd_pct),
        jaw_cube_min_pct=jaw_min,
        jaw_cube_max_pct=jaw_max,
        max_hold_load_fraction=chosen.max_load_fraction,
        passive_samples=tuple(sorted(passive_samples, key=lambda s: s.gap_mm)),
        powered_steps=tuple(powered_steps),
    )


def _extract_passive_landmarks(
    samples: tuple[PassiveJawSample, ...], cube_width_mm: float
) -> tuple[float, float, float]:
    """Validate strictly increasing passive samples and return (empty, cube_touch, full_open) %."""
    if len(samples) < 3:
        raise ValueError("At least 3 passive samples (empty_closed, cube_touch, full_open) are required")
    ordered = sorted(samples, key=lambda s: s.gap_mm)
    for prev, curr in zip(ordered[:-1], ordered[1:], strict=True):
        if curr.position_pct <= prev.position_pct:
            raise ValueError("Passive jaw position_pct must strictly increase with gap_mm")
    contact = min(ordered, key=lambda s: abs(s.gap_mm - cube_width_mm))
    return ordered[0].position_pct, contact.position_pct, ordered[-1].position_pct


def select_grasp_step(
    steps: tuple[PoweredGraspStep, ...], cfg: GripperCalibrationConfig
) -> PoweredGraspStep:
    """Pick the gentlest safe firm step meeting `min_squeeze_pct`, else the deepest safe firm step."""
    candidates = [s for s in steps if s.held_firmly and s.max_load_fraction <= cfg.max_safe_load_fraction]
    if not candidates:
        raise ValueError(f"No firm grasp step found within max_safe_load_fraction={cfg.max_safe_load_fraction:.2f}")
    observable = [s for s in candidates if (s.measured_pct - s.cmd_pct) >= cfg.min_squeeze_pct]
    if observable:
        return max(observable, key=lambda s: s.cmd_pct)
    return min(candidates, key=lambda s: s.cmd_pct)


class PoweredSweepRunner:
    """Commands only `gripper.pos` while holding all 5 arm joints completely fixed."""

    def __init__(
        self,
        bus: JointBus,
        clock: Clock,
        cfg: GripperCalibrationConfig = GripperCalibrationConfig(),
        sim_cfg: SimConfig = SimConfig(),
    ) -> None:
        self._bus = bus
        self._clock = clock
        self._cfg = cfg
        self._gripper_joint = sim_cfg.gripper_joint
        self._gripper_key = pos_key(sim_cfg.gripper_joint)
        self._arm_hold: dict[str, float] | None = None

    def latch_arm_pose(self) -> dict[str, float]:
        """Read and freeze the current arm pose so only the gripper ever moves."""
        present = self._bus.read_positions()
        self._arm_hold = dict(present)
        return dict(present)

    def command_gripper(self, target_pct: float) -> float:
        """Hold all arm joints fixed, smoothly ramp gripper to `target_pct`, settle, and read back."""
        if self._arm_hold is None:
            self.latch_arm_pose()
        clamped = float(np.clip(target_pct, self._cfg.min_cmd_pct, self._cfg.max_cmd_pct))
        start = float(self._bus.read_positions()[self._gripper_key])
        n_steps = max(1, math.ceil(abs(clamped - start) / self._cfg.ramp_step_pct))
        last_sent = start
        for k in range(1, n_steps + 1):
            last_sent = self._send_gripper(start + (clamped - start) * k / n_steps)
            if k < n_steps:
                self._clock.sleep(self._cfg.ramp_dt_s)
        self._finish_clamped_ramp(clamped, last_sent)
        self._clock.sleep(self._cfg.powered_settle_s)
        return float(self._bus.read_positions()[self._gripper_key])

    def _send_gripper(self, target_pct: float) -> float:
        """Send one arm-held gripper goal and return the actual (possibly clipped) goal sent."""
        assert self._arm_hold is not None
        goal = dict(self._arm_hold)
        goal[self._gripper_key] = target_pct
        sent = self._bus.send_positions(goal)
        return float(sent[self._gripper_key])

    def _finish_clamped_ramp(self, target_pct: float, last_sent: float) -> None:
        """Continue stepping if LeRobot clipped the final goal due to servo lag."""
        for _ in range(self._cfg.ramp_max_extra_steps):
            if abs(last_sent - target_pct) <= 1e-3:
                return
            if self._read_gripper_load() > self._cfg.max_safe_load_fraction:
                return
            self._clock.sleep(self._cfg.ramp_dt_s)
            last_sent = self._send_gripper(target_pct)

    def measure_hold(self, target_pct: float) -> tuple[float, float, float]:
        """Command `target_pct`, hold for `hold_duration_s`, and return (measured_pct, mean_load, max_load)."""
        measured = self.command_gripper(target_pct)
        n_polls = max(1, math.ceil(self._cfg.hold_duration_s / self._cfg.hold_poll_s))
        loads: list[float] = []
        positions: list[float] = [measured]
        for _ in range(n_polls):
            self._clock.sleep(self._cfg.hold_poll_s)
            positions.append(float(self._bus.read_positions()[self._gripper_key]))
            loads.append(self._read_gripper_load())
        finite_loads = [v for v in loads if np.isfinite(v)]
        mean_load = float(np.mean(finite_loads)) if finite_loads else 0.0
        max_load = float(np.max(finite_loads)) if finite_loads else 0.0
        return float(np.mean(positions)), mean_load, max_load

    def sweep_inward(
        self,
        start_pct: float,
        floor_pct: float,
        confirm_firm: Callable[[PoweredGraspStep], bool],
        on_step: Callable[[PoweredGraspStep], None] | None = None,
    ) -> tuple[PoweredGraspStep, ...]:
        """Step inward from `start_pct` down to `floor_pct` until firm + observable squeeze or load cap."""
        self.latch_arm_pose()
        steps: list[PoweredGraspStep] = []
        cmd = float(start_pct)
        firm_confirmed = False
        while cmd >= floor_pct - 1e-6:
            step, firm_confirmed, stop = self._run_sweep_step(cmd, firm_confirmed, confirm_firm)
            steps.append(step)
            if on_step is not None:
                on_step(step)
            if stop:
                break
            cmd -= self._cfg.step_pct
        return tuple(steps)

    def _run_sweep_step(
        self,
        cmd: float,
        firm_confirmed: bool,
        confirm_firm: Callable[[PoweredGraspStep], bool],
    ) -> tuple[PoweredGraspStep, bool, bool]:
        """Execute one sweep hold measurement and return `(step, firm_confirmed, should_stop)`."""
        measured, mean_load, max_load = self.measure_hold(cmd)
        if max_load > self._cfg.max_safe_load_fraction:
            return PoweredGraspStep(cmd, measured, mean_load, max_load, held_firmly=False), firm_confirmed, True
        probe = PoweredGraspStep(cmd, measured, mean_load, max_load, held_firmly=firm_confirmed)
        firm = firm_confirmed or bool(confirm_firm(probe))
        step = PoweredGraspStep(cmd, measured, mean_load, max_load, held_firmly=firm)
        done = firm and (measured - cmd) >= self._cfg.min_squeeze_pct
        return step, firm, done

    def _read_gripper_load(self) -> float:
        """Read `load_fraction` for the gripper motor from `JointBus.read_status()`."""
        for status in self._bus.read_status():
            if status.name == self._gripper_joint:
                return float(status.load_fraction)
        return 0.0
