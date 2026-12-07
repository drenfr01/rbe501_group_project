"""TDD tests for PhysicalPickPlaceRunner (Rungs A/B/C), retry recovery, and TrialArtifactRepository."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rbe_501_so101.config import (
    HardwareConfig,
    IKConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
)
from rbe_501_so101.app.wiring import build_physical_planner
from rbe_501_so101.planning import PhysicalTrajectoryPlanner
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.hardware.bus import FakeJointBus
from rbe_501_so101.hardware.clock import FakeClock
from rbe_501_so101.hardware.gripper_calibration import (
    GripperCalibration,
    PassiveJawSample,
    PoweredGraspStep,
    derive_gripper_calibration,
)
from rbe_501_so101.hardware.joint_mapping import JointMap, pos_key
from rbe_501_so101.hardware.pick_place_runner import (
    PhysicalPickPlaceRunner,
    RungMode,
    TrialArtifactRepository,
)
from rbe_501_so101.hardware.real_backend import LeRobotSo101Backend
from rbe_501_so101.safety.monitor import SafetyMonitor
from rbe_501_so101.kinematics import PositionIKSolver
from rbe_501_so101.perception.geometry import Pose
from rbe_501_so101.perception.localization import SceneEstimate
from rbe_501_so101.perception.stationary_capture import (
    StationaryCaptureConfig,
    StationarySceneCapturer,
)


class _CubeAwareFakeBus(FakeJointBus):
    """`FakeJointBus` that holds the gripper jaw at `cube_hold_pct` when a cube is present."""

    def __init__(self, *args, cube_hold_pct: float | None = 35.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.cube_hold_pct = cube_hold_pct
        self._grip_key = pos_key("gripper")

    def _step(self) -> None:
        super()._step()
        if self.cube_hold_pct is not None and self.positions[self._grip_key] < self.cube_hold_pct:
            self.positions[self._grip_key] = self.cube_hold_pct


class _CannedEstimateSource:
    """Cycles through Photo 1 / Photo 2 `SceneEstimate` fixtures."""

    def __init__(self, estimates: list[SceneEstimate]) -> None:
        self._estimates = estimates
        self._idx = 0

    def capture_estimate(self) -> SceneEstimate:
        est = self._estimates[min(self._idx, len(self._estimates) - 1)]
        self._idx += 1
        return est


def _sample_gripper_cal() -> GripperCalibration:
    passive = (
        PassiveJawSample("empty_closed", 0.0, 4.0),
        PassiveJawSample("cube_touch", 25.4, 38.0),
        PassiveJawSample("open_mid", 40.0, 62.0),
        PassiveJawSample("full_open", 55.0, 95.0),
    )
    powered = (
        PoweredGraspStep(34.0, 36.5, 0.20, 0.25, held_firmly=False),
        PoweredGraspStep(30.0, 35.0, 0.30, 0.38, held_firmly=True),
    )
    return derive_gripper_calibration("test_arm", 25.4, passive, powered, empty_at_grasp_cmd_pct=27.0)


def _make_estimate(cube_xy: tuple[float, float], dest_xy: tuple[float, float], yaw: float = 0.0) -> SceneEstimate:
    return SceneEstimate(
        base_from_cube=Pose.euler_z(yaw, [cube_xy[0], cube_xy[1], 0.01761]),
        base_from_destination=Pose.euler_z(0.0, [dest_xy[0], dest_xy[1], 0.01761]),
        base_from_camera=Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
        cube_tag_ids=(1,),
        anchor_ids=(0, 6),
        timestamp_s=1.0,
    )


def _make_runner(
    estimates: list[SceneEstimate],
    *,
    cube_hold_pct: float | None = 35.0,
    cfg: PhysicalPickPlaceConfig | None = None,
) -> tuple[PhysicalPickPlaceRunner, _CubeAwareFakeBus]:
    env_cfg = PhysicalEnvironmentConfig()
    pp_cfg = cfg or PhysicalPickPlaceConfig(
        stationary_frames=2,
        hold_duration_s=0.1,
        ramp_duration_s=0.1,
        grasp_settle_steps=3,
        grasp_confirm_steps=2,
        relax_steps=2,
        release_settle_steps=2,
    )
    hw = HardwareConfig(home_ramp_s=0.1, settle_s=0.05, rest_ramp_s=0.1, limit_margin_rad=math.radians(2.0))
    sim_cfg = env_cfg.sim_config()
    model = load_sim_model(sim_cfg)
    ids = ModelIndices.from_model(model, sim_cfg)
    jmap = JointMap.from_model(model, sim_cfg, hw)
    safety = SafetyMonitor(model, ids, sim_cfg, env_cfg.safety_config(manipulation=True))
    fk = PositionIKSolver(model, ids, sim_cfg, IKConfig())
    obs_start = {k.removesuffix(".pos"): v for k, v in jmap.to_lerobot(np.deg2rad(pp_cfg.observation_deg)).items()}
    bus = _CubeAwareFakeBus(
        sim_cfg.joints,
        start_deg=obs_start,
        limits={**{j: (-120.0, 120.0) for j in sim_cfg.arm_joints}, sim_cfg.gripper_joint: (0.0, 100.0)},
        cube_hold_pct=cube_hold_pct,
    )
    backend = LeRobotSo101Backend(bus, jmap, safety, fk, model, sim_cfg, hw, FakeClock(), home_deg=pp_cfg.observation_deg)
    planner = build_physical_planner(
        env_cfg, pp_cfg, calibration_path=None, joint_limits=backend.joint_limits()
    )
    capturer = StationarySceneCapturer(_CannedEstimateSource(estimates), StationaryCaptureConfig.from_pick_place(pp_cfg))
    runner = PhysicalPickPlaceRunner(
        backend=backend,
        capturer=capturer,
        planner=planner,
        gripper_cal=_sample_gripper_cal(),
        env_cfg=env_cfg,
        cfg=pp_cfg,
    )
    return runner, bus


def test_rung_a_hover_succeeds_without_closing_gripper() -> None:
    """Rung A hovers +6 cm over cube and returns to observation without ever closing the jaw."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)
    runner, bus = _make_runner([_make_estimate(pickup, dest, math.radians(-91.5))] * 4)
    result = runner.run(RungMode.HOVER)

    assert result.success
    assert result.failure_reason == ""
    assert result.photo1 is not None
    assert result.photo2 is None
    assert any(t.to_phase == "hover" for t in result.transitions)
    # Jaw stayed open (never closed down to grasp_cmd_pct=30%).
    min_grip_sent = min(cmd[pos_key("gripper")] for cmd in bus.sent)
    assert min_grip_sent > 40.0


def test_rung_b_pick_lift_confirms_grasp_and_detects_empty_air_failure() -> None:
    """Rung B succeeds when cube holds jaw at 35%, and fails cleanly on empty air (27%)."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)

    runner_ok, _ = _make_runner([_make_estimate(pickup, dest, 0.0)] * 4, cube_hold_pct=35.0)
    res_ok = runner_ok.run(RungMode.PICK_LIFT)
    assert res_ok.success
    assert any(t.to_phase == "lift" for t in res_ok.transitions)

    # Empty air: jaw closes past jaw_cube_min_pct -> grasp_not_confirmed.
    runner_empty, _ = _make_runner([_make_estimate(pickup, dest, 0.0)] * 4, cube_hold_pct=None)
    res_empty = runner_empty.run(RungMode.PICK_LIFT, max_retries=0)
    assert not res_empty.success
    assert res_empty.failure_reason == "grasp_not_confirmed"


def test_rung_c_full_executes_all_phases_verifies_photo2_and_persists_artifact(tmp_path: Path) -> None:
    """Rung C completes full transfer, verifies Photo 2 within 10 mm, and saves structured trial JSON."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)
    placed = (0.20512, 0.07657)  # 3.6 mm from dest -> passes 10 mm tolerance
    # 2 frames for Photo 1, then 2 frames for Photo 2.
    estimates = [
        _make_estimate(pickup, dest, math.radians(-91.5)),
        _make_estimate(pickup, dest, math.radians(-91.5)),
        _make_estimate(placed, dest, 0.0),
        _make_estimate(placed, dest, 0.0),
    ]
    runner, _ = _make_runner(estimates, cube_hold_pct=35.0)
    result = runner.run(RungMode.FULL)

    assert result.success
    assert result.photo2 is not None
    assert result.final_xy_error_mm is not None
    assert math.isclose(result.final_xy_error_mm, math.hypot(3.0, -2.0), abs_tol=0.1)
    phases = [t.to_phase for t in result.transitions]
    for expected in ("hover", "descend", "close", "lift", "carry", "lower", "release", "retreat", "verify"):
        assert expected in phases
    assert not any(a.phase == "lower_relax" and a.kind == "phase_near_timeout" for a in result.anomalies)

    repo = TrialArtifactRepository(tmp_path)
    saved = repo.save(result, tag="unit_test")
    assert saved.exists()
    loaded = repo.load(saved)
    assert loaded["success"] is True
    assert len(loaded["transitions"]) == len(result.transitions)  # type: ignore[arg-type]
    assert len(loaded["steps"]) == len(result.steps)  # type: ignore[arg-type]


def test_rung_c_fails_when_photo2_shows_cube_outside_10mm_tolerance() -> None:
    """Even if motion finished, Photo 2 showing 25 mm placement error must fail the trial."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)
    bad_place = (0.22712, 0.07857)  # 25 mm off
    estimates = [
        _make_estimate(pickup, dest, 0.0),
        _make_estimate(pickup, dest, 0.0),
        _make_estimate(bad_place, dest, 0.0),
        _make_estimate(bad_place, dest, 0.0),
    ]
    runner, _ = _make_runner(estimates, cube_hold_pct=35.0)
    result = runner.run(RungMode.FULL)

    assert not result.success
    assert result.failure_reason == "final_placement_error_exceeded"
    assert result.final_xy_error_mm is not None and result.final_xy_error_mm > 20.0


def test_missed_grasp_backtracks_and_retries_when_max_retries_positive() -> None:
    """With `max_retries=1`, a missed first grasp retreats, re-photographs, and succeeds on retry."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)
    estimates = [_make_estimate(pickup, dest, 0.0)] * 8
    runner, bus = _make_runner(estimates, cube_hold_pct=None)

    def _enable_cube_on_retry(transition) -> None:
        if transition.to_phase == "retry_recover":
            bus.cube_hold_pct = 35.0

    runner.on_transition = _enable_cube_on_retry
    result = runner.run(RungMode.PICK_LIFT, max_retries=1)

    assert result.success
    assert result.retries_used == 1
    assert any(t.to_phase == "retry_recover" for t in result.transitions)


def test_runner_emits_abort_transition_immediately_on_failure() -> None:
    """Failures emit an explicit `abort` transition with the exact reason for live operator logs."""
    out_of_bounds_pickup = (0.35, -0.10)  # radius > 220 mm
    dest = (0.20212, 0.07857)
    runner, _ = _make_runner([_make_estimate(out_of_bounds_pickup, dest, 0.0)] * 4, cube_hold_pct=35.0)
    seen: list[tuple[str, str]] = []
    runner.on_transition = lambda rec: seen.append((rec.to_phase, rec.reason))

    result = runner.run(RungMode.HOVER)

    assert not result.success
    assert seen[-1][0] == "abort"
    assert "radius" in seen[-1][1]
    assert result.transitions[-1].to_phase == "abort"


def test_cli_rung_a_sim_dry_run_exits_cleanly_and_writes_artifact(tmp_path: Path) -> None:
    """`run_physical_pick_place.py --rung a --sim` runs cleanly against `SimJointBus` and saves JSON."""
    from scripts.sim2real.collect.run_physical_pick_place import main

    code = main(["--rung", "a", "--sim", "--out-dir", str(tmp_path), "--tag", "smoke"])
    assert code == 0
    artifacts = list(tmp_path.glob("*rung_a_hover_smoke/trial.json"))
    assert len(artifacts) == 1
    loaded = TrialArtifactRepository(tmp_path).load(artifacts[0])
    assert loaded["success"] is True
    assert loaded["anomalies"] == []


def test_default_lag_gate_accommodates_heavy_payload_static_sag() -> None:
    """Lag gate must stay above measured 6.3 deg heavy-cube carry sag and below 10 deg LeRobot clamp."""
    cfg = PhysicalPickPlaceConfig()
    assert math.radians(8.5) <= cfg.lag_gate_rad < math.radians(10.0)


def test_vision_snapshot_summary_records_and_serializes_cube_source_and_confidence(tmp_path: Path) -> None:
    """`VisionSnapshotSummary` captures `cube_source` and `cube_confidence` and persists them to `trial.json`."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)
    cv_est = SceneEstimate(
        base_from_cube=Pose.euler_z(math.radians(42.0), [pickup[0], pickup[1], 0.01761]),
        base_from_destination=Pose.euler_z(0.0, [dest[0], dest[1], 0.01761]),
        base_from_camera=Pose.euler_z(0.0, [0.34, -0.41, 0.35]),
        cube_tag_ids=(),
        anchor_ids=(0, 6),
        timestamp_s=1.0,
        cube_source="cv_cube_3d",
        cube_confidence=0.935,
        cube_yaw_mod90=True,
    )
    runner, _ = _make_runner([cv_est] * 4)
    result = runner.run(RungMode.HOVER)

    assert result.success
    assert result.photo1 is not None
    assert result.photo1.cube_source == "cv_cube_3d"
    assert result.photo1.cube_confidence == pytest.approx(0.935, abs=1e-6)

    repo = TrialArtifactRepository(tmp_path)
    saved = repo.save(result, tag="cv_provenance")
    loaded = repo.load(saved)
    photo1 = loaded["photo1"]
    assert isinstance(photo1, dict)
    assert photo1["cube_source"] == "cv_cube_3d"
    assert photo1["cube_confidence"] == pytest.approx(0.935, abs=1e-6)


@pytest.mark.parametrize("mode", ["hybrid", "cv_only", "apriltag_only"])
def test_cli_cube_detector_flag_parses_all_three_modes(mode: str) -> None:
    """`run_physical_pick_place.py` accepts `--cube-detector {hybrid,cv_only,apriltag_only}` with `hybrid` default."""
    from scripts.sim2real.collect.run_physical_pick_place import build_parser

    parser = build_parser()
    default_args = parser.parse_args(["--rung", "a", "--sim"])
    assert default_args.cube_detector == "hybrid"

    parsed = parser.parse_args(["--rung", "a", "--sim", "--cube-detector", mode])
    assert parsed.cube_detector == mode

