"""TDD tests for Step 4: ResidualPolicy integration into PhysicalPickPlaceRunner & CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from rbe_501_so101.config import (
    HardwareConfig,
    IKConfig,
    PhysicalEnvironmentConfig,
    PhysicalPickPlaceConfig,
    RealPickPlaceRLConfig,
)
from rbe_501_so101.kinematics.model_indices import ModelIndices, load_sim_model
from rbe_501_so101.envs.real_pick_place_obs import ACTIVE_PHASES, ARM_DOF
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
from rbe_501_so101.perception.stationary_capture import StationaryCaptureConfig, StationarySceneCapturer
from rbe_501_so101.app.wiring import build_physical_planner
from rbe_501_so101.planning import PhysicalTrajectoryPlanner
from rbe_501_so101.rl.real_pick_place_train import RealPickPlacePolicyRepository
from scripts.sim2real.collect.run_physical_pick_place import build_parser, main as cli_main


class _CubeAwareFakeBus(FakeJointBus):
    """Fake bus holding the gripper jaw at `cube_hold_pct` when a cube is between pads."""

    def __init__(self, *args, cube_hold_pct: float = 35.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._hold_pct = cube_hold_pct
        self._grip_key = pos_key("gripper")

    def _step(self) -> None:
        super()._step()
        if self.positions[self._grip_key] < self._hold_pct:
            self.positions[self._grip_key] = self._hold_pct


class _CannedEstimateSource:
    """Returns canned Photo 1 / Photo 2 estimates sequentially."""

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
    powered = (PoweredGraspStep(30.0, 35.0, 0.30, 0.38, held_firmly=True),)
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


def _make_runner_parts(estimates: list[SceneEstimate]) -> dict[str, object]:
    env_cfg = PhysicalEnvironmentConfig()
    pp_cfg = PhysicalPickPlaceConfig(
        stationary_frames=2, hold_duration_s=0.1, ramp_duration_s=0.1,
        grasp_settle_steps=3, grasp_confirm_steps=2, relax_steps=2, release_settle_steps=2,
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
        sim_cfg.joints, start_deg=obs_start,
        limits={**{j: (-120.0, 120.0) for j in sim_cfg.arm_joints}, sim_cfg.gripper_joint: (0.0, 100.0)},
    )
    backend = LeRobotSo101Backend(bus, jmap, safety, fk, model, sim_cfg, hw, FakeClock(), home_deg=pp_cfg.observation_deg)
    planner = build_physical_planner(env_cfg, pp_cfg, calibration_path=None, joint_limits=backend.joint_limits())
    capturer = StationarySceneCapturer(_CannedEstimateSource(estimates), StationaryCaptureConfig.from_pick_place(pp_cfg))
    return dict(backend=backend, capturer=capturer, planner=planner, gripper_cal=_sample_gripper_cal(), env_cfg=env_cfg, cfg=pp_cfg)


class _SaturatedPolicy:
    """Adversarial policy returning out-of-range +100 actions to verify hard residual clamping."""

    def reset(self) -> None:
        """No internal state."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return huge values that must be clipped to `[-1, 1]` before scaling."""
        return np.full(ARM_DOF, 100.0, dtype=np.float32)


class _NanPolicy:
    """Faulty policy returning NaNs to verify immediate safe abort."""

    def reset(self) -> None:
        """No internal state."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return NaN vector."""
        return np.full(ARM_DOF, np.nan, dtype=np.float32)


class _SmallBiasPolicy:
    """Smooth constant small residual policy (+0.25 normalized = +2.0 deg) for deterministic verification."""

    def __init__(self) -> None:
        self.reset_calls = 0
        self.predict_calls = 0

    def reset(self) -> None:
        """Count resets per attempt."""
        self.reset_calls += 1

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return gentle bounded residual across all active phases."""
        assert obs.shape == (139,) and obs.dtype == np.float32
        self.predict_calls += 1
        return np.array([0.25, -0.20, 0.15, -0.10, 0.05], dtype=np.float32)


def test_runner_with_residual_policy_runs_rung_c_and_logs_residuals(tmp_path: Path) -> None:
    """PhysicalPickPlaceRunner applies bounded residuals only in active phases and persists telemetry."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)
    estimates = [
        _make_estimate(pickup, dest, math.radians(-91.5)),
        _make_estimate(pickup, dest, math.radians(-91.5)),
        _make_estimate(dest, dest, 0.0),
        _make_estimate(dest, dest, 0.0),
    ]
    parts = _make_runner_parts(estimates)
    policy = _SmallBiasPolicy()
    rl_cfg = RealPickPlaceRLConfig(max_residual_rad=math.radians(8.0), end_settle_steps=4)
    runner = PhysicalPickPlaceRunner(
        **parts,
        residual_policy=policy,
        residual_rl_cfg=rl_cfg,
        policy_info={"policy_dir": "test_bias", "policy_tag": "unit"},
    )

    result = runner.run(RungMode.FULL)
    assert result.success is True, result.failure_reason
    assert policy.reset_calls == 1
    assert policy.predict_calls > 10
    assert result.policy_info == {"policy_dir": "test_bias", "policy_tag": "unit"}

    active_steps = [s for s in result.steps if s.phase in ACTIVE_PHASES]
    passive_steps = [s for s in result.steps if s.phase not in ACTIVE_PHASES]
    assert len(active_steps) > 0 and len(passive_steps) > 0
    assert any(max(abs(v) for v in s.residual_deg) > 1.0 for s in active_steps)
    assert all(max(abs(v) for v in s.residual_deg) <= 8.01 for s in active_steps)
    assert all(all(abs(v) < 1e-6 for v in s.residual_deg) for s in passive_steps)

    saved = TrialArtifactRepository(tmp_path).save(result, tag="rl_test")
    payload = json.loads(saved.read_text(encoding="utf-8"))
    assert payload["policy_info"] == {"policy_dir": "test_bias", "policy_tag": "unit"}
    assert "residual_deg" in payload["steps"][0]


def test_runner_clamps_saturated_residual_and_aborts_on_nan_policy() -> None:
    """Out-of-bounds actions are strictly capped at `max_residual_rad`, and NaNs trigger SafetyAbort."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)
    estimates = [_make_estimate(pickup, dest, math.radians(-91.5))] * 4

    rl_cfg = RealPickPlaceRLConfig(max_residual_rad=math.radians(4.0))
    clamped_runner = PhysicalPickPlaceRunner(
        **_make_runner_parts(estimates),
        residual_policy=_SaturatedPolicy(),
        residual_rl_cfg=rl_cfg,
    )
    res_clamped = clamped_runner.run(RungMode.PICK_LIFT)
    active = [s for s in res_clamped.steps if s.phase in ACTIVE_PHASES]
    assert len(active) > 0
    assert all(max(abs(v) for v in s.residual_deg) <= 4.01 for s in active)

    nan_runner = PhysicalPickPlaceRunner(
        **_make_runner_parts(estimates),
        residual_policy=_NanPolicy(),
        residual_rl_cfg=rl_cfg,
    )
    res_nan = nan_runner.run(RungMode.PICK_LIFT)
    assert res_nan.success is False
    assert "non-finite" in res_nan.failure_reason.lower()


def test_runner_settles_at_hover_before_starting_rl_descend() -> None:
    """When `ramp_to(hover)` finishes with lag, RL mode waits at hover until settled before `descend`."""
    pickup = (0.22618, -0.10467)
    dest = (0.20212, 0.07857)
    estimates = [_make_estimate(pickup, dest, math.radians(-91.5))] * 4
    parts = _make_runner_parts(estimates)
    backend = parts["backend"]
    orig_ramp = backend.ramp_to

    def _lagging_ramp(goal_q: np.ndarray, duration_s: float):
        state = orig_ramp(goal_q, duration_s)
        # Simulate real SO-101 shoulder_lift lagging 40 deg behind q_cmd right after hover ramp.
        if goal_q[1] > -0.5:
            bus = backend._bus
            key = pos_key("shoulder_lift")
            bus.positions[key] -= 40.0
            orig_step = bus._step

            def _slewed_step() -> None:
                prev = bus.positions[key]
                orig_step()
                bus.positions[key] = prev + float(np.clip(bus.positions[key] - prev, -5.0, 5.0))

            bus._step = _slewed_step  # type: ignore[method-assign]
            state = backend.step()
        return state

    backend.ramp_to = _lagging_ramp  # type: ignore[method-assign]
    runner = PhysicalPickPlaceRunner(
        **parts,
        residual_policy=_SmallBiasPolicy(),
        residual_rl_cfg=RealPickPlaceRLConfig(max_residual_rad=math.radians(8.0)),
    )
    result = runner.run(RungMode.PICK_LIFT)
    assert result.success is True, result.failure_reason
    desc_steps = [s for s in result.steps if s.phase == "descend"]
    assert len(desc_steps) > 0
    first = desc_steps[0]
    first_err_deg = float(np.max(np.abs(np.rad2deg(np.array(first.q_cmd[:5]) - np.array(first.qpos[:5])))))
    assert first_err_deg <= math.degrees(parts["cfg"].lag_gate_rad) + 1.0


def test_cli_accepts_policy_flags_and_runs_sim_with_trained_checkpoint(tmp_path: Path) -> None:
    """CLI `--policy` + `--policy-tag` loads a trained SAC checkpoint and runs Rung B in `--sim`."""
    parser = build_parser()
    args = parser.parse_args(["--rung", "c", "--sim", "--policy", "models/real_pick_place/sac_100k_v2_s0", "--policy-tag", "best"])
    assert args.policy == Path("models/real_pick_place/sac_100k_v2_s0")
    assert args.policy_tag == "best"

    ckpt_dir = Path("models/real_pick_place/sac_100k_v2_s0")
    if ckpt_dir.is_dir():
        policy = RealPickPlacePolicyRepository(ckpt_dir).load_policy("best")
        rl_cfg = RealPickPlacePolicyRepository(ckpt_dir).load_rl_config()
        assert policy.obs_dim == 139
        pickup = (0.22618, -0.10467)
        dest = (0.20212, 0.07857)
        estimates = [
            _make_estimate(pickup, dest, math.radians(-91.5)),
            _make_estimate(pickup, dest, math.radians(-91.5)),
            _make_estimate(dest, dest, 0.0),
            _make_estimate(dest, dest, 0.0),
        ]
        runner = PhysicalPickPlaceRunner(
            **_make_runner_parts(estimates),
            residual_policy=policy,
            residual_rl_cfg=rl_cfg,
            policy_info={"policy_dir": str(ckpt_dir), "policy_tag": "best"},
        )
        res = runner.run(RungMode.FULL)
        assert res.success is True, f"Safety projection shield should prevent mid-lower abort: {res.failure_reason}"
        rc = cli_main(["--rung", "a", "--sim", "--policy", str(ckpt_dir), "--out-dir", str(tmp_path), "--no-save"])
        assert rc == 0
