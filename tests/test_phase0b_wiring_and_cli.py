"""TDD tests for Phase 0B Slice 0B-4: 3-axis registries, fail-closed VecNormalize, 3-blue sim, shadow mode, and CLI."""

from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rbe_501_so101.app.wiring import _default_sim_scene_layout, build_task_runner
from rbe_501_so101.config import PhysicalEnvironmentConfig
from rbe_501_so101.core.enums import ObsSchema
from rbe_501_so101.core.types import RungMode
from rbe_501_so101.rl.policy_repo import PolicyCompatibilityError, TaskPolicyRepository


class _TinyObsEnv(gym.Env[np.ndarray, np.ndarray]):
    def __init__(self, obs_dim: int = 139) -> None:
        super().__init__()
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}


def test_three_axis_registries_and_stubs() -> None:
    """Perception, Planner, and Controller registries support listing, errors, and Phase 2/4 stubs."""
    from rbe_501_so101.app.registries import (
        default_controller_registry,
        default_perception_registry,
        default_planner_registry,
    )

    p_reg = default_perception_registry()
    assert {"apriltag", "cv", "hybrid", "yolo_seg", "gemini_er"}.issubset(p_reg.list_keys())
    with pytest.raises(NotImplementedError, match="Phase 2"):
        p_reg.get("yolo_seg")()
    with pytest.raises(NotImplementedError, match="Phase 4"):
        p_reg.get("gemini_er")()

    pl_reg = default_planner_registry()
    assert {"fsm", "gemini_er"}.issubset(pl_reg.list_keys())
    with pytest.raises(NotImplementedError, match="Phase 4"):
        pl_reg.get("gemini_er")()

    c_reg = default_controller_registry()
    assert {"classical", "residual_sac"}.issubset(c_reg.list_keys())
    with pytest.raises(KeyError):
        c_reg.get("nonexistent")


def test_policy_repo_fails_closed_on_unloadable_vecnormalize(tmp_path: Path) -> None:
    """`TaskPolicyRepository.load_policy()` must never silently skip `vecnormalize*.pkl`."""
    run_dir = tmp_path / "sac_run"
    repo = TaskPolicyRepository(run_dir)
    vec_env = VecNormalize(DummyVecEnv([lambda: _TinyObsEnv(139)]), norm_obs=True, norm_reward=False)
    model = SAC("MlpPolicy", vec_env, learning_starts=1, buffer_size=64, batch_size=8, device="cpu")
    model.learn(total_timesteps=2)
    repo.save_checkpoint(model, vec_env, tag="best")
    vec_sha = hashlib.sha256(repo.vec_norm_path("best").read_bytes()).hexdigest()
    repo.save_metadata(
        task="stacking",
        obs_schema=ObsSchema.REAL_PICK_PLACE_V1,
        obs_dim=139,
        history_len=6,
        max_residual_rad=0.1,
        vecnormalize_sha256=vec_sha,
    )

    # Without dummy_env_factory -> MUST FAIL CLOSED.
    with pytest.raises(PolicyCompatibilityError, match="VecNormalize"):
        repo.load_policy("best", expected_task="stacking", dummy_env_factory=None)

    # With dummy_env_factory -> loads cleanly and normalizes.
    loaded = repo.load_policy("best", expected_task="stacking", dummy_env_factory=lambda: _TinyObsEnv(139))
    assert loaded.metadata.vecnormalize_sha256 == vec_sha
    act = loaded.predict(np.zeros(139, dtype=np.float32))
    assert act.shape == (5,)

    # Corrupted SHA -> MUST FAIL CLOSED.
    repo.vec_norm_path("best").write_bytes(pickle.dumps({"corrupt": True}))
    with pytest.raises(PolicyCompatibilityError, match="sha256|SHA"):
        repo.load_policy("best", expected_task="stacking", dummy_env_factory=lambda: _TinyObsEnv(139))

    # Missing vecnormalize file when SHA expected -> MUST FAIL CLOSED.
    repo.vec_norm_path("best").unlink()
    with pytest.raises(PolicyCompatibilityError, match="missing|VecNormalize"):
        repo.load_policy("best", expected_task="stacking", dummy_env_factory=lambda: _TinyObsEnv(139))


def test_sim_stacking_uses_three_identical_blue_cubes() -> None:
    """`stacking` --sim spawns 3 identical blue cubes while `pick_place` stays unchanged."""
    env_cfg = PhysicalEnvironmentConfig()
    stack_layout = _default_sim_scene_layout("stacking", env_cfg)
    assert len(stack_layout.specs) == 3
    for spec in stack_layout.specs:
        assert spec.rgba == pytest.approx((0.15, 0.35, 0.85, 1.0))

    pp_layout = _default_sim_scene_layout("pick_place", env_cfg)
    assert len(pp_layout.specs) == 1


def test_cli_axes_goal_rejection_dry_run_and_provenance(tmp_path: Path) -> None:
    """CLI rejects --goal with --planner fsm, supports --dry-run, and logs axes/overrides/latencies."""
    # Reject --goal with --planner fsm -> exit code 2.
    bad = subprocess.run(
        [sys.executable, "scripts/runs/run_task.py", "--task", "stacking", "--sim", "--planner", "fsm", "--goal", "stack"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2

    # Dry-run shadow mode succeeds and records provenance fields.
    ok = subprocess.run(
        [
            sys.executable,
            "scripts/runs/run_task.py",
            "--task",
            "stacking",
            "--rung",
            "a",
            "--sim",
            "--controller",
            "classical",
            "--perception",
            "hybrid",
            "--planner",
            "fsm",
            "--lowering",
            "guarded",
            "--downward-ff-scale",
            "0.5",
            "--dry-run",
            "--trials-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, f"STDOUT:\n{ok.stdout}\nSTDERR:\n{ok.stderr}"
    trial_file = next((tmp_path / "stacking").rglob("trial.json"))
    payload = json.loads(trial_file.read_text(encoding="utf-8"))
    prov = payload["calibration_provenance"]
    assert prov["axes"] == {"perception": "hybrid", "planner": "fsm", "controller": "classical", "lowering": "guarded"}
    assert "config_overrides" in prov
    assert "stage_latencies_ms" in payload["metrics"]
    assert payload["failure_category"] == "none"


def test_controller_registry_classical_rejects_policy_and_sim_runner_shadow_mode() -> None:
    """Classical controller rejects --policy; dry_run works without live motor bus."""
    with pytest.raises(ValueError, match="classical"):
        build_task_runner("stacking", mode="sim", controller="classical", policy_dir=Path("nonexistent"))

    runner = build_task_runner("stacking", mode="sim", dry_run=True, controller="classical")
    try:
        res = runner.run(rung=RungMode.HOVER)
        assert res.success is True
    finally:
        runner.close()


def test_build_task_runner_loads_vecnormalize_with_lowering_and_ff_overrides(tmp_path: Path) -> None:
    """`build_task_runner` loads `VecNormalize` via `_DummyObsEnv` and supports RL-transport + guarded-lowering ablation."""
    from rbe_501_so101.tasks.skills.lowering import GuardedLoweringStrategy

    run_dir = tmp_path / "vec_sac_run"
    repo = TaskPolicyRepository(run_dir)
    vec_env = VecNormalize(DummyVecEnv([lambda: _TinyObsEnv(139)]), norm_obs=True, norm_reward=False)
    model = SAC("MlpPolicy", vec_env, learning_starts=1, buffer_size=64, batch_size=8, device="cpu")
    model.learn(total_timesteps=2)
    repo.save_checkpoint(model, vec_env, tag="best")
    vec_sha = hashlib.sha256(repo.vec_norm_path("best").read_bytes()).hexdigest()
    repo.save_metadata(
        task="stacking",
        obs_schema=ObsSchema.REAL_PICK_PLACE_V1,
        obs_dim=139,
        history_len=6,
        max_residual_rad=0.09,
        downward_ff_scale=0.6,
        held_jaw_offset_m=0.002,
        vecnormalize_sha256=vec_sha,
    )

    runner = build_task_runner(
        "stacking",
        mode="sim",
        policy_dir=run_dir,
        lowering="guarded",
        downward_ff_scale=0.3,
    )
    try:
        assert isinstance(runner.ctx.lowering_strategy, GuardedLoweringStrategy)
        assert runner.ctx.config.feedforward_grasp.downward_gravity_ff_scale == pytest.approx(0.3)
        assert runner.ctx.config.feedforward_grasp.held_jaw_offset_m == pytest.approx(0.002)
        assert runner.policy is not None
        act = runner.policy.predict(np.zeros(139, dtype=np.float32))
        assert act.shape == (5,)
    finally:
        runner.close()


def test_wiring_and_registry_validation_errors() -> None:
    """Invalid mode, missing `--policy` for `residual_sac`, unknown lowering, and duplicate registry keys fail cleanly."""
    from rbe_501_so101.app.registries import default_perception_registry

    with pytest.raises(ValueError, match="Unsupported mode"):
        build_task_runner("stacking", mode="invalid_mode")

    with pytest.raises(ValueError, match="requires --policy"):
        build_task_runner("stacking", mode="sim", controller="residual_sac", policy_dir=None)

    with pytest.raises(ValueError, match="Unknown lowering strategy"):
        build_task_runner("stacking", mode="sim", controller="classical", lowering="bogus")

    reg = default_perception_registry()
    with pytest.raises(ValueError, match="already registered"):
        reg.register("hybrid", lambda: "dup")
