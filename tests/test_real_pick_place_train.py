"""TDD tests for Step 3: SAC training, checkpoint repository, evaluation, and sim acceptance gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rbe_501_so101.config import (
    RealPickPlaceDynamicsConfig,
    RealPickPlaceRLConfig,
    RealPickPlaceTrainConfig,
    SimAcceptanceGateConfig,
)
from rbe_501_so101.envs.real_pick_place_obs import ARM_DOF, OBS_SCALE_GFF, ResidualPolicy, ZeroResidualPolicy
from rbe_501_so101.rl.real_pick_place_train import (
    RealPickPlacePolicyRepository,
    SB3ResidualPolicy,
    evaluate_policy,
    evaluate_sim_acceptance_gate,
    train_real_pick_place_sac,
)


class _CancelDownwardGffPolicy:
    """Deterministic test heuristic implementing `ResidualPolicy` that cancels downward gravity FF."""

    def __init__(self, max_residual_rad: float) -> None:
        self._max_residual_rad = max_residual_rad

    def reset(self) -> None:
        """No internal state."""

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Cancel g_ff during descend and lower phases."""
        g_ff = obs[-14:-9] * OBS_SCALE_GFF
        phase_oh = obs[-6:-2]
        if phase_oh[0] > 0.5 or phase_oh[3] > 0.5:
            return np.clip(-g_ff / self._max_residual_rad, -1.0, 1.0).astype(np.float32)
        return np.zeros(ARM_DOF, dtype=np.float32)


def test_train_and_gate_configs_validate_bounds() -> None:
    """Training and acceptance-gate configs reject non-positive budgets or invalid rates."""
    cfg = RealPickPlaceTrainConfig()
    assert cfg.total_timesteps > 0 and cfg.n_envs >= 1
    assert cfg.norm_obs is False
    gate = SimAcceptanceGateConfig()
    assert 0.0 < gate.dr_min_success_rate <= gate.nominal_min_success_rate <= 1.0

    with pytest.raises(ValueError):
        RealPickPlaceTrainConfig(total_timesteps=0)
    with pytest.raises(ValueError):
        RealPickPlaceTrainConfig(n_envs=0)
    with pytest.raises(ValueError):
        SimAcceptanceGateConfig(nominal_min_success_rate=1.2)


def test_paired_evaluation_and_sim_acceptance_gate() -> None:
    """Paired evaluation runs deterministic seeds and gate distinguishes baseline from improved policy."""
    rl_cfg = RealPickPlaceRLConfig(
        dynamics=RealPickPlaceDynamicsConfig().for_nominal(),
        pickup_radial_range_m=(0.170, 0.220),
    )
    baseline = evaluate_policy(ZeroResidualPolicy(), rl_cfg, n_episodes=3, seed_offset=200, label="zero")
    heuristic = evaluate_policy(
        _CancelDownwardGffPolicy(rl_cfg.max_residual_rad), rl_cfg, n_episodes=3, seed_offset=200, label="heuristic"
    )
    assert baseline.n_episodes == 3 and heuristic.n_episodes == 3
    assert [e.seed for e in baseline.episodes] == [200, 201, 202]
    assert [e.seed for e in heuristic.episodes] == [200, 201, 202]
    assert heuristic.mean_descend_z_err_mm < baseline.mean_descend_z_err_mm - 5.0
    assert heuristic.grasp_rate >= baseline.grasp_rate

    strict_gate = SimAcceptanceGateConfig(
        n_eval_episodes=2,
        nominal_min_success_rate=1.0,
        dr_min_success_rate=1.0,
        max_mean_xy_error_mm=0.5,
        max_mean_action_delta_deg=2.0,
        max_descend_z_err_mm=2.0,
    )
    gate_res = evaluate_sim_acceptance_gate(ZeroResidualPolicy(), rl_cfg, strict_gate)
    assert gate_res.passed is False
    assert len(gate_res.checks) >= 4
    assert any(not c.passed for c in gate_res.checks)


def test_end_to_end_sac_smoke_training_and_repository_roundtrip(tmp_path: Path) -> None:
    """Tiny CPU SAC run writes config, checkpoints, eval history/report, and reloads a valid ResidualPolicy."""
    rl_cfg = RealPickPlaceRLConfig(
        plan_pool_size=2,
        pickup_radial_range_m=(0.170, 0.210),
        dest_radial_range_m=(0.170, 0.210),
    )
    train_cfg = RealPickPlaceTrainConfig(
        total_timesteps=250,
        n_envs=1,
        use_subproc=False,
        plan_pool_size=2,
        learning_starts=50,
        batch_size=32,
        buffer_size=1000,
        net_arch=(64, 64),
        eval_freq=150,
        eval_episodes=2,
        seed=11,
    )
    gate_cfg = SimAcceptanceGateConfig(n_eval_episodes=2)
    repo = RealPickPlacePolicyRepository(tmp_path / "smoke_run")

    result = train_real_pick_place_sac(repo, rl_cfg, train_cfg, gate_cfg)

    assert (repo.root / "run_config.json").is_file()
    assert (repo.root / "eval_history.json").is_file()
    assert (repo.root / "eval_report.json").is_file()
    assert (repo.root / "final" / "model.zip").is_file()
    assert not (repo.root / "final" / "vecnormalize.pkl").exists()
    assert repo.load_rl_config() == rl_cfg
    assert result.nominal_policy.n_episodes == 2
    assert result.dr_policy.n_episodes == 2

    loaded = repo.load_policy("final")
    assert isinstance(loaded, SB3ResidualPolicy)
    assert isinstance(loaded, ResidualPolicy)
    loaded.reset()
    obs = np.zeros(loaded.obs_dim, dtype=np.float32)
    act1 = loaded.predict(obs)
    act2 = loaded.predict(obs)
    assert act1.shape == (ARM_DOF,)
    assert act1.dtype == np.float32
    assert np.all(np.abs(act1) <= 1.0)
    assert np.allclose(act1, act2)
