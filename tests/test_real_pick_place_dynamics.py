"""TDD tests for Step 1 real-hardware dynamics identification, domain randomization, and replay validation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from rbe_501_so101.config import (
    DEFAULT_CALIBRATION_FILE,
    PhysicalEnvironmentConfig,
    RealPickPlaceDynamicsConfig,
    resolve_project_path,
)
from rbe_501_so101.envs.real_pick_place_backend import RealisticPickPlaceBackend, SampledEpisodeDynamics
from rbe_501_so101.envs.sim2real_replay import ReplaySummary, evaluate_trial_replay


def test_real_pick_place_dynamics_config_validates_and_builds_nominal() -> None:
    """Default config enforces valid bounds and `for_nominal()` collapses ranges to identified hardware point."""
    cfg = RealPickPlaceDynamicsConfig()
    assert 0.5 < cfg.kp_scale_range[0] < cfg.kp_scale_range[1]
    assert 0.5 < cfg.stiction_scale_range[0] < cfg.stiction_scale_range[1]
    assert cfg.cube_mass_range_kg[0] < 0.0068 < 0.0159 < cfg.cube_mass_range_kg[1]

    nom = cfg.for_nominal()
    assert nom.kp_scale_range == (cfg.nominal_kp_scale, cfg.nominal_kp_scale)
    assert nom.stiction_scale_range == (cfg.nominal_stiction_scale, cfg.nominal_stiction_scale)
    assert nom.delay_steps_range == (cfg.nominal_delay_steps, cfg.nominal_delay_steps)
    assert nom.table_z_jitter_m == 0.0

    with pytest.raises(ValueError):
        RealPickPlaceDynamicsConfig(kp_scale_range=(1.2, 0.8))
    with pytest.raises(ValueError):
        RealPickPlaceDynamicsConfig(delay_steps_range=(-1, 2))
    with pytest.raises(ValueError):
        RealPickPlaceDynamicsConfig(table_z_jitter_m=-0.001)


def test_realistic_backend_randomizes_kp_stiction_delay_mass_and_table_z() -> None:
    """Each reset samples distinct dynamics in range and preserves scaled `kp` after inner reset."""
    env_cfg = PhysicalEnvironmentConfig()
    dyn_cfg = RealPickPlaceDynamicsConfig()
    backend = RealisticPickPlaceBackend(env_cfg, dyn_cfg)
    try:
        base_table_z = backend.base_table_geom_z
        samples: list[SampledEpisodeDynamics] = []
        kps: list[float] = []
        table_zs: list[float] = []
        rng = np.random.default_rng(42)
        for _ in range(5):
            backend.reset(rng)
            ep = backend.episode_dynamics
            samples.append(ep)
            kps.append(float(backend.model.actuator_gainprm[backend.ids.actuator_ids[1], 0]))
            table_zs.append(backend.current_table_geom_z)
            assert dyn_cfg.kp_scale_range[0] <= ep.kp_scale <= dyn_cfg.kp_scale_range[1]
            assert dyn_cfg.stiction_scale_range[0] <= ep.stiction_scale <= dyn_cfg.stiction_scale_range[1]
            assert dyn_cfg.delay_steps_range[0] <= ep.delay_steps <= dyn_cfg.delay_steps_range[1]
            assert dyn_cfg.cube_mass_range_kg[0] <= ep.cube_mass_kg <= dyn_cfg.cube_mass_range_kg[1]
            assert abs(ep.table_z_offset_m) <= dyn_cfg.table_z_jitter_m + 1e-9
            assert math.isclose(backend.current_table_geom_z, base_table_z + ep.table_z_offset_m, abs_tol=1e-9)

        assert max(kps) - min(kps) > 0.5
        assert max(table_zs) - min(table_zs) > 1e-4

        # Placed cube must rest stably on the shifted tabletop (never parked / collision-disabled).
        cube_pos = np.array([0.0, 0.0, backend.rest_z])
        backend.place_object(cube_pos, 0.0, 0.0159)
        for _ in range(15):
            backend.step()
        assert math.isclose(backend.grasp_state().obj.p_s[2], backend.rest_z, abs_tol=2e-3)
    finally:
        backend.close()


def test_realistic_backend_exhibits_directional_stiction_hysteresis() -> None:
    """Approaching the same pan command from left vs. right settles on opposite sides of the target."""
    env_cfg = PhysicalEnvironmentConfig()
    dyn_cfg = RealPickPlaceDynamicsConfig().for_nominal()
    backend = RealisticPickPlaceBackend(env_cfg, dyn_cfg)
    try:
        rng = np.random.default_rng(7)
        target_pan = 0.0

        def approach_from(offset_rad: float) -> float:
            st = backend.reset(rng)
            # Move to offset, settle, then move back to target_pan and settle.
            for goal in (offset_rad, target_pan):
                for _ in range(25):
                    delta = np.zeros(5)
                    delta[0] = np.clip(goal - st.q_cmd[0], -0.05, 0.05)
                    backend.apply_delta(delta)
                    st = backend.step()
            return float(st.qpos[0])

        from_pos = approach_from(math.radians(15.0))
        from_neg = approach_from(math.radians(-15.0))
        # Coming from +15 deg stops positive of 0; coming from -15 deg stops negative of 0.
        assert from_pos - from_neg > math.radians(1.5)
    finally:
        backend.close()


def test_trial_replay_matches_real_phase1_hardware_better_than_vanilla_sim() -> None:
    """Identified nominal dynamics cut sim-vs-real joint RMSE well below 0.75 deg on real Phase 1 data."""
    trial_path = resolve_project_path(Path("data/pick_place_trials/20261205_155612_rung_c_full/trial.json"))
    if not trial_path.exists():
        pytest.skip("Real Phase 1 trial artifact not present in workspace")

    env_cfg = PhysicalEnvironmentConfig()
    nominal = evaluate_trial_replay([trial_path], env_cfg, RealPickPlaceDynamicsConfig().for_nominal())
    vanilla = evaluate_trial_replay(
        [trial_path],
        env_cfg,
        RealPickPlaceDynamicsConfig(
            kp_scale_range=(1.0, 1.0),
            stiction_scale_range=(0.0, 0.0),
            delay_steps_range=(0, 0),
            table_z_jitter_m=0.0,
            enable_stiction=False,
            use_actuator_calibration=False,
        ),
    )

    assert isinstance(nominal, ReplaySummary)
    assert nominal.num_steps > 200
    assert nominal.overall_rmse_deg < 0.75
    assert nominal.overall_rmse_deg < 0.5 * vanilla.overall_rmse_deg
