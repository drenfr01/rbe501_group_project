"""TDD tests for `SO101PickPlaceReal-v0` and shared hardware-observable observation builder."""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
import pytest

import rbe_501_so101.envs  # noqa: F401
from rbe_501_so101.config import (
    PhysicalEnvironmentConfig,
    RealPickPlaceDynamicsConfig,
    RealPickPlaceRLConfig,
)
from rbe_501_so101.envs import PICK_PLACE_REAL_ENV_ID
from rbe_501_so101.envs.pick_place_real_env import SO101PickPlaceRealEnv
from rbe_501_so101.legacy.rl.real_pick_place_obs import (
    OBS_SCALE_CART_ERR,
    OBS_SCALE_GFF,
    OBS_SCALE_LAG,
    OBS_SCALE_QPOS,
    RealPickPlaceObservationBuilder,
    ResidualPolicy,
    ZeroResidualPolicy,
)


def test_observation_builder_frame_stack_shape_and_zero_policy_protocol() -> None:
    """Shared observation builder stacks K=6 hardware-observable frames + 19D context into 139 floats."""
    builder = RealPickPlaceObservationBuilder(history_len=6)
    assert builder.obs_dim == 6 * 20 + 19

    q0 = np.array([0.1, -0.2, 0.3, 0.4, 0.0], dtype=float)
    builder.reset(q0, q0)
    obs1 = builder.build(
        qpos=q0,
        qvel=np.zeros(5),
        q_cmd=q0 + 0.05,
        last_residual_rad=np.zeros(5),
        q_ref=q0 + 0.10,
        g_ff=np.array([0.0, -0.04, -0.02, 0.0, 0.0]),
        cart_err_m=np.array([0.004, -0.006, 0.010]),
        phase="descend",
        phase_progress=0.25,
        is_cube_grasped=False,
    )
    assert obs1.shape == (139,)
    assert obs1.dtype == np.float32
    assert np.all(np.isfinite(obs1))
    # Phase one-hot for "descend" is [1, 0, 0, 0], progress=0.25, grasped=0.0.
    np.testing.assert_allclose(obs1[-6:], [1.0, 0.0, 0.0, 0.0, 0.25, 0.0], atol=1e-6)
    # Fixed physical scaling maps qpos, lag, g_ff, and 3D pinch FK error into stationary O(1) features.
    np.testing.assert_allclose(obs1[5 * 20 : 5 * 20 + 5], q0 / OBS_SCALE_QPOS, atol=1e-6)
    np.testing.assert_allclose(obs1[5 * 20 + 10 : 5 * 20 + 15], np.full(5, 0.05) / OBS_SCALE_LAG, atol=1e-6)
    np.testing.assert_allclose(obs1[-14:-9], np.array([0.0, -0.04, -0.02, 0.0, 0.0]) / OBS_SCALE_GFF, atol=1e-6)
    np.testing.assert_allclose(obs1[-9:-6], np.array([0.004, -0.006, 0.010]) / OBS_SCALE_CART_ERR, atol=1e-6)

    # Next frame shifts history forward cleanly.
    obs2 = builder.build(
        qpos=q0 + 0.02,
        qvel=np.ones(5) * 0.6,
        q_cmd=q0 + 0.05,
        last_residual_rad=np.ones(5) * 0.01,
        q_ref=q0 + 0.08,
        g_ff=np.zeros(5),
        cart_err_m=np.zeros(3),
        phase="carry",
        phase_progress=0.5,
        is_cube_grasped=True,
    )
    assert not np.allclose(obs1, obs2)
    np.testing.assert_allclose(obs2[-6:], [0.0, 0.0, 1.0, 0.0, 0.5, 1.0], atol=1e-6)

    policy = ZeroResidualPolicy()
    assert isinstance(policy, ResidualPolicy)
    np.testing.assert_array_equal(policy.predict(obs2), np.zeros(5, dtype=np.float32))


def test_real_pick_place_env_gym_contract_and_episode_rollout() -> None:
    """`SO101PickPlaceReal-v0` conforms to Gymnasium API and rolls out cleanly under zero actions."""
    cfg = RealPickPlaceRLConfig(dynamics=RealPickPlaceDynamicsConfig().for_nominal())
    env = gym.make(PICK_PLACE_REAL_ENV_ID, rl_cfg=cfg)
    try:
        assert env.action_space.shape == (5,)
        assert env.observation_space.shape == (139,)
        obs, info = env.reset(seed=101)
        assert obs.shape == (139,) and obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        assert info["phase"] == "descend"

        done = False
        steps = 0
        total_reward = 0.0
        while not done and steps < 600:
            obs, reward, terminated, truncated, info = env.step(np.zeros(5, dtype=np.float32))
            assert np.all(np.isfinite(obs))
            assert math.isfinite(reward)
            total_reward += float(reward)
            done = bool(terminated or truncated)
            steps += 1
        assert done
        assert steps > 5
    finally:
        env.close()


def test_residual_action_authority_recovers_grasp_and_lowers_descend_error() -> None:
    """Canceling downward gravity FF via the 5D residual action drops descend error and achieves grasp."""
    cfg = RealPickPlaceRLConfig(
        dynamics=RealPickPlaceDynamicsConfig().for_nominal(),
        pickup_radial_range_m=(0.170, 0.220),
    )
    env = SO101PickPlaceRealEnv(PhysicalEnvironmentConfig(), cfg)
    try:
        # Rollout 1: zero residual (classical baseline)
        obs, _ = env.reset(seed=7)
        return_zero = 0.0
        done = False
        while not done:
            obs, r, term, trunc, info_zero = env.step(np.zeros(5, dtype=np.float32))
            return_zero += float(r)
            done = term or trunc

        # Rollout 2: cancel g_ff on descend & lower via the 5D residual action
        obs, _ = env.reset(seed=7)
        return_ctrl = 0.0
        done = False
        while not done:
            g_ff = obs[-14:-9] * OBS_SCALE_GFF
            phase_oh = obs[-6:-2]
            if phase_oh[0] > 0.5 or phase_oh[3] > 0.5:  # descend or lower
                action = np.clip(-g_ff / cfg.max_residual_rad, -1.0, 1.0).astype(np.float32)
            else:
                action = np.zeros(5, dtype=np.float32)
            obs, r, term, trunc, info_ctrl = env.step(action)
            return_ctrl += float(r)
            done = term or trunc

        assert info_ctrl["descend_z_err_mm"] < info_zero["descend_z_err_mm"] - 4.0
        assert info_ctrl["grasped"] is True
        assert info_ctrl["final_xy_error_mm"] is not None
        assert info_ctrl["final_xy_error_mm"] < 15.0
        assert return_ctrl > return_zero + 50.0, (
            f"Successful grasp+place must strongly outscore baseline/failed grasp: "
            f"ctrl={return_ctrl:.2f} vs zero={return_zero:.2f}"
        )
    finally:
        env.close()


def test_plan_pool_reuses_plans_while_freshly_randomizing_dynamics() -> None:
    """With `plan_pool_size=2`, resets reuse cached trajectories while still varying episode dynamics."""
    cfg = RealPickPlaceRLConfig(plan_pool_size=2, dynamics=RealPickPlaceDynamicsConfig())
    env = SO101PickPlaceRealEnv(PhysicalEnvironmentConfig(), cfg)
    try:
        masses: list[float] = []
        kps: list[float] = []
        for s in range(4):
            _, info = env.reset(seed=50 + s)
            masses.append(info["episode_dynamics"]["cube_mass_kg"])
            kps.append(info["episode_dynamics"]["kp_scale"])
        assert len(env._plan_pool) == 2
        assert max(masses) - min(masses) > 1e-4
        assert max(kps) - min(kps) > 1e-3
    finally:
        env.close()
