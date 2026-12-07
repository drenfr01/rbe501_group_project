"""Task-agnostic SAC residual training and paired evaluation over injected env factories (Layer 3)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rbe_501_so101.core.protocols import ResidualPolicy
from rbe_501_so101.rl.policy_repo import TaskPolicyRepository


@dataclass(frozen=True)
class TaskTrainConfig:
    """Task-agnostic SAC training hyperparameters."""

    total_timesteps: int = 100_000
    n_envs: int = 4
    seed: int = 0
    learning_rate: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    gamma: float = 0.99
    tau: float = 0.005
    net_arch: tuple[int, ...] = (256, 256)
    eval_episodes: int = 10
    use_subproc: bool = False


@dataclass(frozen=True)
class TaskEvalSummary:
    """Aggregate metrics across paired rollouts of any residual manipulation env."""

    label: str
    n_episodes: int
    grasp_rate: float
    success_rate: float
    mean_xy_error_mm: float | None
    mean_return: float
    mean_shield_alpha: float


class _ZeroActionPolicy:
    """Fallback classical zero-residual baseline policy."""

    def __init__(self, action_dim: int = 5) -> None:
        self._dim = action_dim

    def predict(self, obs: np.ndarray) -> np.ndarray:
        del obs
        return np.zeros(self._dim, dtype=np.float32)


def evaluate_policy_on_factory(
    env_factory: Callable[[int], Callable[[], gym.Env]],
    policy: ResidualPolicy | None,
    *,
    n_episodes: int = 10,
    seed_offset: int = 1000,
    label: str = "policy",
) -> TaskEvalSummary:
    """Evaluate `policy` (or zero baseline if None) on fresh seeded envs from `env_factory`."""
    active_policy: ResidualPolicy = _ZeroActionPolicy() if policy is None else policy
    grasps: list[bool] = []
    successes: list[bool] = []
    xy_errs: list[float] = []
    returns: list[float] = []
    alphas: list[float] = []

    for idx in range(n_episodes):
        env = env_factory(seed_offset + idx)()
        try:
            obs, _ = env.reset(seed=seed_offset + idx)
            done = False
            ep_ret = 0.0
            info: dict[str, Any] = {}
            while not done:
                action = active_policy.predict(np.asarray(obs, dtype=np.float32))
                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += float(reward)
                done = bool(terminated or truncated)
            grasps.append(bool(info.get("grasped", False)))
            successes.append(bool(info.get("success", False)))
            if info.get("final_xy_error_mm") is not None:
                xy_errs.append(float(info["final_xy_error_mm"]))
            alphas.append(float(info.get("mean_shield_alpha", 1.0)))
            returns.append(ep_ret)
        finally:
            env.close()

    return TaskEvalSummary(
        label=label,
        n_episodes=n_episodes,
        grasp_rate=float(np.mean(grasps)) if grasps else 0.0,
        success_rate=float(np.mean(successes)) if successes else 0.0,
        mean_xy_error_mm=float(np.mean(xy_errs)) if xy_errs else None,
        mean_return=float(np.mean(returns)) if returns else 0.0,
        mean_shield_alpha=float(np.mean(alphas)) if alphas else 1.0,
    )


@dataclass(frozen=True)
class _MonitorEnvFactory:
    """Top-level picklable `Monitor` wrapper safe for `SubprocVecEnv`."""

    inner: Callable[[], gym.Env]

    def __call__(self) -> gym.Env:
        return Monitor(self.inner())


def train_task_sac(
    *,
    task_name: str,
    run_dir: Path | str,
    env_factory: Callable[[int], Callable[[], gym.Env]],
    obs_schema: str,
    obs_dim: int,
    history_len: int,
    max_residual_rad: float,
    train_cfg: TaskTrainConfig = TaskTrainConfig(),
    calibration_provenance: dict[str, Any] | None = None,
) -> tuple[TaskPolicyRepository, TaskEvalSummary]:
    """Train SAC on any manipulation task using an injected picklable `env_factory`."""
    repo = TaskPolicyRepository(Path(run_dir))
    repo.save_metadata(
        task=task_name,
        obs_schema=obs_schema,
        obs_dim=obs_dim,
        history_len=history_len,
        max_residual_rad=max_residual_rad,
        calibration_provenance=calibration_provenance,
        extra={"total_timesteps": train_cfg.total_timesteps, "seed": train_cfg.seed},
    )

    factories = [_MonitorEnvFactory(env_factory(train_cfg.seed + i)) for i in range(train_cfg.n_envs)]
    vec_cls = SubprocVecEnv if (train_cfg.use_subproc and train_cfg.n_envs > 1) else DummyVecEnv
    vec_env = VecNormalize(vec_cls(factories), norm_obs=True, norm_reward=True, clip_obs=10.0)
    try:
        model = SAC(
            "MlpPolicy",
            vec_env,
            learning_rate=train_cfg.learning_rate,
            batch_size=train_cfg.batch_size,
            buffer_size=train_cfg.buffer_size,
            learning_starts=min(train_cfg.learning_starts, train_cfg.total_timesteps),
            gamma=train_cfg.gamma,
            tau=train_cfg.tau,
            policy_kwargs={"net_arch": list(train_cfg.net_arch)},
            seed=train_cfg.seed,
            verbose=0,
        )
        model.learn(total_timesteps=train_cfg.total_timesteps)
        repo.save_checkpoint(model, vec_env, tag="final")
        repo.save_checkpoint(model, vec_env, tag="best")
    finally:
        vec_env.close()

    policy = repo.load_policy(
        tag="best",
        expected_task=task_name,
        expected_obs_schema=obs_schema,
        expected_obs_dim=obs_dim,
        dummy_env_factory=env_factory(train_cfg.seed),
    )
    summary = evaluate_policy_on_factory(
        env_factory,
        policy,
        n_episodes=train_cfg.eval_episodes,
        label=f"{task_name}_final",
    )
    return repo, summary
