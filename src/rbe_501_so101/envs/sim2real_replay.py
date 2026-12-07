"""Open-loop replay validation comparing simulated dynamics against real Phase 1 hardware trials."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rbe_501_so101.config import PhysicalEnvironmentConfig, RealPickPlaceDynamicsConfig
from rbe_501_so101.envs.config import INITIAL_CLAMP_FILTER_DEG as INITIAL_CLAMP_FILTER_DEG
from rbe_501_so101.envs.real_pick_place_backend import RealisticPickPlaceBackend


def _load_trial_json(path: Path) -> dict:
    """Read a persisted trial JSON artifact directly without coupling to hardware runners."""
    return dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ReplaySummary:
    """Aggregated sim-vs-real joint replay error across one or more physical hardware trials."""

    num_trials: int
    num_steps: int
    overall_rmse_deg: float
    per_joint_rmse_deg: tuple[float, ...]
    per_phase_bias_deg: dict[str, tuple[float, ...]]


def evaluate_trial_replay(
    trial_paths: Sequence[Path],
    env_cfg: PhysicalEnvironmentConfig = PhysicalEnvironmentConfig(),
    dyn_cfg: RealPickPlaceDynamicsConfig = RealPickPlaceDynamicsConfig().for_nominal(),
    seed: int = 0,
    trial_loader: Callable[[Path], dict] = _load_trial_json,
) -> ReplaySummary:
    """Replay recorded `q_cmd` traces through `RealisticPickPlaceBackend` and score against real `qpos`."""
    backend = RealisticPickPlaceBackend(env_cfg, dyn_cfg)
    rng = np.random.default_rng(seed)
    all_errs: list[np.ndarray] = []
    phase_errs: dict[str, list[np.ndarray]] = {ph: [] for ph in ("descend", "lift", "carry", "lower")}
    used_trials = 0
    try:
        for path in trial_paths:
            trial = trial_loader(path)
            errs = _replay_one_trial(backend, trial, rng, phase_errs)
            if errs:
                all_errs.extend(errs)
                used_trials += 1
    finally:
        backend.close()
    return _summarize_replay(used_trials, all_errs, phase_errs)


def _replay_one_trial(
    backend: RealisticPickPlaceBackend,
    trial: dict,
    rng: np.random.Generator,
    phase_errs: dict[str, list[np.ndarray]],
) -> list[np.ndarray]:
    """Replay one recorded trial's `q_cmd` stream starting from its initial real `qpos`."""
    steps = trial.get("steps", [])
    if not steps:
        return []
    q0 = np.array(steps[0]["qpos"], dtype=float)
    init_err = float(np.max(np.abs(np.rad2deg(np.array(steps[0]["q_cmd"][:5]) - q0[:5]))))
    if init_err > INITIAL_CLAMP_FILTER_DEG:
        return []
    backend.reset(rng)
    backend.sync_to_pose(q0)
    q_cmd_prev = q0[:5].copy()
    errs: list[np.ndarray] = []
    for step in steps:
        q_cmd = np.array(step["q_cmd"][:5], dtype=float)
        backend.apply_delta(q_cmd - q_cmd_prev)
        q_cmd_prev = q_cmd
        sim_state = backend.step()
        err_deg = np.rad2deg(sim_state.qpos[:5] - np.array(step["qpos"][:5], dtype=float))
        errs.append(err_deg)
        if step["phase"] in phase_errs:
            phase_errs[step["phase"]].append(err_deg)
    return errs


def _summarize_replay(
    num_trials: int,
    all_errs: list[np.ndarray],
    phase_errs: dict[str, list[np.ndarray]],
) -> ReplaySummary:
    """Compute overall RMSE, per-joint RMSE, and per-phase signed bias (sim - real, deg)."""
    if not all_errs:
        raise ValueError("No valid trial steps available for replay evaluation")
    arr = np.asarray(all_errs, dtype=float)
    overall = float(np.sqrt(np.mean(arr**2)))
    per_joint = tuple(float(v) for v in np.sqrt(np.mean(arr**2, axis=0)))
    biases = {
        ph: tuple(float(v) for v in np.mean(vals, axis=0))
        for ph, vals in phase_errs.items()
        if vals
    }
    return ReplaySummary(num_trials, len(all_errs), overall, per_joint, biases)
