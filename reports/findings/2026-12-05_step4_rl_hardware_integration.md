# Step 4 Findings: RL Residual Integration & Runtime Safety-Projection Shield

Date: 2026-12-05
Branch: `duncan/real-pick-place-rl`

## 1. Hardware Integration Summary
- Added shared `PhysicalTrajectoryPlanner.plan_lower_full()` and `is_command_safe()` (`src/rbe_501_so101/planning/planner.py`).
- Integrated optional `residual_policy: ResidualPolicy | None` into `PhysicalPickPlaceRunner` (`src/rbe_501_so101/hardware/pick_place_runner.py`):
  - **Backward compatibility:** Passing `residual_policy=None` (default) executes the exact Phase 1 classical lag-gated controller bit-for-bit.
  - **Sim↔Real parity:** With a trained policy attached, active manipulation phases (`descend`, `lift`, `carry`, `lower`) run the identical 139D `RealPickPlaceObservationBuilder`, 1 waypoint/tick cadence + `6`-tick end settle on `descend`/`lower`, and continuous `lower_full` descent followed by zero-stress `lower_relax` → `release` → `retreat` → `park` → `Photo 2`.
  - **Telemetry:** Every 30 Hz `StepTraceRecord` logs applied `residual_deg`, and `PhysicalTrialResult` records `policy_info` (`policy_dir`, `policy_tag`, `history_len`, `max_residual_deg`) in `trial.json`.
- Added `--policy <run_dir>` and `--policy-tag <tag>` flags to `scripts/sim2real/collect/run_physical_pick_place.py`, with explicit live confirmation banner showing whether the run is `CLASSICAL BASELINE` or `RL RESIDUAL (+/-8.0 deg cap)`.

## 2. Pre-Hardware Dry-Run Discovery: Runtime Safety-Projection Shield
Running the trained `models/real_pick_place/sac_100k_v2_s0` checkpoint through `PhysicalPickPlaceRunner` Rung C on `LeRobotSo101Backend` before touching physical hardware caught a critical sim-to-real safety boundary mismatch:
- During training (`SO101PickPlaceReal-v0`), table clearance is evaluated on actual `qpos` (with a soft penalty), whereas `LeRobotSo101Backend` enforces `SafetyMonitor.check_command()` as a hard abort on **commanded** `q_cmd_next` (`>= 4.0 mm` shifted-table clearance).
- At the bottom of `lower` (`dest_world_z + 2 mm`), a downward residual pushing through stiction dipped `q_cmd_next` clearance to `3.2 mm` (`0.8 mm` below the `4.0 mm` hard threshold), triggering a soft `SafetyAbort` mid-placement.
- **Fix:** Added a 6-iteration bisection **runtime safety-projection shield** (`_project_safe_residual`) directly inside `PhysicalPickPlaceRunner`: whenever `q_ref + g_ff + Δq_RL` would violate joint limits or the `4.0 mm` shifted-table clearance, `Δq_RL` is scaled to `α · Δq_RL` (`α ∈ [0, 1]`), smoothly preserving safe horizontal/XY corrections while guaranteeing the commanded pose stays strictly inside the safe set (with `LeRobotSo101Backend`'s `SafetyMonitor` remaining active as a redundant second line of defense).
- Also verified non-finite (`NaN`/`Inf`) policy outputs trigger an immediate `SafetyAbort` and saturated actions are strictly clamped to `±max_residual_rad`.
- Verified `22/22` tests passing across Step 1–4 and Phase 1 regression suites, including end-to-end Rung C with `sac_100k_v2_s0`.

## 3. First Live Rung B Hardware Check Catch: Post-`ramp_to` Hover Arrival Lag
On the first live hardware Rung B check (`20261205_204019_rung_b_pick_lift_rl_rung_b_check`), the robot grasped and lifted the cube cleanly (`success=True`), but descended abruptly toward the table. Telemetry immediately revealed the root cause:
- `ramp_to(hover)` from `observation` (`shoulder_lift = -95°`) to `hover` (`+13.7°`) finished while the real `shoulder_lift` joint was still **`53.6°` behind** `q_cmd` (due to LeRobot's `10°` per-tick relative clip).
- In classical Phase 1 mode (`base_light_5` had the exact same `53.5°` post-ramp lag), the lag gate (`<= 9°`) held waypoint 0 for ~30 ticks (~1.0 s) until the arm caught up to `hover` before descending.
- In RL mode, `_follow_segment_rl` started stepping immediately at step 0, feeding a `53.6°` out-of-distribution lag into the policy (triggering `±7.9°` residuals and racing `shoulder_lift` down into the cube).
- **Fix:** Added `_settle_at_hover()` before `_reset_residual_state()` and `descend`: holds `hover_q_ff` until all 5 arm joints settle within `4.0°` for 3 consecutive ticks, matching `SO101PickPlaceRealEnv.reset()`'s stationary-hover initial condition. Covered by TDD regression test `test_runner_settles_at_hover_before_starting_rl_descend` (`12/12` runner tests pass).
