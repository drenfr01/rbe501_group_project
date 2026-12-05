# Step 2 Findings: `SO101PickPlaceReal-v0` Residual RL Environment & Reward Verification

Date: 2026-12-05
Branch: `duncan/real-pick-place-rl`

## 1. Architecture Summary
- Added `RealPickPlaceRLConfig` in `src/rbe_501_so101/config.py`.
- Added shared, 100% hardware-observable `RealPickPlaceObservationBuilder` (`K = 6` stacked frames × 20 fast encoder dims + 16 context dims = **136D** float32 vector) and `ResidualPolicy` / `ZeroResidualPolicy` protocol in `src/rbe_501_so101/envs/real_pick_place_obs.py` (re-exported via `src/rbe_501_so101/rl/real_pick_place_obs.py` to keep package dependencies acyclic).
- Added Gymnasium environment `SO101PickPlaceReal-v0` (`src/rbe_501_so101/envs/pick_place_real_env.py`):
  - **Action:** 5D normalized arm joint residual `a ∈ [-1, 1]^5` scaled by `max_residual_rad = 8.0°` added on top of `PhysicalTrajectoryPlanner` waypoints + gravity feedforward (`q_target = q_ref + g_ff + Δq_RL`), rate-limited by `arm_rate_rad` identically to physical hardware.
  - **Phases:** Residual RL acts on `descend`, `lift`, `carry`, and `lower` (with `6`-tick end settle on `descend` and `lower` so the policy can break stiction at endpoints). Deterministic `close` (`40` ticks) and `zero-stress relax → open → retreat → settle` boundaries match `PhysicalPickPlaceRunner`.
  - **Throughput:** With `plan_pool_size = 32` (reuses pre-planned trajectories across resets while freshly randomizing `kp_scale`, `stiction_scale`, `delay_steps`, `cube_mass_kg`, and `table_z_jitter` every episode), CPU rollout throughput doubles from `~117 steps/s` to **`~231 steps/s`** (~85 steps/episode).

## 2. Two Sim2Real & RL Diagnostics Caught Before Training

### A. Why Zero-Residual Baseline Grasps 10/10 on Real Hardware vs. 3/10 in Sim
- On real Phase 1 hardware, `descend` ended with `p_pinch.z - rest_z = +8.4 to +19.4 mm` (`cmd_z - rest_z = +7.8 to +20.5 mm`) because upward static gravity feedforward (`g(q)/k_p`) combines with opposing Coulomb friction during downward motion.
- Inspecting MuJoCo jaw collision pads at `jaw = +0.15 rad` (cube contact angle) shows `fixed_finger_pad` bottoms out at `p_pinch.z - 7.7 mm` and `moving_finger_pad` at `p_pinch.z - 9.2 mm`. With a `25.4 mm` cube (`top = rest_z + 12.7 mm`), vertical contact disappears above `+20.4 mm`; at `+16–19 mm`, MuJoCo rigid box contacts overlap only `1–4 mm` of the top edge and frequently whiff or slip during lift/carry (`3/10` grasp under nominal dynamics), whereas the compliant real-world jaws barely catch the cube's top edge.
- **Implication for RL:** Canceling downward `g_ff` via the 5D residual action drops `descend_z_err` from `+10–19 mm` down to `-0.8 to +2.8 mm`, restoring `4/4` grasp and `100%` placement in diagnostic seeds — confirming the 5D action space has full authority to eliminate the real-world downward overshoot.

### B. Negative Tracking Penalty "Suicide Bug" Fixed via Positive Exponential Tracking
- An initial linear negative per-step tracking cost `-(w_xy * xy_err + w_z * z_err)` summed to `-111 to -154` across a full 130-step successful episode vs. `-36` for an early-terminated 25-step grasp whiff — creating a severe reward-hacking incentive to deliberately miss the cube.
- Replacing per-step tracking with a strictly positive exponential kernel:
  `r_track = w_xy_track * exp(-xy_err / 0.015) + w_z_track * exp(-z_err / 0.015) ∈ (0, 2]`
  restores strict monotonic return ordering:
  - Whiff grasp: `+14.6`
  - Drop mid-carry: `+83.2`
  - Pass (`6–9 mm`): `+253 to +306`
  - Tight pass (`3.0 mm`): `+344.4`
- Locked in via regression assertion in `tests/test_pick_place_real_env.py` (`8/8` Step 1–2 tests pass; `38/38` physical pick-place regression tests pass).
