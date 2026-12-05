# Step 4 Physical Hardware Guards, Cylindrical Planner & Pre-Hardware Sim2Real Discoveries (2026-12-05)

## Summary
Built and unit-tested the Step 4 hardware-observable pick-and-place layer (`GraspHardwareBackend`, `StationarySceneCapturer`, `PhysicalTrajectoryPlanner`, `PhysicalGraspGuard`, `GuardedLoweringController`, `RuntimeAnomalyDetector`, `PhysicalPickPlaceRunner`, and `scripts/sim2real/collect/run_physical_pick_place.py`) using strict TDD before energizing the physical SO-101 arm. Integration tests against `FakeJointBus` and `SimJointBus` surfaced four concrete sim-vs-real / hardware-boundary issues that would have failed on the physical desk.

## Discoveries & Engineering Fixes
1. **Top-down grasping `wrist_flex` limit conflict with reaching's `8.6°` joint-limit margin:**
   - The reaching transfer spec (`HardwareConfig.limit_margin_rad = 0.15 rad ≈ 8.6°`) clipped `wrist_flex` at `86.4°` (`95.0° - 8.6°`).
   - On our real 2026-11-29 desk pickup (`r = 214.6 mm`, `+6 cm` hover), top-down `JawIKSolver` requires `wrist_flex = 92.9°` (`2.1°` below the `95.0°` MJCF stop and `2.9°` inside the calibrated real servo stop at `+95.8°`). Under the `8.6°` reaching margin, `LeRobotSo101Backend` silently clipped `wrist_flex`, producing a `17.6 mm` Cartesian error and `descend_timeout`.
   - **Fix:** Added `HardwareConfig.for_manipulation(limit_margin_rad=2.0°)` (`PhysicalEnvironmentConfig.hardware_config(manipulation=True)`) and passed `backend.joint_limits()` into `PhysicalTrajectoryPlanner` so IK never plans a waypoint that the hardware backend will clip — failing fast while parked instead of stalling mid-air.
2. **Wide-sweep cylindrical `(r, θ, z)` carry arc vs. straight Cartesian chord:**
   - A straight Cartesian chord across a `75°` carry at `r = 148 mm` dips to `117 mm` (`23 mm` inside the `140 mm` inner workspace radius). Planning `CARRY` in cylindrical `(r, θ, z)` around `shoulder_pan` while rotating the jaw axis with pan azimuth keeps every waypoint inside `[140, 220] mm` and avoids `wrist_roll` discontinuities.
3. **Empty-jaw transient false positive during `CLOSE`:**
   - Polling `GripperCalibration.is_cube_grasped(measured_pct)` while the jaw is still ramping down from `open_cmd_pct` (`53%`) to `grasp_cmd_pct` (`30%`) falsely confirms a grasp as the empty jaw passes *through* `[jaw_cube_min_pct, jaw_cube_max_pct]`.
   - **Fix:** Gate `PhysicalGraspGuard.update_confirm()` until `q_cmd[-1]` reaches `grasp_rad` (`<= 1e-3 rad`) plus `grasp_settle_steps` ticks.
4. **Guarded-lowering IK re-seeding limit cycle & ramp-boundary anomaly false positive:**
   - Re-solving `JawIKSolver` from gravity-compensated `qpos` while holding constant floor `z_cmd` created a `0.35 mm` (`0.039 rad/s`) 2-tick limit cycle that blocked the `0.03 rad/s` touchdown settling condition; caching `q_wp` and only re-solving when `z_cmd` steps down eliminated the oscillation and removed per-tick IK from the `30 Hz` loop.
   - Resetting `RuntimeAnomalyDetector` across blocking `ramp_to()` transitions prevented legitimate multi-second ramps from triggering single-tick `encoder_jump` soft aborts on retry.

## Verification
- New TDD test suites (`test_grasp_hardware_backend.py`, `test_stationary_capture.py`, `test_physical_planner.py`, `test_pick_place_guards.py`, `test_physical_pick_place_runner.py`): all passing.
- `python3 -m scripts.sim2real.collect.run_physical_pick_place --rung a --sim` executes cleanly against `SimJointBus` (`clearance_mm=50.00`, `0` anomalies).
