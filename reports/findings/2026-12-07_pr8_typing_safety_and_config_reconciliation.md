# Sim2Real Findings: PR 8 Static Typing, Safety Invariants, and Config Reconciliation

**Date:** 2026-12-07
**Branches:** `duncan/refactor-pr8a-pyright-protocols`, `duncan/refactor-pr8b-code-quality`

## Summary of Sim2Real & Safety Discoveries Made During Refactoring

Refactoring the robotics stack to strict static typing (`pyright`), single-source-of-truth domain configs, and cross-config startup invariants surfaced five concrete sim-to-real and hardware-safety discrepancies that were previously hidden behind untyped dictionaries, duplicated config classes, or stringly-typed enums:

### 1. Sign Divergence in Guarded Lowering Floor Margin (`lower_floor_margin_m`)
- **Finding:** `SkillConfig.lower_floor_margin_m` defaulted to `-0.002 m`, whereas `PhysicalPickPlaceConfig`, `GuardedLoweringController`, `PhysicalTrajectoryPlanner`, and `app/wiring.py` all used `+0.002 m` (2 mm above the calibrated table / support surface).
- **Sim2Real Impact:** A negative floor margin causes the guarded lowering controller to command targets 2 mm *into* the physical table or lower cube before declaring `TouchdownTrigger.CALIBRATED_FLOOR`, driving unnecessary servo load spikes on the physical SO-101 arm or tipping a base cube during stacking.
- **Resolution:** Reconciled `SkillConfig.lower_floor_margin_m = 0.002` in `core/config.py` and verified all guarded-lowering tests pass with the positive clearance convention.

### 2. Nominal vs. Physical Cube Side Dimension (`25.0 mm` vs. `25.4 mm`)
- **Finding:** Simulation assets (`ObjectConfig`, legacy MuJoCo scenes) defaulted to `0.025 m` (25.0 mm), while the physical 1-inch cubes (`PhysicalEnvironmentConfig`, calibration fixtures) measure `0.0254 m` (25.4 mm).
- **Sim2Real Impact:** On a single pick-and-place task the 0.4 mm difference is near sensor noise, but on a 3-cube stacking tower it accumulates to `1.2 mm` of vertical error—enough to prematurely trigger `CALIBRATED_FLOOR` or impact the top of cube 2 during guarded lowering.
- **Resolution:** Made both constants explicit in `core/config.py` (`SIM_NOMINAL_CUBE_SIDE_M = 0.025` vs. `PHYSICAL_CUBE_SIDE_M = 0.0254`), kept physical scenes bound to `PHYSICAL_CUBE_SIDE_M`, and preserved sim-asset defaults for existing sim tests.

### 3. Pre-Torque Cross-Config Safety Invariant Enforcement (`validate_safety_invariants`)
- **Finding:** Load, thermal, control-period, step-rate, and guarded-move thresholds were validated only within individual frozen dataclasses, allowing contradictory combinations across configs (e.g., `AnomalyThresholdsConfig.warn_load_fraction` exceeding `GripperCalibrationConfig.max_safe_load_fraction` or `SafetyConfig.max_load_fraction`).
- **Sim2Real Impact:** Without a strict escalation hierarchy, a physical grasp stall can skip the warning/grasp-guard layer and jump straight to a hard safety abort, or an excessive `arm_rate_rad` can saturate LeRobot's `max_relative_target_deg` differently from the planner's assumption.
- **Resolution:** Added `validate_safety_invariants()` in `safety/config.py` and invoked it in `app/wiring.py` (`build_task_runner()` for both `sim` and `live`) prior to enabling motor torque, enforcing:
  1. 3-tier load hierarchy: `0.55 (warn) < 0.60 (cal) <= 0.70 (grasp guard) < 0.80 (hard safety abort)`.
  2. Thermal hierarchy: `warn_temperature_c < max_temperature_c`.
  3. Control timing margin: `warn_loop_dt_ms > control_dt_s * 1000`.
  4. Step-rate bounds: `arm_rate_rad <= max_command_step_rad` and `degrees(arm_rate_rad) <= max_relative_target_deg`.
  5. Geometric bounds: `lower_step_m <= guard_window_m`, `carry_clearance_m >= cube_side_m`, `hover_clearance_m > 0`.

### 4. Unifying `TaskTrainConfig` and Fixing `VecNormalize(norm_obs=True)` Drift
- **Finding:** `rl/train.py` defined a duplicate `TaskTrainConfig` separate from `rl/config.py::RealPickPlaceTrainConfig` and hardcoded `VecNormalize(..., norm_obs=True, clip_obs=10.0)`, ignoring `RealPickPlaceTrainConfig.norm_obs = False` and `obs_clip = 5.0`.
- **Sim2Real Impact:** Our 139D residual observation (`RealPickPlaceObservationBuilder`) already applies fixed physical O(1) scaling (`ResidualObsScaleConfig`) specifically to avoid non-stationary running-mean drift during off-policy SAC training and to ensure exact observation parity at deployment time. Enabling `VecNormalize(norm_obs=True)` broke observation parity whenever deployed policies lacked matching running statistics.
- **Resolution:** Aliased `TaskTrainConfig = RealPickPlaceTrainConfig` in `rl/config.py`, removed the duplicate class in `rl/train.py`, and wired `norm_obs`, `obs_clip`, `train_freq`, `gradient_steps`, and `device` directly from `train_cfg`.

### 5. Runtime Anomaly Detector Blindness in `SkillContext.step_and_trace()`
- **Finding:** Prior to PR 8A, `SkillContext.step_and_trace()` invoked `RuntimeAnomalyDetector.record_step()` with hardcoded zeros/empty placeholders (`jaw_pct=None`, `jaw_cmd_pct=None`, `qvel=zeros`, `phase_step=0`), effectively blinding slip detection, velocity-spike checks, and phase-budget watchdog alerts during modular skill execution.
- **Sim2Real Impact:** Real-world cube slips during lift/carry and servo stalls during guarded lowering went unflagged in task-level runs even though the detector logic existed.
- **Resolution:** Introduced typed `AnomalyStepInput` (`core/types.py`) and updated `SkillContext.step_and_trace()` to forward real `qvel`, gripper jaw telemetry (`jaw_pct`, `jaw_cmd_pct`), `phase`, `phase_step`, `phase_budget`, and `expect_empty_jaw` on every 30 Hz step.
