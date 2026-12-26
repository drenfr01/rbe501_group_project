# Phase 0B: Sim-to-Real Parity, `WORLD`-Everywhere Perception & Safety Findings

**Date:** 2026-12-26
**Branch / Scope:** `phase-0b-foundational-improvementgs` (implementing [phase_0_core_and_wiring_spec.md](../../docs/cube-stacking/phase_0_core_and_wiring_spec.md))

## Key Engineering & Sim-to-Real Discoveries

1. **Premature Vertical Retreat Due to Under-Budgeted `open_steps`:**
   Enforcing post-open encoder verification (`abs(gripper_qpos - open_rad) <= jaw_open_verify_tol_rad`) in `PlaceSkill._open_jaw()` immediately caught a real control bug in closed-loop MuJoCo physics: with `open_rad = 0.785 rad`, `grasp_rad = -0.175 rad`, and `gripper_rate_rad = 0.030 rad/step`, the old hardcoded `open_steps = 20` allowed only `0.60 rad` of travel (reaching `0.385 rad`), causing vertical retreat to begin while the jaws were still halfway closed. Both `app/wiring.py::_skill_config_from_pp()` and `SkillConfig.open_steps` now derive open/close budgets from physical travel divided by `gripper_rate_rad` plus settle margin.
2. **Post-Release Collision Exemption Timing:**
   When `WorldModel.mark_placed()` commits immediately after verified jaw opening (never inside `finally:`), re-syncing `CollisionScene` without exempting the just-released cube triggers a `-7.9 mm` self-collision abort on the first vertical retreat tick. `PlaceSkill.run()` now commits `mark_placed()` truth to `WorldModel` while keeping `exempt_object_ids=exempt | {object_id}` through `retreat`, restoring full obstacle checks in `finally:`.
3. **Open-Jaw vs. Held-Jaw `X_site` Continuity & Downward Gravity-FF Parity:**
   `PhysicalTrajectoryPlanner` now pairs open-jaw (`held=False`) and closed-jaw (`held=True`) `JawIKSolver` views backed by Phase 0A's `RobotGeometry.gripper` (`+X_site`), seeding `lift` directly from `pinch_forward(descend[-1], held=True)` for zero joint discontinuity even when `held_jaw_offset_m != 0.0`. `apply_gravity_ff(..., scale=...)` and `core/step_helpers.py::blend_ff_scale()` keep downward FF ramps identical across `PickSkill`, `ResidualSegmentTracker`, and `SO101StackRealEnv`.
4. **Single-Owner Relax, Recovery & Clock Isolation:**
   `GuardedLoweringController` is now a pure touchdown detector (no duplicate internal `RELAXING` countdown); `PlaceSkill._zero_stress_relax()` owns zero-stress relax uniformly across both `GuardedLoweringStrategy` and `TrajectoryLoweringStrategy`. `RecoveryManager` verifies physical holding via `GraspGuard.is_holding()` (encoder band check, distinct from `check_retained()`) plus `WorldModel.held_object_id` so high lowering timeouts park CLOSED rather than dropping cubes mid-air. `ctx.resume_control_clock()` resets `LeRobotSo101Backend._deadline`, `_prev_q`, and `SafetyMonitor` overrun streaks after every stationary `Observe`.
5. **`WORLD`-Everywhere Perception & Occluded Obstacle Safety:**
   `PlanarLocalizer.observe_frame()` converts `mount_from_camera -> world_from_camera` once at `anchor_camera()`, and `SimSceneObserver` emits `FrameId.WORLD` directly using calibrated oblique extrinsics from `physical_setup.json`. `WorldModel` retains `OCCLUDED` / `is_visible=False` stationary cubes in `CollisionScene` with exact `resolved_extents_m / 2` (single padding owned by `SafetyMonitor.obstacle_clearance_m`).
6. **Fail-Closed Policy & Live Hardware Contracts:**
   `TaskPolicyRepository.load_policy()` refuses to silently skip `vecnormalize*.pkl` (verifying SHA-256 and requiring `dummy_env_factory`), `UsbObservationSource` enforces per-`Observe` camera extrinsics-drift checking (`> 2 mm` or `> 0.5°`) with per-observation replay artifacts, and `hardware/preflight.py` validates servo responsiveness, bus voltage, PID/torque registers, and V4L2 locks prior to live motion.
