# Phase 0A-2 Implementation Plan: Extended MuJoCo Physics & Geometry Invariants

> **Parent Roadmap:** [phased_implementation_plan.md](phased_implementation_plan.md)
> **Prerequisite:** [phase_0a_geometry_and_guardrails_spec.md](phase_0a_geometry_and_guardrails_spec.md) *(Merged `RobotGeometry` single source of truth & baseline invariant suite)*
> **Follow-On Spec:** [phase_0_core_and_wiring_spec.md](phase_0_core_and_wiring_spec.md) *(Phase 0B)*
> **Status:** Implementation-ready specification (test-only follow-on PR, strictly zero behavioral changes unless an invariant exposes a real defect).
> **Scope Boundary:** Expands the MuJoCo physics and geometry invariant safety net to cover collision-approximation conservatism, closed-loop jaw-closing cube sweep, compiled grasp hulls, analytical pinch Jacobians, gravity-feedforward equilibrium, 3-cube stack reachability, and camera projection/ray-plane round-trips *before* Phase 0B refactors `PlaceSkill`, `WorldModel`, and perception.

---

## 1. Motivation & Remaining Verification Gaps

Phase 0A locked down `fixed_jaw_pad_site` in `models/so101/so101.xml`, shared `RobotGeometry` injection, raw STL jaw-axis invariants, 4-branch `wrist_roll` symmetry, and `robot_mount` invariance. Seven subtle geometry and physics assumptions remain untested directly against MuJoCo and carry high regression risk during Phase 0B–4:

1. **Analytical OBBs vs. MuJoCo contact geometry:** `SafetyMonitor` uses custom SAT/OBB math (`_obb_separation_m` over cached link boxes + `_held_object_obb`) rather than MuJoCo's collision engine. A transposed rotation matrix, missing link box, or shifted held-cube OBB can silently overestimate clearance.
2. **Closed-loop jaw-closing sweep (`held_jaw_offset_m`):** Closing the 1-DOF moving jaw sweeps a resting cube along `+X_site` toward the fixed jaw. Phase 0B models this via `held_jaw_offset_m`, but no test currently verifies the physical sweep direction, magnitude, and 4-branch invariance in closed-loop MuJoCo contact physics.
3. **Compiled grasp hulls vs. raw STL meshes:** Phase 0A tests the raw STL meshes (`wrist_roll_follower_so101_v1` / `moving_jaw_so101_v1`), whereas simulation physics actually collides with the distal convex hulls built in `backends/sim/grasp_model.py`.
4. **Analytical pinch Jacobian:** `PinchIKSolver._jacobian()` manually forms `[J_w; J_v - skew(R_sb @ p_b) @ J_w]`. A frame or sign mistake can still partially converge under damped least squares while degrading accuracy at non-zero `pad_pos_in_tcp_m` or `held_jaw_offset_m`.
5. **Gravity-feedforward sign & equilibrium:** Phase 0B introduces `downward_gravity_ff_scale` across `descend`/`lower`. No test currently proves `GravityTorqueModel.torque(q)` matches MuJoCo `qfrc_bias` and that `apply_gravity_ff(q)` actually reduces steady-state vertical sag under MuJoCo PD actuators.
6. **3-cube stack reachability & jaw clearance (Levels 0, 1, 2):** No invariant verifies that top-down `JawIKSolver` converges strictly inside joint limits across workspace `(r, azimuth)` at Level 2 height (`table_z + 2.5 * cube_side_m`) without colliding open jaws/wrist into supporting cubes below.
7. **Camera projection ↔ ray-plane round-trip:** Phase 0B (`WORLD`-everywhere perception), Phase 1 (synthetic dataset), and Phase 4 (Gemini-ER `[y, x]` ray-casting) depend on exact consistency between `overlay.CameraProjection.project_world()` and `planar.intersect_plane()` under real lens distortion.

---

## 2. Invariant Suite Specification

Add a dedicated, fast (`<15 s` total) test module **`tests/test_phase0a2_extended_invariants.py`** organized into focused, single-invariant tests (`<35` lines each, shared small helpers, zero production API leaks):

### 2.1 Analytical `SafetyMonitor` OBBs vs. MuJoCo True Contact Distance
- **Test:** `test_safety_monitor_obb_clearance_is_conservative_against_mujoco_contacts`
- **Setup:** Compile a MuJoCo model containing an explicit test `ObstacleBox` geom alongside the robot arm (swept across arm-adjacent, wrist-adjacent, and Level-1/Level-2 held-cube poses) and mirror the exact same box in `SafetyMonitor.set_collision_scene(...)`.
- **Assertions:**
  - Whenever `mujoco.mj_collision` reports a contact between any robot/held geom and the obstacle box, `SafetyMonitor.clearance_margin(q)` (with `obstacle_clearance_m=0.0`) is strictly `<= 0.0` (never misses an actual collision).
  - Across non-colliding poses, `SafetyMonitor` separation does not overestimate true `mujoco.mj_geomDistance` beyond a small mesh-vs-OBB tolerance (`<= 5 mm`).

### 2.2 Closed-Loop Jaw-Closing Cube Sweep (`held_jaw_offset_m` Empirical Truth)
- **Test:** `test_closed_loop_grasp_sweeps_cube_along_plus_x_site_symmetrically`
- **Setup:** Spawn a single 25.4 mm cube in `build_multi_cube_grasp_model` resting on the tabletop; position the open top-down gripper at `pick_pinch_point_b` across all 4 `SYMMETRIC_BRANCH_OFFSETS_RAD` (`0°, ±90°, 180°`), close to `close_deg`, and lift `30 mm`.
- **Assertions:**
  - Measured grasped cube center in `{gripper_site}` (`R_sb.T @ (p_cube - p_tcp)`) shifts strictly in **`+X_site`** relative to `pick_pinch_point_b` (by `> 1.5 mm` and `< pinch_clearance_m + 3.0 mm`).
  - Lateral (`|y_site|`) and vertical (`|z_site|`) drift relative to `pick_pinch_point_b` stays `< 2.5 mm`.
  - Sweep `Δx_site` agrees across all 4 `wrist_roll` branches within `< 1.5 mm`.

### 2.3 Compiled Grasp Hulls vs. `fixed_jaw_pad_site` & Raw STL Meshes
- **Test:** `test_compiled_grasp_hulls_match_pad_site_and_bracket_cube_size`
- **Setup:** Build a model via `build_multi_cube_grasp_model(env_cfg.sim_config(), gripper_cfg, object_specs=...)` and inspect the compiled `fixed_pad` and `moving_pad` convex hull vertices (`geom_type == mjGEOM_MESH`) in `{gripper_site}` at `open_deg` and `close_deg`.
- **Assertions:**
  - `fixed_pad` hull inner face sits at `x_site == 0.0 ± 0.5 mm` (consistent with `fixed_jaw_pad_site`).
  - At `open_deg`, the clear gap between `moving_pad` and `fixed_pad` exceeds `cube_side_m + 2 * pinch_clearance_m`.
  - At `close_deg`, the gap between `moving_pad` and `fixed_pad` is strictly `< cube_side_m` (guaranteeing positive pinch closure).

### 2.4 Analytical Pinch Jacobian vs. Central Finite Differences
- **Test:** `test_pinch_ik_jacobian_matches_finite_differences`
- **Setup:** Evaluate `PinchIKSolver._jacobian()` across a deterministic set of feasible arm poses `q` for both default `pad_pos_in_tcp_m = 0` and a shifted/rotated `GripperFrameSpec` (non-zero `pad_pos_in_tcp_m` and `held_jaw_offset_m`).
- **Assertions:**
  - Linear rows (`3:6`) match central finite differences of `solver.forward(q)` (`eps = 1e-6 rad`) within `atol = 1e-5`.
  - Angular rows (`0:3`) match central finite differences of TCP site rotation (`log(R(q + eps)^T @ R(q - eps)) / (2 * eps)`) within `atol = 1e-5`.

### 2.5 Gravity-Feedforward Sign & Static Sag Reduction
- **Test:** `test_gravity_ff_matches_mujoco_qfrc_bias_and_reduces_static_sag`
- **Setup:** Sample representative extended poses at Level 0, Level 1, and Level 2 heights in the shifted-table MuJoCo model.
- **Assertions:**
  - `GravityTorqueModel(model, ids).torque(q)` matches `data.qfrc_bias[ids.arm_dof_adr]` (with `qvel = 0`) within `atol = 1e-9`.
  - Holding each pose under MuJoCo's PD actuators for 1 s of simulation: commanding `planner.apply_gravity_ff(q)` reduces steady-state vertical TCP Z sag by `>= 80%` relative to commanding uncompensated `q`.

### 2.6 3-Cube Stack Reachability & Support-Clearance Envelope (Levels 0, 1, 2)
- **Test:** `test_three_cube_stack_levels_reachable_without_support_collision`
- **Setup:** Evaluate a workspace grid of `(r, azimuth)` targets across `level in (0, 1, 2)` (`z = table_z + (level + 0.5) * cube_side_m`) using `PhysicalTrajectoryPlanner` / `JawIKSolver` and a 3-cube `build_multi_cube_grasp_model` scene with `cube_0` (and `cube_1` for Level 2) seated below the target.
- **Assertions:**
  - Top-down IK converges (`error_m < 1e-3`, tilt within tolerance) with all 5 arm joints strictly inside physical `JointLimits`.
  - At the open-jaw `descend` / release configuration for Level 1 and Level 2, `mujoco.mj_collision` reports zero robot-to-support-cube contact (jaws and wrist clear the tower below).

### 2.7 Camera Projection ↔ Ray-Plane Round-Trip Under Distortion
- **Test:** `test_camera_projection_and_ray_plane_round_trip_with_distortion`
- **Setup:** Load the calibrated C920s intrinsics/distortion and an oblique `world_from_camera` pose (`~40°`, matching `configs/vision/physical_setup.json`), and sample world points across Level 0, 1, and 2 horizontal planes (`z = table_z + (level + 0.5) * cube_side_m`).
- **Assertions:**
  - Projecting each 3D point via `CameraProjection.project_world()`, undistorting with `cv2.undistortPoints`, and intersecting the ray against its known horizontal plane via `planar.intersect_plane()` recovers the exact original 3D world point within `atol = 1e-6 m`.

---

## 3. Scope Rules & Bug-Discovery Policy

- **Default:** Test-only PR adding `tests/test_phase0a2_extended_invariants.py` (no production code changes).
- **If an invariant fails on a genuine bug:** Fix the bug cleanly in the same PR (following `AGENTS.md`: `<25`-line functions, `complexipy <= 10`, zero AST boundary violations) and record any sim2real/dynamics discovery in `reports/`.
- **Keep tests fast and readable:** Reuse shared module-level fixtures/helpers, check `model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH` whenever matching `geom_dataid`, and keep every test function focused on a single physical invariant.

---

## 4. Verification Gates

All gates must pass before merging and starting Phase 0B:
```bash
pytest tests/test_phase0a2_extended_invariants.py tests/test_phase0a_geometry_invariants.py tests/test_phase0a_visual_overlay.py tests/test_architecture_boundaries.py
pyright
ruff check src tests/test_phase0a2_extended_invariants.py
complexipy src/rbe_501_so101
python scripts/runs/run_task.py --task pick_place --rung c --sim
python scripts/runs/run_task.py --task stacking --rung c --sim
```
