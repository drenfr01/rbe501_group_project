# Sim2Real Findings: Phase 0A-2 Extended Physics & Geometry Invariants

**Date:** 2026-12-26
**Branch:** `phase-0a2-more-geometric-invariant-tests`

## Summary of Sim2Real & Geometric Envelope Discoveries

Auditing and tightening the Phase 0A-2 extended MuJoCo invariant suite (`tests/test_phase0a2_extended_invariants.py`) against exact contact solver states, mesh bounding boxes, and 5-DOF workspace boundaries uncovered three concrete sim-to-real and planning findings directly relevant to Phase 0B (`held_jaw_offset_m`, `PlaceSkill`, multi-cube stacking) and the academic paper:

### 1. Soft-Contact Jaw Interpenetration Biases Sim-Measured `held_jaw_offset_m` by ~1.8 mm
- **Observation:** In closed-loop MuJoCo grasp trials (`GripperConfig.close_deg = -10°`, `kp = 4 N·m/rad`, `pad_solref = (0.005, 1.0)`, `pinch_clearance_m = 4.0 mm`), closing the moving jaw sweeps a resting 25.4 mm cube along `+X_site` by **`+5.82 to +5.85 mm`** across all four `wrist_roll` branches (`cube_site[0] ≈ -10.88 mm`, symmetric within `<0.05 mm`).
- **Root Cause:** Although the fixed inner pad sits at `x_pad = 0.00 mm`, the closed jaw stalls at `+4.03°` (14° above commanded `-10°`), compressing the cube **`1.77–2.01 mm` into `fixed_finger_pad`** and **`2.21–2.60 mm` into `moving_finger_pad`** (~4.3 mm total elastic contact interpenetration).
- **Sim2Real Impact:** On rigid 3D-printed PLA jaws grasping a rigid PLA cube, the cube cannot penetrate solid plastic—its physical `+X_site` sweep stops at `<= pinch_clearance_m` (`~4.0 mm`). Calibrating Phase 0B's `held_jaw_offset_m` directly from MuJoCo trajectories (`~5.8 mm`) would introduce a **~1.8 mm lateral placement bias on hardware**; conversely, a hardware-calibrated `held_jaw_offset_m` will differ from MuJoCo by the pad penetration depth unless contact stiffness (`solref`) or `close_deg` is matched.
- **Test Guardrail:** `test_closed_loop_grasp_sweeps_cube_along_plus_x_site_symmetrically` now explicitly checks and bounds `max_pad_penetration_m` alongside the `+X_site` sweep range.

### 2. Level-2 Carry & Hover Reachability Envelope Is Tighter Than `PhysicalPickPlaceConfig` Radial Bounds
- **Observation:** Sweeping top-down `JawIKSolver(planar_axis=True)` across all 4 `wrist_roll` branches for 3-cube stacking shows:
  - Level-2 placement height (`z = table_z + 2.5 * side_m = 545.9 mm`): reachable across `az in [-45°, +45°]` for `r in [0.14, 0.26] m`.
  - Level-2 hover (`+40 mm`, `585.9 mm`) and carry (`+50 mm`, `595.9 mm`): reachable across `az in [-45°, +45°]` for **`r in [0.14, 0.24] m`**, but **unreachable at `r = 0.12 m`** (`PhysicalPickPlaceConfig.radial_min_m`) and **`r >= 0.26 m`** (below `PhysicalPickPlaceConfig.radial_max_m = 0.300 m`).
- **Sim2Real Impact:** A 5-DOF arm must flex the wrist sharply to stay top-down near the top of a 3-cube tower. Placing a tower at the inner (`0.12 m`) or outer (`0.26–0.30 m`) edges of the single-cube pick-and-place workspace will fail Level-2 carry planning even when Level-0 pick succeeds.
- **Test Guardrail:** Added `test_level2_hover_and_carry_envelope_reachable` locking in the validated `r in [0.14, 0.24] m, az in [-45°, +45°]` envelope, and upgraded `test_three_cube_stack_levels_reachable_without_support_collision` to verify zero contact against worst-case 45°-rotated support cubes for both open and closed jaws plus tabletop clearance at Level 0.

### 3. `SafetyMonitor` Single-AABB Conservatism on L-Shaped Gripper Mesh (`-15.1 mm`)
- **Observation:** Tightening the OBB-vs-MuJoCo contact invariant to `1e-5 m` confirmed `SafetyMonitor.obstacle_clearance_m(q) <= true_dist` strictly across all probed arm, jaw, and held-cube configurations (zero unsafe overestimates). However, probing along `+X_site` from the held cube showed `obb_dist - true_dist = -15.1 mm` because `SafetyMonitor` fits one local AABB around the entire L-shaped `wrist_roll_follower_so101_v1` mesh (wrist collar + protruding fixed finger).
- **Sim2Real Impact:** This conservatism is strictly safe (never misses a real collision), but planners placing cubes within `<18 mm` of an adjacent obstacle on the `+X_site` side of the fixed jaw may trigger false-positive `SafetyAbort`s unless the wrist branch is rotated or the mesh is decomposed.
