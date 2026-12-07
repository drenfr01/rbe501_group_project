# Architecture Refactor (PRs 4–7): Control Parity, Physics SIL, Obstacle Shielding & Multi-Cube Stacking Sim2Real Findings

**Date:** 2026-12-06  
**Scope:** Implementation of PRs 4–7 from `docs/architecture_refactor_and_stacking_spec.md` — unified residual tracking & safety shielding, live `CollisionScene` + multi-cube MuJoCo scenes, composable skills + physics-backed SIL (`--sim`), and multi-cube stacking (`StackingTask`, `SO101StackReal-v0`).

---

## 1. Sim-vs-Real Control Parity & Privileged-State Isolation (PR 4)

### 1.1 Nominal Shield Isolation (Eliminating Privileged Table-Z Leakage)
- **Discovery:** Previously, `SO101PickPlaceRealEnv` constructed its `SafetyMonitor` directly on `backend.model`, whose table geom Z is jittered per episode during domain randomization (`table_z_jitter_m = ±3 mm`). That silently granted the training-time safety shield privileged knowledge of the randomized desk height that the physical robot cannot observe.
- **Resolution:** Both `SO101PickPlaceRealEnv` and `SO101StackRealEnv` now instantiate `SafetyMonitor` and `ResidualSafetyShield` on a **separate nominal (unjittered) `MjModel`**, matching the fixed physical desk model used on hardware. In addition, a continuous `w_shield_clip * (1 - alpha)` shaping penalty discourages policies from leaning against the shield boundary.
- **Verification:** Parity tests confirm bit-for-bit identical `delta_arm_rad` outputs between `SO101PickPlaceRealEnv` and `PhysicalPickPlaceRunner` when driven through the shared `ResidualSegmentTracker`.

### 1.2 Physics-SIL Bugs Caught by Closing the Loop with `LeRobotSo101Backend` (PR 6)
Running full closed-loop MuJoCo physics SIL (`RealisticSceneBackend -> SimJointBus -> LeRobotSo101Backend -> SkillKit`) immediately exposed two real dynamics/interface bugs that mock-bus unit tests missed:
1. **Delay-Queue Command Runaway (`RealisticSceneBackend.command`):** `SimJointBus.send_positions()` computes incremental deltas relative to `backend.command`. Because `RealisticSceneBackend.command` previously returned `self._servo.command` without summing the in-flight `_DelayQuantLayer._queue` and `_pending` deltas, a 2-step control delay caused `SimJointBus` to re-issue the same delta across consecutive ticks (3x command amplification). Exposing the true issued command (`_servo.command + sum(_queue) + _pending`) eliminated the overshoot and reduced closed-loop pick-and-place SIL error to **3.48 mm XY**.
2. **Frozen Gripper Limits in `SimJointBus.limits_deg()`:** `SimJointBus` previously reported `(cmd[5], cmd[5])` as the gripper's `(min, max)` range, causing `LeRobotSo101Backend._clipped_gripper_limits()` to lock the gripper command at its initial angle. Delegating to `backend.gripper_limits_rad()` restored full physical jaw actuation and encoder-based grasp confirmation.

---

## 2. Live `CollisionScene`, Workspace Ceiling & Multi-Cube Stacking Dynamics (PRs 5 & 7)

### 2.1 Tight Local OBB Shielding Against Standing Towers
- `SafetyMonitor` now precomputes oriented bounding boxes (OBBs) for all monitored arm/finger geoms plus an attached held-object OBB at the pinch site, evaluating exact 15-axis SAT OBB-vs-OBB clearance against every active `ObstacleBox` in `CollisionScene`.
- During multi-cube stacking, `WorldModel.to_collision_scene()` automatically updates the obstacle set on every `Observe`, `Pick`, and `Place` transition, exempting the target pickup cube during `Pick` and the designated support cube (`cube_0` or `cube_1`) solely during the final vertical `lower / relax / release / retreat` window directly above it.

### 2.2 SO-101 Top-Down Vertical Workspace Ceiling for 3-Cube Towers
- **Discovery:** On the 5-DOF SO-101 arm at radial reach \(r \approx 0.22\text{ m}\), the top-down pinch-point IK ceiling sits near \(z_{\text{above table}} \approx 10.5\text{–}11.0\text{ cm}\).
- For a 3-cube stack (cube side \(s = 25.4\text{ mm}\), level-2 center \(z = 2.5 s = 63.5\text{ mm}\)), using the tabletop `50 mm` carry clearance lifts `carry_z` to \(113.5\text{ mm}\) above the table, causing 3 of 4 `wrist_roll` branches to exceed the `1 mm` IK tolerance and the 4th branch to graze `cube_1` (`1.1 mm < 2.0 mm` obstacle limit).
- Reducing `StackingConfig.carry_clearance_m` to **`0.035 m`** (`98.5 mm` above table — still `> 35 mm` above the 2-cube tower) stays cleanly inside the 4-branch top-down IK envelope and enables full closed-loop **3-cube stacking** in physics SIL with **2.60 mm** XY error at Level 1 (`cube_1` on `cube_0`) and **2.55 mm** XY error at Level 2 (`cube_2` on `cube_1`), re-observing after Level 1 so Level 2 tracks the actual measured XY and yaw of `cube_1`.

### 2.3 Zero-Shot 139D Policy Transfer (`pick_place -> stacking`)
Keeping the canonical **139D** hardware-observable observation schema (`real_pick_place_v1`) as the default for `SO101StackReal-v0` (with opt-in 141D `stack_v1` ablation) allows direct cross-task evaluation and fine-tuning guarded by `TaskPolicyRepository(..., allow_transfer=True)`.

Paired 5-episode evaluation on nominal `SO101StackReal-v0` (randomized cube XY and yaw):

| Policy | Grasp Rate | Stack Success | Mean XY Error (mm) | Mean Shield \(\alpha\) | Mean Return |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classical Zero-Residual Baseline | 100% | 100% | 4.02 | 1.000 | 324.7 |
| Zero-Shot 139D `pick_place` SAC (`sac_100k_v2_s0`) | 100% | 80% | 5.22 | 0.996 | 243.7 |

- **Observation:** The zero-shot tabletop policy transfers with 100% grasp rate and 80% stacking success without any stacking training; `mean_shield_alpha = 0.996` confirms that the live `CollisionScene` + `ResidualSafetyShield` actively intervenes to protect the standing base cube when the tabletop-trained residual pushes near the support boundary. Dedicated fine-tuning on `SO101StackReal-v0` (using the `w_base_disturbance` penalty for `> 2 mm` base shift) is expected to close the remaining gap under domain randomization.
