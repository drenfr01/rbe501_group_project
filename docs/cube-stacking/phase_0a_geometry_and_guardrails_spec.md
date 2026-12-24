# Phase 0A Implementation Plan: MJCF Single Source of Truth & Physics Invariant Safety Net

> **Parent Roadmap:** [phased_implementation_plan.md](phased_implementation_plan.md)
> **Follow-On Spec:** [phase_0_core_and_wiring_spec.md](phase_0_core_and_wiring_spec.md) *(Phase 0B)*
> **Status:** Implementation-ready technical specification (TDD-first, strictly behavior-preserving, zero new dependencies).
> **Scope Boundary:** Establishes a single authoritative robot-geometry source in `so101.xml`, eliminates duplicated Python geometry constants, installs a MuJoCo physical-invariant test suite, and adds a lightweight 3D visual sanity overlay *before* Phase 0B refactors `PlaceSkill`, `WorldModel`, and `app/wiring.py`.

---

## 1. Current Issues

Before refactoring `PlaceSkill`, `WorldModel`, and multi-object wiring in Phase 0B, three structural geometry and verification gaps create high risk of silent sign, axis, or frame bugs:

1. **Robot-intrinsic geometry is duplicated across `so101.xml` and multiple Python modules.**
   - `shoulder_pan` XY is hardcoded as `SIM_PAN_AXIS_XY = (-0.1611647, 0.0)` in `core/config.py`, approximated again as `env_cfg.robot_mount_pos_m[0] + 0.039` in `tasks/stacking/env.py`, and queried from MuJoCo in `kinematics/pinch_ik.py`.
   - `SIM_ROBOT_MOUNT_POS_M` duplicates the mount pose declared in `models/so101/so101.xml`, while `table_z_world_m` is environment desk calibration (`PhysicalEnvironmentConfig` / calibration JSON) and must stay cleanly separated from robot-intrinsic CAD geometry.
   - The fixed-jaw pinch offset (`-(side_m / 2 + pinch_clearance_m)` along `X_site`) is duplicated between `core/config.py::GripperConfig.pinch_point_b()` and `safety/monitor.py::SafetyMonitor._held_object_obb()`, with no named pad-surface site in `so101.xml` anchoring the jaw-closing axis.
2. **Existing unit tests assert hardcoded numbers instead of MuJoCo physical invariants.**
   - Tests that check `pinch_point_b` numerically can still pass if a sign or axis (`+Y` vs. `+X`) is wrong relative to the real SO-101 jaw meshes.
   - There is no automated test asserting that all 4 `wrist_roll` branches (`0°, ±90°, 180°`) land symmetrically in closed-loop MuJoCo physics, or that `WorldModel` / `CollisionScene` behavior is invariant to `robot_mount` frame shifts.
3. **Geometry debugging relies on text logs rather than 3D visual inspection.**
   - Without a quick visual overlay projecting the gripper TCP frame (`+X` jaw-closing, `+Z` approach), pick/held pinch points, and `CollisionScene` boxes onto a rendered frame, a flipped axis or misplaced collision box can hide through multiple PRs.

---

## 2. Proposed Fixes

Phase 0A introduces **zero behavioral changes** to existing pick-and-place or stacking tasks while locking down geometric truth and verification guardrails:

1. **Make `models/so101/so101.xml` the single source of truth for robot-intrinsic geometry via `kinematics/geometry.py`.**
   - Add an explicit `fixed_jaw_pad_site` on `gripper_link` in `models/so101/so101.xml` documenting the jaw-closing frame (`+X_site` toward fixed jaw, `-X_site` into the jaw opening toward moving jaw, `+Z_site` downward approach when top-down, `+Y_site` along the jaw hinge axis).
   - Add a small Layer-1 `RobotGeometry` frozen dataclass (`src/rbe_501_so101/kinematics/geometry.py`) constructed once from `(model: mujoco.MjModel, sim_cfg: SimConfig)` exposing **strictly robot-intrinsic CAD geometry** (keeping calibrated `table_z_world_m` in `PhysicalEnvironmentConfig` / calibration JSON, never mixed into CAD):
     - `robot_mount_pos_m: np.ndarray` (from `model.body(sim_cfg.robot_root_body).pos`)
     - `pan_axis_xy_world_m: np.ndarray` (from `data.xanchor[pan_joint][:2]` at reference kinematics)
     - `pick_pinch_point_b(side_m: float, clearance_m: float) -> np.ndarray` (open-jaw phases: `hover`, `descend`, `retreat`) and `held_pinch_point_b(side_m: float, held_jaw_offset_m: float = 0.0) -> np.ndarray` (closed-jaw held phases: `lift`, `carry`, `lower`, and `SafetyMonitor._held_object_obb()`) along the verified `X_site` jaw-closing axis.
   - Replace hardcoded `SIM_PAN_AXIS_XY`, `robot_mount_pos_m[0] + 0.039`, and duplicated `pinch_offset_x` formulas in `planning/planner.py`, `tasks/stacking/env.py`, `safety/monitor.py`, and `perception/cube_cv.py` (keeping legacy constant aliases in `core/config.py` only if required for backward-compatible imports, verified against `MjModel` in tests).
2. **Add a MuJoCo Physics & Geometry Invariant Test Suite (`tests/test_phase0a_geometry_invariants.py`).**
   - **Mesh-grounded jaw-axis invariant:** Query the actual `fixed_jaw_mesh` and `moving_jaw_mesh` world positions in MuJoCo at a top-down pose and assert:
     - `pick_pinch_point_b` lies *between* the fixed jaw pad and moving jaw pad (on the `-X_site` side of `gripper_site`).
     - Moving the gripper along `+X_site` (`+rotation[:, 0]`) strictly **increases** separation between the fixed-jaw mesh and a cube placed at `held_pinch_point_b`.
     - Moving along `Y_site` (`rotation[:, 1]`) stays parallel to the jaw pad face (confirming why `Y` is *not* the jaw-closing axis).
   - **MJCF-vs-Config consistency invariant:** Assert that `RobotGeometry.from_model(...)` matches `SIM_ROBOT_MOUNT_POS_M` and `SIM_PAN_AXIS_XY` within `1e-5 m` on **both** nominal `so101.xml` (`table_z = 0.475 m`) and shifted physical `load_sim_model(PhysicalEnvironmentConfig().sim_config())` (`table_z = 0.48241 m`) models — verifying robot CAD geometry is invariant to desk-height calibration while the shifted `table_top` geom matches `env_cfg.table_z_world_m`.
   - **4-branch `wrist_roll` closed-loop placement symmetry:** Execute closed-loop MuJoCo pick-and-place across all 4 branches (`0°, +90°, 180°, -90°`) and assert final cube world `(x, y)` dispersion stays tightly bounded.
   - **`robot_mount` frame-shift invariance:** Shift `world_from_mount` by an arbitrary 3D translation and assert `FrameConverter` + `WorldModel.to_collision_scene()` produces identical world-frame `ObstacleBox` poses.
   - **Baseline SIL regression:** Assert `--sim` `pick_place` and `stacking` Rung C succeed before Phase 0B begins.
3. **Add a lightweight 1-frame 3D visual sanity overlay (`src/rbe_501_so101/perception/visual_debug.py` or `backends/sim/visual_debug.py`).**
   - Provide a small, pure rendering helper `render_geometry_sanity_overlay(...)` that projects and draws:
     - Gripper TCP axes (`+X` red = toward fixed jaw, `+Y` green = hinge axis, `+Z` blue = approach),
     - `pick_pinch_point` and `held_pinch_point` markers,
     - Active `CollisionScene` `ObstacleBox` wireframes and `HeldObjectSpec` box.
   - Used in tests/scripts to emit a verifiable PNG artifact when validating Phase 0B geometry changes.

---

## 3. Implementation Details

All changes follow `AGENTS.md`: frozen dataclasses, Python 3.12+ syntax, functions `<25` lines, `ruff` McCabe complexity `<= 10`, `complexipy <= 10`, `pyright` standard mode, AST layer purity, and strict TDD.

### 3.1 MJCF Site & Layer-1 `RobotGeometry`

#### A. `models/so101/so101.xml`
- Under `gripper_link`, alongside `gripper_site`, add `fixed_jaw_pad_site` aligned with `gripper_site` (`quat="0 0 1 0"`, visual `rgba="0 1 0 0"` so it is invisible in normal renders but inspectable in MuJoCo viewer / queried by `MjModel`), with an XML comment explicitly documenting the gripper local frame convention:
  - `+X_site`: toward fixed jaw
  - `-X_site`: into jaw opening (toward moving jaw)
  - `+Y_site`: moving-jaw hinge axis (parallel to jaw pad faces)
  - `+Z_site`: outward/downward approach vector (`[0, 0, -1]` in world when top-down)

#### B. `src/rbe_501_so101/kinematics/geometry.py` (Layer 1 — imports only `core` + `mujoco` + `numpy`)
- `GripperFrameSpec(frozen=True, slots=True)`:
  - `site_name: str = "gripper_site"`
  - `pinch_clearance_m: float = 0.004`
  - `held_jaw_offset_m: float = 0.0` *(physical closed-jaw sweep toward `+X_site`, default `0.0` in Phase 0A to preserve exact baseline behavior)*
  - `pick_pinch_point_b(side_m: float) -> np.ndarray`: returns `np.array([-(side_m / 2.0 + self.pinch_clearance_m), 0.0, 0.0])` *(open-jaw phases: `hover`, `descend`, `retreat`)*
  - `held_pinch_point_b(side_m: float) -> np.ndarray`: returns `np.array([-(side_m / 2.0 + self.pinch_clearance_m) + self.held_jaw_offset_m, 0.0, 0.0])` *(closed-jaw held phases: `lift`, `carry`, `lower`, and `SafetyMonitor._held_object_obb()`)*
- `RobotGeometry(frozen=True, slots=True)`:
  - Fields: `robot_mount_pos_m: np.ndarray`, `pan_axis_xy_world_m: np.ndarray`, `gripper: GripperFrameSpec`. *(Desk `table_z_world_m` stays in `PhysicalEnvironmentConfig` / calibration JSON — never conflated with robot CAD geometry.)*
  - `@classmethod def from_model(cls, model: mujoco.MjModel, sim_cfg: SimConfig, *, gripper: GripperFrameSpec = GripperFrameSpec()) -> RobotGeometry`:
    - Reads `robot_mount_pos_m` from `model.body(sim_cfg.robot_root_body).pos`.
    - Computes `pan_axis_xy_world_m` via `mujoco.mj_kinematics` + `data.xanchor[pan_joint][:2]`.
- Wire consumers to read from `RobotGeometry`:
  - `planning/planner.py`: replace `SIM_PAN_AXIS_XY` with `self._geom.pan_axis_xy_world_m` and `self._p_b` with `self._geom.gripper.pick_pinch_point_b(...)`.
  - `tasks/stacking/env.py`: replace hardcoded `env_cfg.robot_mount_pos_m[0] + 0.039` with `self._geom.pan_axis_xy_world_m`.
  - `safety/monitor.py`: replace hardcoded `pinch_offset_x` in `_held_object_obb()` with `self._geom.gripper.held_pinch_point_b(2.0 * float(held.half_extents_m[0]))` (passing `GripperFrameSpec(pinch_clearance_m=cfg.pinch_clearance_m)` by default so existing tests remain 100% bit-for-bit identical).

### 3.2 MuJoCo Physics & Geometry Invariant Tests (`tests/test_phase0a_geometry_invariants.py`)
Write failing tests first (TDD), then implement `kinematics/geometry.py` and wiring:
1. `test_robot_geometry_matches_mjcf_and_legacy_constants`: verifies `RobotGeometry.from_model()` agrees with `so101.xml` and flags any drift against legacy constants in `core/config.py`.
2. `test_gripper_jaw_closing_axis_verified_against_mujoco_meshes`: computes exact vertex bounding boxes of `fixed_jaw_mesh` and `moving_jaw_mesh` in MuJoCo at a top-down IK pose and proves:
   - The moving jaw opens along `-X_site` and closes toward `+X_site`.
   - `pick_pinch_point_b` lies inside the open jaw gap along `-X_site`.
   - Translating the TCP along `+X_site` strictly increases clearance between the fixed-jaw mesh and a held cube, while translating along `Y_site` does not.
3. `test_four_wrist_roll_branches_place_symmetrically_in_mujoco`: verifies closed-loop MuJoCo placement across all 4 `SYMMETRIC_BRANCH_OFFSETS_RAD` (`0°, ±90°, 180°`) converges cleanly without branch-dependent axis inversions.
4. `test_world_model_collision_scene_invariant_to_robot_mount_shift`: verifies shifting `world_from_mount` leaves world-frame `ObstacleBox` centers and yaws unchanged.

### 3.3 1-Frame 3D Visual Sanity Overlay (`src/rbe_501_so101/perception/overlay.py`)
Extend existing `perception/overlay.py` (Layer 2 — already depends on `cv2` + `core`) with pure projection helpers:
- `draw_frame_axes(bgr, proj, origin_world, rot_world, length_m=0.03)`: draws RGB triad (`+X` red, `+Y` green, `+Z` blue) with labels.
- `draw_collision_scene(bgr, proj, scene: CollisionScene)`: projects and draws every active `ObstacleBox` (orange) and optional `HeldObjectSpec` (magenta) as 3D wireframes.
- Unit-test that drawing onto a synthetic RGB frame modifies pixels inside the projected ROI without raising on out-of-frame points.

---

## 4. TDD Execution Order & Verification Gates

| Slice | Tests (Write First) | Modules |
| :---: | :--- | :--- |
| **0A-1: MJCF Site & `RobotGeometry`** | `tests/test_phase0a_geometry_invariants.py` (MJCF consistency + mesh-grounded jaw-axis invariants) | `models/so101/so101.xml`, `src/rbe_501_so101/kinematics/geometry.py`, `planning/planner.py`, `safety/monitor.py`, `tasks/stacking/env.py` |
| **0A-2: Closed-Loop Symmetry & Frame Invariance** | `tests/test_phase0a_geometry_invariants.py` (4-branch symmetry + mount-shift invariance) | Verified against existing closed-loop MuJoCo stack |
| **0A-3: 3D Visual Sanity Overlay** | `tests/test_phase0a_visual_overlay.py` | `src/rbe_501_so101/perception/overlay.py` |

#### Phase 0A Verification Gates (All Must Pass Before Starting Phase 0B)
```bash
uv run pytest
uv run pyright
uv run ruff check src tests scripts
uv run complexipy src/rbe_501_so101
uv run python scripts/runs/run_task.py --task pick_place --rung c --sim
uv run python scripts/runs/run_task.py --task stacking --rung c --sim
```
- Zero test regressions, zero AST boundary violations, McCabe & cognitive complexity `<= 10`, and both `--sim` Rung C smoke runs green.
