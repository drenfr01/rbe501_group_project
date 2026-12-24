# Phase 0B Implementation Plan: Core Contracts, `PlaceSkill` Parity, `WORLD`-Only `WorldModel` & 3-Axis DI Wiring

> **Parent Roadmap:** [phased_implementation_plan.md](phased_implementation_plan.md)
> **Prerequisite:** [phase_0a_geometry_and_guardrails_spec.md](phase_0a_geometry_and_guardrails_spec.md) *(MJCF `RobotGeometry` single source of truth & MuJoCo physical-invariant safety net must be merged first.)*
> **Status:** Implementation-ready technical specification (TDD-first, no new ML or cloud dependencies).
> **Scope Boundary:** Built on Phase 0A's verified geometry and physics invariants, Phase 0B closes foundational safety, perception-state, control/RL-parity, and clean dependency-injection gaps before Phase 1 (YOLO-seg dataset/training), Phase 3 (3-cube RL), and Phase 4 (Vertex AI Gemini Robotics-ER 2). Existing `--task pick_place` behavior remains strictly backward-compatible.

---

## 1. Current Issues

Before adding learned perception, 3-cube RL, or a VLM planner, six concrete problems in the current codebase either break live multi-cube stacking or create hidden safety, parity, and extensibility defects:

1. **Live camera wiring is locked to a single cube, requires a destination tag, and lacks hardware lock/replay provenance.**
   Running live hardware tasks currently routes through `UsbEstimateSource` and `StationarySceneCapturer`, which always emit a single `cube_0`, fail if destination AprilTag `7` is absent, overwrite a single debug JPEG per run (making failed Level-2 stacks impossible to replay offline), and do not verify/log V4L2 camera lock readback or STS3215 servo registers.
2. **Multi-frame observation bursts can mix detectors, accept 1-frame ghosts, and swap identical cube IDs.**
   `StationaryObservationCapturer` does not filter frames to a single detector source, does not require a majority frame quorum (a single glare false positive passes with `0.0 mm` spread), and groups detections strictly by string `object_id`.
3. **Mixed coordinate frames break post-place matching, hidden cubes vanish from collision safety, and visibility is conflated with physical existence.**
   - `PlanarLocalizer.observe_frame()` emits poses in `FrameId.ROBOT_MOUNT`, whereas `PlaceSkill.run()` writes `mark_placed()` in `FrameId.WORLD` (~518 mm apart). Comparing them without enforcing one canonical frame breaks every live post-place match.
   - `WorldModel.to_collision_scene()` skips `OCCLUDED` cubes, erasing hidden obstacles from `SafetyMonitor`.
   - `TrackedObject` does not separate visibility (`is_visible`, `last_observed_s`) from physical existence, and `StackingTask` reads raw `SceneObservation` in both `_stack_one_level()` and `_verify_level_stability()`—crashing or computing fake `0.0 mm` base-shift checks when a support cube is occluded.
4. **`PlaceSkill`, `PickSkill`, and RL control have lowering, release, failure-safety, and train–deploy parity bugs.**
   - **Missing gravity-FF touchdown compensation:** `PlaceSkill._guarded_lower()` omits `z_eff_cmd_m` when calling `GuardedLoweringController.step()`.
   - **Missing RL zero-stress release:** RL `lower_full` skips `relax_steps`, leaving stored servo spring tension on release.
   - **Unsafe failure/timeout semantics:** `PlaceSkill.run()` calls `mark_placed()` inside `finally:` (falsely marking an aborted/still-held cube as `STACKED`), unconditionally opens the jaw on `LoweringStatus.TIMEOUT` (risking mid-air drops), and retreats without verifying the jaw encoder reached `open_rad`.
   - **Hardcoded pick-vs-held jaw geometry & no downward-FF ablation:** Closing a 1-DOF moving jaw sweeps the cube toward the fixed jaw along **`+X_site`** (`rotation[:, 0]`), creating a physical pick-vs-held offset along `X_site`, and `apply_gravity_ff()` has no smooth `downward_gravity_ff_scale` toggle to ablate the previously measured `+12.4 mm` elevated classical drop.
   - **RL observation & reset drift:** `SO101StackRealEnv` manually appends `141D` (`stack_v1`) features outside `ResidualSegmentTracker` (with `max_stack_level=1` vs. hardcoded deploy defaults), `PickSkill` resets `tracker` *before* `hover`/`_settle()` instead of *at* hover before `descend`, and `app/wiring.py` hardcodes `obs_schema="real_pick_place_v1"` / `obs_dim=139` while skipping `VecNormalize` stats.
5. **System-1 skills, observation builders, and 3-axis backends are tightly coupled to Residual SAC and hardcoded enums.**
   - `PlaceSkill` branches on `if policy is not None:` (blocking ablations like *"RL transport + guarded lowering"* or future RBE 502 / SmolVLA controllers), `SegmentTracker.compute_step()` takes `policy` directly per tick, and `app/wiring.py` lacks open-ended registries across Perception, Planner, and Controller axes.
   - The `--sim` stacking scene spawns red/green/blue cubes rather than 3 identical blue cubes.
6. **Layer-0 contracts and AST boundaries are not ready for Phase 1–5 adapters.**
   `core/` lacks pure Python/NumPy contracts for `SceneImage`, `ObjectMask`, `ObjectMaskDetector`, `EmbodiedPlanner`, `ToolSpec` / `SymbolicToolCall`, `ArtifactStore`, `ObservationBuilder`, `LoweringStrategy`, `ObjectAssociator`, `extents_m`, and `SafetyChecker.reset_timing()`. `tests/test_architecture_boundaries.py` does not yet allow Layer-2 `agents/` and `cloud/` or forbid `scipy`/`ultralytics`/`google`/`PIL` in `core/`.

---

## 2. Proposed Fixes

Following Section 7 of [phased_implementation_plan.md](phased_implementation_plan.md) (*Production Robotics Guardrails*), every fix below addresses a proven bug or clean DI boundary—**explicitly avoiding speculative band-aid tweaks** (no double-counted occluded-box inflation, no speculative Y-trim, and no unmeasured post-open lateral nudge):

1. **Establish Layer-0 contracts, clean DI protocols, and AST boundaries.**
   Add pure Python/NumPy DTOs and protocols in `core/` (`SceneImage`, `ObjectMask`, `ToolSpec`, `SymbolicToolCall`, `PlannerDecision`, `TrackingContext`, `ObjectMaskDetector`, `EmbodiedPlanner`, `ArtifactStore`, `ObservationBuilder`, `LoweringStrategy`, `ObjectAssociator`, `extents_m` on object DTOs, and `SafetyChecker.reset_timing()`). Keep concrete backend names out of Layer-0 enums by using open-ended Layer-4 registries. Lock down `tests/test_architecture_boundaries.py`.
2. **Fix `PlaceSkill`, `PickSkill`, and RL parity by construction.**
   - Inject `LoweringStrategy` (`GuardedLoweringStrategy` vs. `TrajectoryLoweringStrategy`) into `PlaceSkill` via `ControllerBundle`, eliminating `if policy is not None:` branching and enabling any transport/lowering combination.
   - Pass `z_eff_cmd_m` into `GuardedLoweringController.step()` inside `GuardedLoweringStrategy`.
   - Share one `_zero_stress_relax()` helper unconditionally across all lowering strategies.
   - Fix `PlaceSkill` safety semantics: call `mark_placed()` **only after `_open_jaw()` completes**, gate `LoweringStatus.TIMEOUT` release on a safe height band above `rest_z`, and verify the gripper encoder reached `open_rad` (within tolerance) before vertical retreat.
   - Use Phase 0A's verified **`X_site` (`rotation[:, 0]`)** `pick_pinch_point_b` vs. `held_pinch_point_b` (`held_jaw_offset_m`, default `0.0`) consistently across `PickPlan`, `PlacePlan`, and `SafetyMonitor._held_object_obb()`.
   - Add a smooth `downward_gravity_ff_scale` (`default=1.0`, validated in `[0.0, 1.0]`) applied consistently across `descend`, `_close_and_confirm` (preventing upward step jerks during jaw closure), `lower_approach`, and `lower`.
   - Move `ctx.tracker.reset()` in `PickSkill` to right after `_settle()` (matching `SO101StackRealEnv.reset()`), and share **one `ObservationBuilder` implementation** (`139D` `PickPlaceObsBuilder` / `141D` `StackingObsBuilder`) across both Gym envs and `ResidualSegmentTracker`, parameterized from an immutable `PolicyMetadata` contract (`obs_schema`, `obs_dim`, `history_len`, `max_stack_level`, `downward_ff_scale`).
3. **Enforce a `WORLD`-only `WorldModel` state machine with separated within-burst vs. across-time association.**
   - Require `FrameConverter` when ingesting `SceneObservation` into `WorldModel` so every `TrackedObject.pose` lives strictly in **`FrameId.WORLD`**; fail fast (`ValueError`) on mixed frames in `match_positions_3d`.
   - Keep `OCCLUDED` / `is_visible=False` stationary cubes in `CollisionScene` at their last-known pose using existing `SafetyMonitor.obstacle_clearance_m` (no double-counted margins).
   - Keep `SceneObservation` strictly raw camera output; record `is_visible` and `last_observed_s` on `TrackedObject`; update **both** `StackingTask._stack_one_level()` and `_verify_level_stability()` to read `ctx.world` (requiring fresh visibility for pickup targets and placed top cubes while allowing occluded support cubes without fake `0.0 mm` shift checks).
   - Separate responsibilities cleanly: `StationaryObservationCapturer` handles **within-burst** consensus (pure-source filter, majority quorum `>= ceil(N/2)`, pure-NumPy 3D matching), while an injectable **`ObjectAssociator`** (default: `Hungarian3DAssociator`) handles **across-time** identity matching inside `WorldModel`.
4. **Wire live multi-object USB capture with hardware provenance and per-observation replay artifacts.**
   - Implement `UsbObservationSource` backed by `PlanarLocalizer.observe_frame(require_destination=False)` + `MultiObjectLocalizer` + shared `_UsbCameraSession`, with clean `close()` handling.
   - Read back actual V4L2 camera properties (`focus`, `exposure`, `auto_exposure`, `wb_temperature`, `fps`) and STS3215 `MotorSettings` into `trial.json` provenance, save timestamped per-observation RGB frames + `WorldModel` snapshots into a trial artifact directory for offline replay, and call `SafetyChecker.reset_timing()` around stationary perception pauses.
   - *Scope note:* Because existing HSV `MultiColorCubeLocalizer` extracts a single contour per color spec, Phase 0B live Rung A validates multi-object capture with desk anchors + distinct top tags (or non-overlapping tabletop cubes), deferring tagless touching/stacked identical blue-cube segmentation to Phase 2 (`YOLO-seg`).
5. **Add open-ended 3-axis registries, schema-driven policy loading, 3-blue-cube `--sim`, and CLI flags.**
   - Add `PerceptionRegistry`, `PlannerRegistry`, and `ControllerRegistry` in `app/` (mirroring `TaskRegistry`) using string keys.
   - Inject `ResidualPolicy` inside `ResidualSegmentTracker` at construction time so skills never pass `policy` per tick.
   - Make policy loading read the full contract from `run_config.json` (loading `VecNormalize` stats when present), switch `--sim` stacking to **3 identical blue 25.4 mm cubes**, and add `--perception`, `--planner`, `--controller`, `--goal`, and `--downward-ff-scale` to `scripts/runs/run_task.py` (logging `axes`, stage latencies, and non-default config overrides in `trial.json`).

---

## 3. Implementation Details

All changes follow `AGENTS.md`: frozen dataclasses / `StrEnum`s, Python 3.12+ syntax, functions `<25` lines, `ruff` McCabe complexity `<= 10`, `complexipy <= 10`, `pyright` standard mode, zero magic numbers, and strict TDD.

### 3.1 Layer-0 Domain Contracts, DI Protocols & Architecture Boundaries

#### A. Enums (`src/rbe_501_so101/core/enums.py`)
Keep Layer-0 enums focused on domain concepts (not an exhaustive list of third-party backends):
- Extend `LocalizationSource` with `YOLO_SEG = "yolo_seg"` and `GEMINI_ER = "gemini_er"` (provenance labels).
- Keep registry keys (`perception`, `planner`, `controller`) as validated strings owned by Layer-4 registries (`PerceptionRegistry`, `PlannerRegistry`, `ControllerRegistry`) so new experiments (`sam3`, `smolvla`, `admittance`, `dob`) never require editing Layer 0.

#### B. Pure Domain DTOs (`src/rbe_501_so101/core/types.py`)
Keep every DTO immutable (`frozen=True`, `slots=True` where appropriate) and NumPy-only:
- `SceneImage`:
  - `rgb: np.ndarray` (`(H, W, 3)` `uint8`, read-only via `freeze_array(..., finite=False, dtype=np.uint8)`), `intrinsic: np.ndarray` (`(3, 3)` `float64`), `distortion: np.ndarray` (1D `float64`), `timestamp_s: float`, `camera_id: str = "overhead_c920s"`.
  - Attach optional `image: SceneImage | None = None` to `SceneObservation` (serialized summary logs `has_image`, shape, and optional saved artifact path—never raw pixels).
- `ObjectMask`: `mask: np.ndarray` (`(H, W)` `bool`), `score: float`, `label: str = "cube"`, `bbox_xyxy: tuple[int, int, int, int] = (0, 0, 0, 0)`.
- `ToolSpec`: declarative tool descriptor (`name: str`, `description: str`, `parameters_schema: Mapping[str, Any]`) so future non-stacking tasks expose new skills without changing `core/`.
- `SymbolicToolCall`: `name: str`, `args: Mapping[str, Any] = field(default_factory=dict)`, `rationale: str = ""`, `call_id: str = ""`.
- `PlannerDecision`: `tool_call: SymbolicToolCall`, `raw_text: str = ""`, `latency_ms: float = 0.0`, `model_id: str = ""`.
- `TrackingContext`: `support_top_z_m: float | None = None`, `target_level: int = 0`, `image: SceneImage | None = None`, `task_extras: Mapping[str, float] = field(default_factory=dict)`.
- `ObsBuildInput`: typed input bundle passed to `ObservationBuilder.build(...)` (`state`, `q_ref`, `g_ff`, `cart_err_m`, `last_residual_rad`, `phase`, `phase_progress`, `is_grasped`, `context: TrackingContext`).
- **Non-cube readiness:** Add optional `extents_m: tuple[float, float, float] | None = None` (with `@property def resolved_extents_m -> tuple[float, float, float]` defaulting to `(side_m, side_m, side_m)`) on `ObjectSpec`, `DetectedObject`, and `TrackedObject`, and use `resolved_extents_m / 2` in `WorldModel.to_collision_scene()`.
- **Immutable checkpoint contract (`PolicyMetadata`):** Extend `PolicyMetadata` with optional backward-compatible fields `max_stack_level: int = 1`, `downward_ff_scale: float = 1.0`, `control_dt_s: float = 1.0 / 30.0`, and `vecnormalize_sha256: str | None = None`.

#### C. Layer-0 Protocols (`src/rbe_501_so101/core/protocols.py`)
Add runtime-checkable protocols with zero third-party types:
- `ObjectMaskDetector(Protocol)`: `detect_masks(image: SceneImage, *, roi_xyxy: tuple[int, int, int, int] | None = None) -> tuple[ObjectMask, ...]`.
- `EmbodiedPlanner(Protocol)`: `next_action(*, goal: str, world: WorldModel, image: SceneImage | None, tools: tuple[ToolSpec, ...], history: tuple[Mapping[str, Any], ...] = ()) -> PlannerDecision`.
- `ArtifactStore(Protocol)`: `upload_file(local_path: Path, remote_key: str) -> str`, `download_file(remote_key: str, local_path: Path) -> Path`, `list_keys(prefix: str = "") -> tuple[str, ...]`.
- `ObservationBuilder(Protocol)`: `obs_dim: int`, `obs_schema: str`, `reset(qpos_arm: np.ndarray, q_cmd_arm: np.ndarray) -> None`, `build(step: ObsBuildInput) -> np.ndarray`.
- `LoweringStrategy(Protocol)`: `lower(ctx: Any, place_plan: PlacePlan, *, target_pose_world: Pose, support_z_world_m: float, context: TrackingContext) -> str`.
- `ObjectAssociator(Protocol)`: `associate(prior: Mapping[str, TrackedObject], detections: tuple[DetectedObject, ...]) -> AssociationOutcome`.
- Update `MotionPlanner.apply_gravity_ff(self, q_ref: np.ndarray, *, scale: float = 1.0) -> np.ndarray`.
- Update `SegmentTracker`:
  - `reset(self, qpos: np.ndarray, q_cmd: np.ndarray) -> None` (resets internal policy state if a policy was injected at construction).
  - `compute_step(self, *, state: RobotState, q_ref: np.ndarray, phase: str, phase_progress: float, is_grasped: bool, context: TrackingContext | None = None) -> TrackingCommand` (policy is injected into the tracker at construction time; keep optional `policy: ResidualPolicy | None = None` override only for backward compatibility with existing unit tests).
- Add `reset_timing(self) -> None` on `SafetyChecker` (implemented by `SafetyMonitor` to reset `_consecutive_overruns = 0` cleanly after stationary perception/VLM pauses).

#### D. Architecture Boundary Enforcement (`tests/test_architecture_boundaries.py`)
- Extend `FORBIDDEN_CORE_THIRD_PARTY`:
  ```python
  FORBIDDEN_CORE_THIRD_PARTY: frozenset[str] = frozenset(
      {"mujoco", "cv2", "torch", "stable_baselines3", "lerobot", "gymnasium", "scipy", "ultralytics", "google", "PIL"}
  )
  ```
- Register Layer-2 packages in `ALLOWED_LAYER_IMPORTS`:
  - `"agents": frozenset({"core", "config"})`
  - `"cloud": frozenset({"core", "config"})`
  - Add `"agents"` and `"cloud"` to `"app"`'s allow-list.

---

### 3.2 Cluster 1 — `PlaceSkill` / `PickSkill` Parity, `X_site` Geometry & Shared `ObservationBuilder`

#### A. Composed Layer-0 Configs (`src/rbe_501_so101/core/config.py`, `src/rbe_501_so101/planning/config.py`)
Avoid growing config duplication by introducing a small frozen Layer-0 sub-config embedded in both `SkillConfig` and `PhysicalPickPlaceConfig`:
- `FeedforwardAndGraspConfig(frozen=True)`:
  - `downward_gravity_ff_scale: float = 1.0` (validated in `[0.0, 1.0]`, applied during `descend`, `close`, `lower_approach`, `lower_guarded`, `lower`; smooth ramp over `ff_blend_steps: int = 3` ticks when changing scale between phases).
  - `held_jaw_offset_m: float = 0.0` (validated in `[-0.006, 0.006]`; physical closed-jaw sweep along **`+X_site`** relative to `pick_pinch_point_b`, passed into Phase 0A's `GripperFrameSpec` so `PlacePlan` and `SafetyMonitor._held_object_obb()` share the exact same held cube frame).
  - `release_timeout_max_z_err_m: float = 0.006` (maximum allowed height above `rest_z` to still permit jaw release on `LoweringStatus.TIMEOUT`; above this band, keep cube gripped and raise `RecoverableSkillFailure`).
  - `jaw_open_verify_tol_rad: float = 0.08` (pre-retreat verification that measured `gripper_qpos` is within tolerance of `open_rad` before lifting vertically).

#### B. Downward Gravity-FF & Pick-vs-Held `X_site` Geometry (`planning/planner.py`, `control/residual_tracker.py`)
- `PhysicalTrajectoryPlanner.apply_gravity_ff(self, q_ref: np.ndarray, *, scale: float = 1.0) -> np.ndarray`: scales gravity torque by `float(scale)` before `compensate(...)` (`scale == 1.0` is bit-for-bit identical to today).
- `PhysicalTrajectoryPlanner` uses Phase 0A's `RobotGeometry.gripper`:
  - `plan_pick` solves open-jaw approach using `pick_pinch_point_b(side_m)`.
  - `plan_place` / `plan_transfer` solves carried/placement targets using `held_pinch_point_b(side_m)` (identical to `pick_pinch_point_b` when `held_jaw_offset_m == 0.0`).
  - Logs `wrist_roll_branch_deg` and `held_jaw_offset_mm` in transition metrics.
- `PickSkill._close_and_confirm()` applies `downward_gravity_ff_scale` (matching the end of `descend`) so the arm does not jump ~10 mm upward at the instant the jaws close, and calls `ctx.tracker.reset(state.qpos, state.q_cmd)` **after `_settle()`** (at `q_hover`, right before `descend`), matching `SO101StackRealEnv.reset()`.

#### C. Shared `ObservationBuilder` & `ResidualSegmentTracker` (`control/obs_builders.py`, `control/residual_tracker.py`, `tasks/stacking/env.py`)
- Create `src/rbe_501_so101/control/obs_builders.py` implementing Layer-0 `ObservationBuilder`:
  - `PickPlaceObsBuilder(history_len=6)` (`139D`, `real_pick_place_v1`)
  - `StackingObsBuilder(history_len=6, max_stack_level=1)` (`141D`, `stack_v1`): wraps `PickPlaceObsBuilder` and appends `[target_level / max(max_stack_level, 1), (pinch_z_actual - support_top_z_m) / 0.10]`, recomputed dynamically on every 30 Hz tick from `ObsBuildInput.context.support_top_z_m`.
  - Factory `build_obs_builder(meta: PolicyMetadata) -> ObservationBuilder`.
- Update **both** `SO101StackRealEnv` and `ResidualSegmentTracker` to use `ObservationBuilder` directly—eliminating duplicated `141D` math.
- Inject `policy: ResidualPolicy | None = None` into `ResidualSegmentTracker.__init__()` (keeping an optional per-call override for backward-compatible tests) and apply `downward_ff_scale` on downward phases.

#### D. `PlaceSkill` Parity & Safe-Release Semantics (`tasks/skills/place.py`, `control/lowering_strategies.py`)
Refactor `PlaceSkill` cleanly using an injected `LoweringStrategy`:
1. **`GuardedLoweringStrategy`** (`control/lowering_strategies.py` or `tasks/skills/lowering.py`):
   - Tracks `place_plan.lower_approach`, then runs guarded descent passing `z_eff_cmd_m = float(ctx.planner.pinch_forward(q_eff)[2])` (computed with `downward_gravity_ff_scale`) into `GuardedLoweringController.step()`.
   - Re-solves IK only when `abs(z_cmd - last_solved_z) > 1e-9`.
   - Stops immediately upon `LoweringStatus.RELAXING`, `LoweringStatus.READY_TO_RELEASE`, or `LoweringStatus.TIMEOUT`.
   - On `LoweringStatus.TIMEOUT` (or `lower_max_steps`), checks `z_actual - rest_z <= release_timeout_max_z_err_m`; if the arm is stalled above that safe band, raises `RecoverableSkillFailure("guarded_lower_timeout_above_surface")` **without opening the jaw**.
2. **`TrajectoryLoweringStrategy`**:
   - Tracks `place_plan.lower_full` through `ctx.track_segment(..., context=TrackingContext(support_top_z_m=support_z_world_m, target_level=target_level))` so `z_above_support_m` updates at 30 Hz.
3. **Shared `_zero_stress_relax(ctx, reason)` and safe `_open_jaw(ctx)` in `PlaceSkill.run()`:**
   - Execution order inside `try:`:
     1. `trigger_reason = ctx.lowering_strategy.lower(...)`
     2. `self._zero_stress_relax(ctx, reason=trigger_reason)` — runs `ctx.config.relax_steps` of `q_cmd <- q_actual` unconditionally for **every** lowering strategy.
     3. `self._open_jaw(ctx)` — opens jaw, then **verifies** `abs(state.gripper_qpos - ctx.config.open_rad) <= jaw_open_verify_tol_rad` (raising `RecoverableSkillFailure` if the jaw failed to open before vertical retreat).
     4. **Only now** (`released = True`), updates `ctx.world = ctx.world.mark_placed(object_id, placed_fp, support_id=support_id)`.
     5. Tracks `place_plan.retreat`.
   - Inside `finally:`: **only** calls `ctx.sync_collision_scene()` (restoring support-obstacle collision checks without falsely marking an unreleased cube as `STACKED`).

---

### 3.3 Cluster 2 — `WORLD`-Only `WorldModel`, `ObjectAssociator`, Burst Hardening & Live Capture

#### A. Pure-NumPy Exact 3D Assignment & `Hungarian3DAssociator` (`src/rbe_501_so101/core/matching.py`)
- `AssignmentResult(frozen=True, slots=True)`: `matched`, `unmatched_prior`, `unmatched_det`, `total_cost_m`.
- `match_positions_3d(prior_xyz: np.ndarray, det_xyz: np.ndarray, *, max_distance_m: float) -> AssignmentResult`:
  - Pure NumPy + `itertools.permutations` (exact minimum-cost maximum-cardinality bipartite matching for `max(M, K) <= 8`, deterministic lexicographic tie-breaking).
- `Hungarian3DAssociator`: default Layer-0 `ObjectAssociator` matching anonymous/identical detections against non-held `WorldModel` objects in `FrameId.WORLD`—**raising `ValueError` if any input `FramePose.frame` is not `FrameId.WORLD`**.

#### B. `WORLD`-Only `WorldModel` & `TrackedObject` (`src/rbe_501_so101/core/types.py`)
1. **Extend `TrackedObject` (backward-compatible defaults):**
   - `is_visible: bool = True`
   - `last_observed_s: float | None = None`
   - `extents_m: tuple[float, float, float] | None = None`
2. **Fix `WorldModel.to_collision_scene()`:**
   - Remove `if obj.status is ObjectStatus.OCCLUDED: continue`.
   - Include every non-`IN_HAND` object at its last-known `WORLD` pose (using `resolved_extents_m / 2` and relying on `SafetyMonitor.obstacle_clearance_m`—no double-counted box inflation).
3. **Canonical `WORLD`-frame `WorldModel.with_observation(obs, *, converter: FrameConverter | None = None, associator: ObjectAssociator | None = None)`:**
   - Convert every incoming `DetectedObject.pose` to `FrameId.WORLD` via `converter.to_world(...)` when `pose.frame is not FrameId.WORLD` (raising `ValueError` if a non-`WORLD` pose arrives without a `converter`!).
   - Keep `SceneObservation` strictly raw camera output.
   - Delegate anonymous detection matching to `associator` (default: `Hungarian3DAssociator(max_distance_m=0.045)`).
   - Matched objects: update `pose` (in `WORLD`), `stack_level`, `confidence`, `source`, `is_visible=True`, `last_observed_s=obs.timestamp_s`, and `status` (`STACKED` if `stack_level > 0` else `ON_TABLE`, clearing `support_id` if a stacked cube dropped to level 0).
   - Unmatched non-held prior objects: retain last-known `pose`, `status`, `support_id`, `stack_level`, and set `is_visible=False` (keeping `last_observed_s` unchanged).
   - Unmatched new detections: if exactly one stationary non-held object simultaneously vanished (catching a nudge >45 mm), bind to that ID; otherwise register under its reported `object_id` with `is_visible=True`.

#### C. `ObserveSkill` & `StackingTask` Reading `ctx.world` Everywhere (`tasks/skills/observe.py`, `tasks/stacking/task.py`)
1. **`ObserveSkill.run()`:**
   - Calls `ctx.observer.capture(...)`, calls `ctx.safety.reset_timing()` (preventing false control-loop overrun aborts after stationary perception), merges `ctx.world = ctx.world.with_observation(obs, converter=ctx.converter, associator=ctx.associator)`, and syncs `CollisionScene`.
   - Validates `required_visible_objects` (must have `is_visible is True`) and `required_objects` (must exist in `ctx.world`, visible unless in `allow_occluded_objects`).
   - Logs per-object `is_visible`, `last_observed_s`, `has_image`, and optional saved artifact path in `ctx.observations`.
2. **`StackingTask` (`_stack_one_level` AND `_verify_level_stability`):**
   - `_stack_one_level()` reads `support_obj = ctx.world.get(support_id)` and `top_obj = ctx.world.get(top_id)` instead of raw `obs.object(...)`—requiring `top_id` (the pickup target) to be freshly visible while permitting `support_id` to come from `WorldModel` memory if partially occluded.
   - `_verify_level_stability()` reads `ctx.world`, requires `top_id` freshly visible (`required_visible_objects=(top_id,)`), permits `allow_occluded_objects={support_id}`, and only runs the base-shift abort check when `base_tracked.is_visible is True` (logging `base_shift_measured: bool` + `base_shift_mm: float | None`).

#### D. Burst-Only `StationaryObservationCapturer` & `UsbObservationSource` (`perception/stationary_capture.py`)
1. **Within-burst aggregation only in `StationaryObservationCapturer`:**
   - Add `close()` delegating to `self._source.close()`.
   - Add `min_frame_quorum` (`default=ceil(num_frames / 2)`) and `burst_match_max_dist_m: float = 0.020` to `StationaryCaptureConfig`.
   - Cluster frames within the burst using `match_positions_3d(..., max_distance_m=burst_match_max_dist_m)`, reject tracks below quorum (eliminates 1-frame glare ghosts), apply per-track pure-source selection (mirroring `_select_pure_cube_frames`), and attach `image=frames[-1].image`. Across-time ID association stays cleanly in `ObjectAssociator` / `WorldModel`—not duplicated here.
2. **Live `UsbObservationSource` with V4L2 Readback & Per-Observation Artifact Saving:**
   - Extract `_UsbCameraSession` shared with `UsbEstimateSource` (preserving all legacy `pick_place` scripts and monkeypatch tests).
   - Add `read_camera_settings() -> dict[str, float | int | str]` reading back actual V4L2 `focus`, `auto_focus`, `exposure`, `auto_exposure`, `wb_temperature`, `fps`, and resolution after warmup (logged into `trial.json` provenance; logs warning if locked manual controls did not stick).
   - Call `PlanarLocalizer(..., require_destination=require_destination).observe_frame(...)` and attach `SceneImage`.
   - Save timestamped per-observation raw RGB PNG + annotated overlay JPEG + observation JSON under `artifacts_dir / f"obs_{idx:03d}_*"` (when configured) so every live capture can be replayed offline.

---

### 3.4 Open-Ended 3-Axis Registries, Schema-Driven Policy Loading, 3-Blue Sim & CLI

#### A. Open-Ended Layer-4 Registries (`src/rbe_501_so101/app/registries.py`)
Mirror `TaskRegistry` across all three experiment axes (string-keyed plugins, zero Layer-0 enum churn):
- **`ControllerRegistry`:**
  - `"classical"`: `ResidualSegmentTracker(policy=None, obs_builder=..., downward_ff_scale=...)` + `GuardedLoweringStrategy`. Fails fast if `--policy` is passed with `--controller classical`.
  - `"residual_sac"`: requires `--policy`, validates full `PolicyMetadata` contract (`obs_schema`, `obs_dim`, `history_len`, `max_stack_level`, `downward_ff_scale`), loads `VecNormalize` stats via a lightweight dummy Gymnasium env factory when present, instantiates the shared `ObservationBuilder`, injects `ResidualPolicy` into `ResidualSegmentTracker`, and wires `TrajectoryLoweringStrategy` (with an optional `--lowering guarded` override to support the Phase 3 *"RL transport + guarded lowering"* ablation cleanly!).
- **`PerceptionRegistry`:** registers `"apriltag"`, `"cv"`, `"hybrid"` now; clean `NotImplementedError` plugin stubs for `"yolo_seg"` (Phase 2) and `"gemini_er"` (Phase 4).
- **`PlannerRegistry`:** registers `"fsm"` now; clean `NotImplementedError` plugin stub for `"gemini_er"` (Phase 4).

#### B. 3-Identical-Blue-Cube `--sim` Scene Layout (`app/wiring.py`)
- Update `_default_sim_scene_layout("stacking", env_cfg)` to spawn **three identical blue 25.4 mm cubes** (`rgba=(0.15, 0.35, 0.85, 1.0)`), keeping `pick_place` unchanged.

#### C. 3-Axis CLI & Provenance Telemetry (`scripts/runs/run_task.py`, `app/wiring.py`)
- Add `--perception`, `--planner`, `--controller`, `--lowering` (`auto | guarded | trajectory`), `--goal`, and `--downward-ff-scale` flags (auto-inferring `--controller residual_sac` when `--policy` is passed without `--controller`, preserving backward compatibility).
- Reject `--goal` with `--planner fsm` (exit code 2).
- Record `"axes"`, `"config_overrides"` (diff from frozen defaults), `"stage_latencies_ms"` (`capture_ms`, `plan_ms`, `control_p99_ms`), `"camera_settings_readback"`, and `"motor_settings_readback"` in `TaskTrialResult.metrics` / `calibration_provenance`.

---

### 3.5 TDD Execution Order & Verification Gates

Implement in four tight TDD vertical slices (on top of merged Phase 0A):

| Slice | New / Updated Tests (Write First) | Modules Implemented |
| :---: | :--- | :--- |
| **0B-1: Layer-0 Contracts, DI Protocols & Boundaries** | `tests/test_phase0b_core_contracts.py`, update `tests/test_architecture_boundaries.py`, `tests/test_protocol_conformance.py` | `core/enums.py`, `core/types.py`, `core/protocols.py`, `core/matching.py`, `core/config.py`, `safety/monitor.py` (`reset_timing`) |
| **0B-2: `PlaceSkill`/`PickSkill` Parity & Shared `ObservationBuilder`** | `tests/test_phase0b_place_and_rl_parity.py` (verifies `z_eff_cmd_m`, shared `_zero_stress_relax`, `mark_placed` skipped on mid-place failure, `TIMEOUT` height guard, pre-retreat jaw-open check, `X_site` pick-vs-held geometry against Phase 0A `RobotGeometry`, smooth downward-FF continuity across `descend`→`close`, `139D`/`141D` shared `ObservationBuilder` bit-for-bit parity with `SO101StackRealEnv`, post-`_settle()` tracker reset) | `planning/config.py`, `planning/planner.py`, `control/obs_builders.py`, `control/residual_tracker.py`, `control/lowering_strategies.py`, `tasks/skills/place.py`, `tasks/skills/pick.py`, `tasks/skills/context.py`, `tasks/stacking/env.py` |
| **0B-3: `WORLD`-Only `WorldModel`, `ObjectAssociator` & Multi-Object Live Capture** | `tests/test_phase0b_world_and_capture.py` (verifies non-`WORLD` rejection without converter, live `ROBOT_MOUNT`→`WORLD` post-place matching, `OCCLUDED`/`is_visible=False` stays in `CollisionScene` with single `SafetyMonitor` margin, burst quorum + pure-source filter, `ObjectAssociator` ID preservation under permutation/nudges, `StackingTask` reading `ctx.world` in both `_stack_one_level` and `_verify_level_stability`, `UsbObservationSource` without tag `7` + V4L2 readback + per-observe artifact saving + clean `close()`) | `core/types.py`, `core/matching.py`, `perception/stationary_capture.py`, `tasks/skills/observe.py`, `tasks/stacking/task.py` |
| **0B-4: 3-Axis Registries, Schema-Driven Policy, 3-Blue Sim & CLI** | `tests/test_phase0b_wiring_and_cli.py`, update `tests/test_live_task_runner_wiring.py` (verifies `139D` & `141D` checkpoint contract + `VecNormalize`, RL transport + guarded lowering combo, 3 identical blue cubes in `--sim`, `PerceptionRegistry`/`PlannerRegistry`/`ControllerRegistry`, CLI flags & fail-fast stubs, `--task stacking --live` wiring) | `app/registries.py`, `app/wiring.py`, `rl/policy_repo.py`, `scripts/runs/run_task.py` |

#### Final Phase 0B Verification Gates (All Must Pass)
1. **Unit, physics-invariant (Phase 0A), integration & architecture suites:**
   ```bash
   uv run pytest
   ```
2. **Static typing & complexity gates:**
   ```bash
   uv run pyright
   uv run ruff check src tests scripts
   uv run complexipy src/rbe_501_so101
   ```
3. **Closed-loop physics SIL smoke test (3 identical blue cubes):**
   ```bash
   uv run python scripts/runs/run_task.py --task stacking --rung c --sim --controller classical
   uv run python scripts/runs/run_task.py --task pick_place --rung c --sim --controller classical
   ```
4. **Live hardware Rung A validation (supervised, when hardware is connected):**
   ```bash
   uv run python scripts/runs/run_task.py --task stacking --rung a --live --perception hybrid --controller classical
   ```
   Confirms live multi-object observation captures without destination tag `7`, logs V4L2/servo readback provenance, saves per-observe replay artifacts, releases the USB camera cleanly on exit, and records findings under `reports/findings/`.

---

## 4. Alternatives Considered

### 4.1 3D Assignment: Pure-NumPy Exact Enumeration vs. `scipy.optimize.linear_sum_assignment`
- **Alternative:** Call `scipy.optimize.linear_sum_assignment`.
- **Why rejected:** `scipy` is not a project dependency and would violate Layer-0 purity (`core/` is Python stdlib + NumPy only). For `N <= 8` tabletop objects (`3! = 6` for 3 cubes), exact pure-NumPy enumeration runs in microseconds, handles variable cardinalities (`M != K`) and distance gates natively, and sits behind the injectable `ObjectAssociator` protocol if a future task needs Jonker-Volgenant or Kalman/appearance tracking.

### 4.2 Occluded Cube Representation & Margin Discipline
- **Alternative:** Inject carried-forward poses into `SceneObservation`, or add an extra `+3 mm` occluded-box inflation inside `WorldModel.to_collision_scene()`.
- **Why rejected:** Mixing memory into `SceneObservation` produces tautological `0.0 mm` base-shift checks and hides staleness from Phase 4's VLM; inflating boxes inside `WorldModel` double-counts `SafetyMonitor.obstacle_clearance_m` (violating our single-margin guardrail). Keeping `SceneObservation` strictly raw, storing `(is_visible, last_observed_s)` in `WORLD`-frame `WorldModel`, and letting `SafetyMonitor` own obstacle clearance keeps behavior transparent and debuggable.

### 4.3 Pick-vs-Held Gripper Geometry vs. Speculative Post-Open Lateral Nudge
- **Alternative:** Share one `pinch_point_b` across pick and place (with a `Y`-axis offset) and add a speculative `~1 mm` post-open lateral nudge before vertical retreat.
- **Why rejected:** On the SO-101 (`models/so101/so101.xml`), the jaw closes along **`X_site`** (`rotation[:, 0]`), not `Y_site`. Modeling the true physical distinction between open-jaw `pick_pinch_point_b` and closed-jaw `held_pinch_point_b` along `X_site` (anchored to Phase 0A's MJCF `RobotGeometry`) solves the root geometry cleanly without adding an unmeasured lateral-nudge motion segment. A lateral release escape along `+X_site` will only be added later if live Level-2 video empirically shows fixed-jaw drag.

### 4.4 Shared `ObservationBuilder` & `LoweringStrategy` Injection vs. `if policy is not None:` Branching
- **Alternative:** Keep `if policy is not None:` inside `PlaceSkill` and duplicate `141D` observation construction inside `ResidualSegmentTracker`.
- **Why rejected:** Branching on `policy` inside skills prevents hybrid ablations (*RL transport + guarded lowering*) and couples Layer-3 skills to Residual SAC rather than generic System-1 controllers (RBE 502 adaptive/admittance, SmolVLA). Duplicating `141D` observation math already caused a silent `max_stack_level` mismatch (`1` vs. `2`). Injecting `ObservationBuilder` and `LoweringStrategy` eliminates both classes of bugs by construction.

### 4.5 Live `pick_place` Compatibility: Coexist `UsbObservationSource` with `UsbEstimateSource`
- **Alternative:** Delete `UsbEstimateSource` and migrate all legacy pick-and-place scripts immediately.
- **Why rejected:** Preserving existing RBE 501 pick-and-place scripts and monkeypatch tests while sharing `_UsbCameraSession` keeps churn zero while unlocking multi-object live capture for `stacking`.
