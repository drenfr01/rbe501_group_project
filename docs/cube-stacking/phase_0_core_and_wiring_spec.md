# Phase 0B Implementation Plan: Core Contracts, `PlaceSkill` Parity, `WORLD`-Only `WorldModel` & 3-Axis DI Wiring

> **Parent Roadmap:** [phased_implementation_plan.md](phased_implementation_plan.md)
> **Prerequisite:** [phase_0a_geometry_and_guardrails_spec.md](phase_0a_geometry_and_guardrails_spec.md) *(MJCF `RobotGeometry` single source of truth & MuJoCo physical-invariant safety net must be merged first.)*
> **Status:** Implementation-ready technical specification (TDD-first, no new ML or cloud dependencies).
> **Scope Boundary:** Built on Phase 0A's verified geometry and physics invariants, Phase 0B closes foundational safety, perception-state, control/RL-parity, and clean dependency-injection gaps before Phase 1 (YOLO-seg dataset/training), Phase 3 (3-cube RL), and Phase 4 (Vertex AI Gemini Robotics-ER 2). Existing `--task pick_place` behavior remains strictly backward-compatible.

---

## 1. Current Issues

Before adding learned perception, 3-cube RL, or a VLM planner, six concrete problems in the current codebase either break live multi-cube stacking or create hidden safety, parity, and extensibility defects:

1. **Live camera wiring is locked to a single cube, requires a destination tag, and lacks pre-flight health, drift checks, and replay provenance.**
   Running live hardware tasks currently routes through `UsbEstimateSource` and `StationarySceneCapturer`, which always emit a single `cube_0`, fail if destination AprilTag `7` is absent, overwrite a single debug JPEG per run (making failed Level-2 stacks impossible to replay offline), and do not enforce pre-flight hardware readiness (motor bus, voltage, STS3215 registers, V4L2 lock verification) or per-observation camera-bump drift detection.
2. **Multi-frame observation bursts can mix detectors, accept 1-frame ghosts, swap identical cube IDs, and clip 3-cube stacks in ROI crops.**
   `StationaryObservationCapturer` does not filter frames to a single detector source, does not require a majority frame quorum (a single glare false positive passes with `0.0 mm` spread), and groups detections strictly by string `object_id`. In addition, `project_workspace_mask()` sweeps `Z` to only `1 * cube_side_m` (clipping Level-2 cubes off the top of oblique ROI crops) and `SimSceneObserver` hardcodes an invalid identity-rotation camera pose.
3. **Mixed coordinate frames break post-place matching AND perception support priors, hidden cubes vanish from collision safety, and shadow state machines drift out of sync.**
   - `PlanarLocalizer.observe_frame()` and `SimSceneObserver` emit poses in `FrameId.ROBOT_MOUNT` while `PlaceSkill` writes `WORLD` (~518 mm apart); converting only on `WorldModel` ingestion would still break `object_localizer.py::_candidate_stack_levels()` by ~200 mm when `prior=ctx.world` (`WORLD`) flows back into perception.
   - `WorldModel.to_collision_scene()` skips `OCCLUDED` cubes, erasing hidden obstacles from `SafetyMonitor`, and `CollisionScene` is synced manually instead of via one `WorldModel` commit gateway.
   - `TrackedObject` does not separate visibility (`is_visible`, `last_observed_s`) from physical existence, `ctx.is_parked` is cached as a mutable boolean instead of derived from joint angles, and `StackingTask` reads raw `SceneObservation` in both `_stack_one_level()` and `_verify_level_stability()`.
4. **`PlaceSkill`, `PickSkill`, recovery paths, loop timing, and RL control have lowering, release, safety, and train–deploy parity bugs.**
   - **Missing gravity-FF touchdown compensation & duplicate relax state machines:** `PlaceSkill._guarded_lower()` omits `z_eff_cmd_m` when calling `GuardedLoweringController.step()`, `GuardedLoweringController` owns a shadow `RELAXING` countdown separate from `PlaceSkill`, and RL `lower_full` skips `relax_steps`.
   - **Unsafe failure/timeout & `_safe_park()` mid-air drop:** `PlaceSkill.run()` calls `mark_placed()` inside `finally:` (falsely marking an aborted/still-held cube as `STACKED`), unconditionally opens the jaw on `LoweringStatus.TIMEOUT`, retreats without verifying the jaw encoder reached `open_rad`, and per-task `_safe_park()` ramps `open_rad` while sweeping to park — dropping a still-held cube mid-air and leaving `WorldModel.held_object_id` stale!
   - **Open-jaw vs. held-jaw continuity & downward-FF parity:** Closing a 1-DOF moving jaw sweeps the cube toward the fixed jaw along **`+X_site`** (`rotation[:, 0]`) *during jaw closure (before `lift`)* — so `hover`/`descend`/`retreat` use `pick_pinch_point_b` (`held=False`) while `lift`/`carry`/`lower` must use `held_pinch_point_b` (`held=True`) to avoid a joint discontinuity at `lift → carry`. `apply_gravity_ff()` also lacks a smooth `downward_gravity_ff_scale` blend ramp shared with `SO101StackRealEnv`.
   - **Fragmented control-loop clock isolation:** Calling `SafetyMonitor.reset_timing()` alone does not reset `LeRobotSo101Backend._deadline` or `_prev_q`, causing multi-second fake overruns and velocity spikes right after `Observe` or VLM pauses.
   - **RL observation, `VecNormalize`, & reset drift:** `SO101StackRealEnv` manually appends `141D` (`stack_v1`) features outside `ResidualSegmentTracker`, `PickSkill` resets `tracker` *before* `hover`/`_settle()` instead of *at* hover before `descend`, and `app/wiring.py` hardcodes `obs_schema="real_pick_place_v1"` / `obs_dim=139` while `TaskPolicyRepository.load_policy()` silently skips `vecnormalize.pkl` when `dummy_env_factory is None`.
5. **System-1 skills, observation builders, and 3-axis backends are tightly coupled to Residual SAC and hardcoded enums.**
   - `PlaceSkill` branches on `if policy is not None:` (blocking ablations like *"RL transport + guarded lowering"* or future RBE 502 / SmolVLA controllers), `SegmentTracker.compute_step()` takes `policy` directly per tick, and `app/wiring.py` lacks open-ended registries across Perception, Planner, and Controller axes.
   - The `--sim` stacking scene spawns red/green/blue cubes rather than 3 identical blue cubes.
6. **Layer-0 contracts and AST boundaries are not ready for Phase 1–5 adapters.**
   `core/` lacks pure Python/NumPy contracts for `SceneImage`, `ObjectMask`, `ObjectMaskDetector`, `EmbodiedPlanner`, `ToolSpec` / `SymbolicToolCall`, `ArtifactStore`, `ObservationBuilder`, `LoweringStrategy`, `ObjectAssociator`, `extents_m`, and `SafetyChecker.reset_timing()`. `tests/test_architecture_boundaries.py` does not yet allow Layer-2 `agents/` and `cloud/` or forbid `scipy`/`ultralytics`/`google`/`PIL` in `core/`.

---

## 2. Proposed Fixes

Following Section 7 of [phased_implementation_plan.md](phased_implementation_plan.md) (*Production Robotics Guardrails*), every fix below addresses a proven bug or clean DI boundary—**explicitly avoiding speculative band-aid tweaks** (no double-counted occluded-box inflation, no speculative Y-trim, and no unmeasured post-open lateral nudge):

1. **Establish Layer-0 contracts, typed failure taxonomy, clean DI protocols, and AST boundaries.**
   Add pure Python/NumPy DTOs and protocols in `core/` (`SceneImage`, `RoiTransform`, `ObjectMask`, `ToolSpec`, `SymbolicToolCall`, `PlannerDecision`, `TrackingContext`, `FailureCategory`, `ObjectMaskDetector`, `EmbodiedPlanner`, `ArtifactStore`, `ObservationBuilder`, `LoweringStrategy`, `ObjectAssociator`, `extents_m` on object DTOs, `SafetyChecker.reset_timing()`, and `HardwareCapabilities.reset_control_clock()`). Keep concrete backend names out of Layer-0 enums by using open-ended Layer-4 registries. Lock down `tests/test_architecture_boundaries.py`.
2. **Fix `PlaceSkill`, `PickSkill`, recovery, and RL parity with single state ownership.**
   - Inject `LoweringStrategy` (`GuardedLoweringStrategy` vs. `TrajectoryLoweringStrategy`) into `PlaceSkill` via `ControllerBundle`, eliminating `if policy is not None:` branching and enabling any transport/lowering combination.
   - Make `GuardedLoweringController` a **pure touchdown detector** (removing its duplicate internal `RELAXING` countdown) and compute `z_eff_cmd_m` for the *current* `z_cmd` before stepping the detector; let `PlaceSkill._zero_stress_relax()` be the **single** owner of zero-stress relax across every lowering strategy.
   - Fix `PlaceSkill` & recovery safety semantics: call `ctx.commit_world(ctx.world.mark_placed(...))` **only after `_open_jaw()` verifies the jaw encoder reached `open_rad`**, gate `LoweringStatus.TIMEOUT` release on a safe height band above `rest_z`, and replace per-task `_safe_park()` with one shared **`RecoveryManager`** that checks the gripper encoder (`grasp_guard`) and `ctx.world.held_object_id` — parking with jaws **closed (`grasp_rad`)** whenever a cube is still held (never opening mid-air during an arm sweep).
   - Parameterize `pinch_forward(q, *, held: bool = False)` and `solve_cartesian_q(..., held: bool = False)` from Phase 0A's `RobotGeometry.gripper` (`X_site` axis, `held_jaw_offset_m` default `0.0`): use `held=False` for `hover`/`descend`/`retreat` and `held=True` for `lift`/`carry`/`lower` (seeding `lift` from `pinch_forward(descend[-1], held=True)` for exact joint continuity) and identically in `SafetyMonitor._held_object_obb()`.
   - Share small pure step helpers (`blend_downward_ff_scale`, relax step) and **one `ObservationBuilder` implementation** (`139D` `PickPlaceObsBuilder` / `141D` `StackingObsBuilder`) across both Gym envs and live runners, parameterized from an immutable `PolicyMetadata` contract that **fails closed** whenever `vecnormalize*.pkl` exists on disk and cannot be loaded. Move `ctx.tracker.reset()` in `PickSkill` to right after `_settle()`.
3. **Enforce true `WORLD`-everywhere perception & single-writer `WorldModel` state.**
   - Convert `mount_from_camera → world_from_camera = world_from_mount @ mount_from_camera` once right after `anchor_camera()` at the top of `PlanarLocalizer.observe_frame()` (keeping legacy single-cube `estimate_frame()` untouched), and have `SimSceneObserver` emit `FrameId.WORLD` directly using real calibrated extrinsics from `physical_setup.json`. Thus `MultiObjectLocalizationContext`, `SceneObservation`, `WorldModel`, planners, and `SafetyMonitor` **all speak `FrameId.WORLD` exclusively** — failing fast (`ValueError`) on any non-`WORLD` pose.
   - Route every `WorldModel` update through one gateway `ctx.commit_world(...)` that automatically syncs `CollisionScene` (keeping `OCCLUDED` / `is_visible=False` stationary cubes in `CollisionScene` with single `SafetyMonitor.obstacle_clearance_m` padding), and replace mutable `ctx.is_parked: bool` with a derived check against `state.qpos` and `ctx.config.observation_deg`.
   - Keep `SceneObservation` strictly raw camera output; record `is_visible` and `last_observed_s` on `TrackedObject`; update **both** `StackingTask._stack_one_level()` and `_verify_level_stability()` to read `ctx.world`.
   - Make `project_workspace_mask()` height-aware (`max_stack_height`, avoiding Level-2 ROI clipping) with a typed `RoiTransform` helper; keep within-burst consensus (pure-source filter, quorum `>= ceil(N/2)`, pure-NumPy 3D matching) in `StationaryObservationCapturer` and across-time matching in injectable `ObjectAssociator`.
4. **Wire live multi-object USB capture with pre-flight health checks, drift watchdog, shadow mode, and replay artifacts.**
   - Implement `UsbObservationSource` backed by `PlanarLocalizer.observe_frame(require_destination=False)` + `MultiObjectLocalizer` + shared `_UsbCameraSession`, with clean `close()` handling.
   - Add an automated **pre-flight hardware health check** (verifying all 6 servos respond, voltage `> min_voltage_v`, STS3215 registers match calibration, and V4L2 focus/exposure actually stuck — failing fast rather than warning passively; skippable only via `--skip-preflight`) and a **per-`Observe` camera extrinsics-drift watchdog** (aborting with `FailureCategory.CALIBRATION_DRIFT` if solved `world_from_camera` shifts `> 2 mm` or `> 0.5°` from baseline).
   - Call `ctx.resume_control_clock()` (`backend.reset_control_clock()` + `anomaly.reset_continuity()`) after every stationary `Observe` burst so loop deadlines and `qvel` stay clean across pauses.
   - Save timestamped per-observation raw RGB PNG + annotated overlay JPEG + `WorldModel`/observation JSON under `artifacts_dir / f"obs_{idx:03d}_*"` for deterministic offline replay, and expose `--dry-run` (shadow mode: live camera + perception + planning + 3D sanity overlay + `SafetyMonitor` without opening the motor bus).
   - *Scope note:* Because existing HSV `MultiColorCubeLocalizer` extracts a single contour per color spec, Phase 0B live Rung A validates multi-object capture with desk anchors + distinct top tags (or non-overlapping tabletop cubes), deferring tagless touching/stacked identical blue-cube segmentation to Phase 2 (`YOLO-seg`).
5. **Add open-ended 3-axis registries, fail-closed policy loading, 3-blue-cube `--sim`, fault-injection tests, and CLI flags.**
   - Add `PerceptionRegistry`, `PlannerRegistry`, and `ControllerRegistry` in `app/` (mirroring `TaskRegistry`) using string keys.
   - Inject `ResidualPolicy` inside `ResidualSegmentTracker` at construction time so skills never pass `policy` per tick.
   - Make policy loading read the full contract from `run_config.json` (loading `VecNormalize` stats via a dummy env factory and failing closed if present but unloadable), switch `--sim` stacking to **3 identical blue 25.4 mm cubes**, add a `--sim` **fault-injection test suite**, and add `--perception`, `--planner`, `--controller`, `--lowering`, `--goal`, `--downward-ff-scale`, `--dry-run`, and `--skip-preflight` to `scripts/runs/run_task.py` (logging `axes`, `failure_category`, stage latencies, and non-default config overrides in `trial.json`).

---

## 3. Implementation Details

All changes follow `AGENTS.md`: frozen dataclasses / `StrEnum`s, Python 3.12+ syntax, functions `<25` lines, `ruff` McCabe complexity `<= 10`, `complexipy <= 10`, `pyright` standard mode, zero magic numbers, and strict TDD.

### 3.1 Layer-0 Domain Contracts, DI Protocols & Architecture Boundaries

#### A. Enums (`src/rbe_501_so101/core/enums.py`)
Keep Layer-0 enums focused on domain concepts (not an exhaustive list of third-party backends):
- Extend `LocalizationSource` with `YOLO_SEG = "yolo_seg"` and `GEMINI_ER = "gemini_er"` (provenance labels).
- Add `FailureCategory(StrEnum)`: `NONE`, `CALIBRATION_DRIFT`, `HARDWARE_PREFLIGHT`, `PERCEPTION_MISS`, `OOD_SILHOUETTE`, `HEIGHT_MISCLASS`, `ID_SWAP`, `IK_UNREACHABLE`, `GRASP_MISS`, `CARRY_SLIP`, `LOWER_TIMEOUT_HIGH`, `JAW_OPEN_FAILED`, `TOWER_TOPPLE`, `SAFETY_ABORT`, `VLM_INVALID_TOOL`, `VLM_API_ERROR` (carried on `RecoverableSkillFailure` and `TaskTrialResult.failure_category` for deterministic paper-table aggregation).
- Keep registry keys (`perception`, `planner`, `controller`) as validated strings owned by Layer-4 registries (`PerceptionRegistry`, `PlannerRegistry`, `ControllerRegistry`) so new experiments (`sam3`, `smolvla`, `admittance`, `dob`) never require editing Layer 0.

#### B. Pure Domain DTOs (`src/rbe_501_so101/core/types.py`)
Keep every DTO immutable (`frozen=True`, `slots=True` where appropriate) and NumPy-only:
- `SceneImage`:
  - `rgb: np.ndarray` (`(H, W, 3)` `uint8`, read-only via `freeze_array(..., finite=False, dtype=np.uint8)`), `intrinsic: np.ndarray` (`(3, 3)` `float64`), `distortion: np.ndarray` (1D `float64`), `timestamp_s: float`, `camera_id: str = "overhead_c920s"`.
  - Attach optional `image: SceneImage | None = None` to `SceneObservation` (serialized summary logs `has_image`, shape, and optional saved artifact path—never raw pixels).
- `RoiTransform`: `x0: int`, `y0: int`, `width: int`, `height: int`, `full_width: int`, `full_height: int`, with `to_roi(xy)` / `to_full_frame(xy)` / `from_norm_1000(yx)` helpers so YOLO crops, synthetic renders, and Phase 4 Gemini-ER `[y, x]` points can never disagree on pixel coordinates.
- `ObjectMask`: `mask: np.ndarray` (`(H, W)` `bool`), `score: float`, `label: str = "cube"`, `bbox_xyxy: tuple[int, int, int, int] = (0, 0, 0, 0)`.
- `ToolSpec`: declarative tool descriptor (`name: str`, `description: str`, `parameters_schema: Mapping[str, Any]`) so future non-stacking tasks expose new skills without changing `core/`.
- `SymbolicToolCall`: `name: str`, `args: Mapping[str, Any] = field(default_factory=dict)`, `rationale: str = ""`, `call_id: str = ""`.
- `PlannerDecision`: `tool_call: SymbolicToolCall`, `raw_text: str = ""`, `latency_ms: float = 0.0`, `model_id: str = ""`.
- `TrackingContext`: `support_top_z_m: float | None = None`, `target_level: int = 0`, `image: SceneImage | None = None`, `task_extras: Mapping[str, float] = field(default_factory=dict)`.
- `ObsBuildInput`: typed input bundle passed to `ObservationBuilder.build(...)` (`state`, `q_ref`, `g_ff`, `cart_err_m`, `last_residual_rad`, `phase`, `phase_progress`, `is_grasped`, `context: TrackingContext`).
- **Non-cube readiness:** Add optional `extents_m: tuple[float, float, float] | None = None` (with `@property def resolved_extents_m -> tuple[float, float, float]` defaulting to `(side_m, side_m, side_m)`) on `ObjectSpec`, `DetectedObject`, and `TrackedObject`, and use `resolved_extents_m / 2` in `WorldModel.to_collision_scene()`.
- **Immutable checkpoint contract (`PolicyMetadata`):** Extend `PolicyMetadata` with optional backward-compatible fields `max_stack_level: int = 1`, `downward_ff_scale: float = 1.0`, `held_jaw_offset_m: float = 0.0`, `control_dt_s: float = 1.0 / 30.0`, and `vecnormalize_sha256: str | None = None`.

#### C. Layer-0 Protocols (`src/rbe_501_so101/core/protocols.py`)
Add runtime-checkable protocols with zero third-party types:
- `ObjectMaskDetector(Protocol)`: `detect_masks(image: SceneImage, *, roi: RoiTransform | None = None) -> tuple[ObjectMask, ...]`.
- `EmbodiedPlanner(Protocol)`: `next_action(*, goal: str, world: WorldModel, image: SceneImage | None, tools: tuple[ToolSpec, ...], history: tuple[Mapping[str, Any], ...] = ()) -> PlannerDecision`.
- `ArtifactStore(Protocol)`: `upload_file(local_path: Path, remote_key: str) -> str`, `download_file(remote_key: str, local_path: Path) -> Path`, `list_keys(prefix: str = "") -> tuple[str, ...]`.
- `ObservationBuilder(Protocol)`: `obs_dim: int`, `obs_schema: str`, `reset(qpos_arm: np.ndarray, q_cmd_arm: np.ndarray) -> None`, `build(step: ObsBuildInput) -> np.ndarray`.
- `LoweringStrategy(Protocol)`: `lower(ctx: Any, place_plan: PlacePlan, *, target_pose_world: Pose, support_z_world_m: float, context: TrackingContext) -> str`.
- `ObjectAssociator(Protocol)`: `associate(prior: Mapping[str, TrackedObject], detections: tuple[DetectedObject, ...]) -> AssociationOutcome`.
- Update `MotionPlanner`:
  - `pinch_forward(self, q: np.ndarray, *, held: bool = False) -> np.ndarray`
  - `solve_cartesian_q(self, xyz_world: np.ndarray, jaw_axis_world: np.ndarray, q_seed: np.ndarray, gripper_rad: float, *, held: bool = False) -> np.ndarray`
  - `apply_gravity_ff(self, q_ref: np.ndarray, *, scale: float = 1.0) -> np.ndarray`
- Update `SegmentTracker`:
  - `reset(self, qpos: np.ndarray, q_cmd: np.ndarray) -> None` (resets internal policy state if a policy was injected at construction).
  - `compute_step(self, *, state: RobotState, q_ref: np.ndarray, phase: str, phase_progress: float, is_grasped: bool, context: TrackingContext | None = None) -> TrackingCommand` (policy is injected into the tracker at construction time; keep optional `policy: ResidualPolicy | None = None` override only for backward compatibility with existing unit tests).
- Add `reset_timing(self) -> None` on `SafetyChecker` (implemented by `SafetyMonitor`) **and** `reset_control_clock(self) -> None` on `HardwareCapabilities` (implemented by `LeRobotSo101Backend` to atomically reset `_deadline = self._clock.monotonic()`, `_prev_q = None`, and `self._safety.reset_timing()` after stationary `Observe` or VLM pauses).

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

#### B. Downward Gravity-FF & Continuous `held=False / held=True` `X_site` Geometry (`planning/planner.py`, `control/residual_tracker.py`, `control/step_helpers.py`)
- `PhysicalTrajectoryPlanner.apply_gravity_ff(self, q_ref: np.ndarray, *, scale: float = 1.0) -> np.ndarray`: scales gravity torque by `float(scale)` before `compensate(...)` (`scale == 1.0` is bit-for-bit identical to today).
- `PhysicalTrajectoryPlanner` maintains paired lightweight `JawIKSolver` views from Phase 0A's `RobotGeometry.gripper` (sharing one `MjModel`):
  - `held=False` (`pick_pinch_point_b`): used for `hover`, `descend`, and `retreat`.
  - `held=True` (`held_pinch_point_b`): used for `lift`, `carry`, and `lower` (starting `lift` from `self.pinch_forward(descend_seg.waypoints_q[-1], held=True)` so `descend → close → lift → carry` has **zero joint discontinuity** even when `held_jaw_offset_m != 0.0`).
  - Logs `wrist_roll_branch_deg` and `held_jaw_offset_mm` in transition metrics.
- Extract small pure helpers in `src/rbe_501_so101/control/step_helpers.py` (`blend_ff_scale(step_idx, from_scale, to_scale, blend_steps)`, `zero_stress_relax_delta(arm_qpos, arm_q_cmd, max_step)`) shared identically between `PickSkill`/`PlaceSkill` and `SO101StackRealEnv`:
  - `PickSkill._close_and_confirm()` holds `downward_gravity_ff_scale` (matching the end of `descend`), and `lift` ramps smoothly back to `1.0` over `ff_blend_steps` (avoiding sudden upward jerks at close or lift onset).
  - Move `ctx.tracker.reset(state.qpos, state.q_cmd)` in `PickSkill` to right **after `_settle()`** (at `q_hover`, right before `descend`), matching `SO101StackRealEnv.reset()`.

#### C. Shared `ObservationBuilder` & `ResidualSegmentTracker` (`control/obs_builders.py`, `control/residual_tracker.py`, `tasks/stacking/env.py`)
- Create `src/rbe_501_so101/control/obs_builders.py` implementing Layer-0 `ObservationBuilder`:
  - `PickPlaceObsBuilder(history_len=6)` (`139D`, `real_pick_place_v1`)
  - `StackingObsBuilder(history_len=6, max_stack_level=1)` (`141D`, `stack_v1`): wraps `PickPlaceObsBuilder` and appends `[target_level / max(max_stack_level, 1), (pinch_z_actual - support_top_z_m) / 0.10]`, recomputed dynamically on every 30 Hz tick from `ObsBuildInput.context.support_top_z_m`.
  - Factory `build_obs_builder(meta: PolicyMetadata) -> ObservationBuilder`.
- Update **both** `SO101StackRealEnv` and `ResidualSegmentTracker` to use `ObservationBuilder` directly (and call `pinch_fk(q, held=is_grasped)`)—eliminating duplicated `141D` math.
- Inject `policy: ResidualPolicy | None = None` into `ResidualSegmentTracker.__init__()` (keeping an optional per-call override for backward-compatible tests) and apply `downward_ff_scale` (with `blend_ff_scale`) on downward/lift transitions.

#### D. `PlaceSkill` Parity, Pure-Detector Guarded Lowering & Shared `RecoveryManager` (`control/guards.py`, `tasks/skills/place.py`, `tasks/skills/recovery.py`)
Refactor lowering and recovery cleanly with **one owner per state machine**:
1. **Pure Touchdown Detector (`GuardedLoweringController` in `control/guards.py`):**
   - Remove the duplicate internal `_relaxing` / `_relax_ticks` countdown from `GuardedLoweringController` so it acts strictly as a touchdown detector returning `LoweringStatus.DESCENDING`, `LoweringStatus.READY_TO_RELEASE` (on `PROPRIOCEPTIVE_Z_STALL` or `CALIBRATED_FLOOR`), or `LoweringStatus.TIMEOUT`. `PlaceSkill._zero_stress_relax()` becomes the **single** owner of zero-stress relax across every lowering strategy.
2. **`GuardedLoweringStrategy`** (`control/lowering_strategies.py` or `tasks/skills/lowering.py`):
   - Tracks `place_plan.lower_approach`, then runs guarded descent: solves IK (`held=True`) for the current `z_cmd` (cached while `abs(z_cmd - last_solved_z) <= 1e-9`), computes `q_ff = apply_gravity_ff(q_goal, scale=downward_ff_scale)` and `z_eff_cmd_m = float(ctx.planner.pinch_forward(q_ff, held=True)[2])`, and passes `z_eff_cmd_m` into `GuardedLoweringController.step()` so tick 0 is never stale.
   - Stops immediately upon `LoweringStatus.READY_TO_RELEASE` or `LoweringStatus.TIMEOUT`.
   - On `LoweringStatus.TIMEOUT` (or `lower_max_steps`), checks `z_actual - rest_z <= release_timeout_max_z_err_m`; if stalled above that safe band, raises `RecoverableSkillFailure("guarded_lower_timeout_above_surface", category=FailureCategory.LOWER_TIMEOUT_HIGH)` **without opening the jaw**.
3. **`TrajectoryLoweringStrategy`**:
   - Tracks `place_plan.lower_full` through `ctx.track_segment(..., context=TrackingContext(support_top_z_m=support_z_world_m, target_level=target_level))` so `z_above_support_m` updates at 30 Hz.
4. **Shared `_zero_stress_relax(ctx, reason)` and safe `_open_jaw(ctx)` in `PlaceSkill.run()`:**
   - Execution order inside `try:`:
     1. `trigger_reason = ctx.lowering_strategy.lower(...)`
     2. `self._zero_stress_relax(ctx, reason=trigger_reason)` — runs `ctx.config.relax_steps` using `zero_stress_relax_delta(...)` unconditionally for **every** lowering strategy.
     3. `self._open_jaw(ctx)` — opens jaw, then **verifies** `abs(state.gripper_qpos - ctx.config.open_rad) <= jaw_open_verify_tol_rad` (raising `RecoverableSkillFailure(..., category=FailureCategory.JAW_OPEN_FAILED)` if the jaw failed to open before vertical retreat).
     4. **Only now** (`released = True`), commits `ctx.commit_world(ctx.world.mark_placed(object_id, placed_fp, support_id=support_id))`.
     5. Tracks `place_plan.retreat`.
   - Inside `finally:`: **only** calls `ctx.sync_collision_scene()` (restoring support-obstacle collision checks without falsely marking an unreleased cube as `STACKED`).
5. **Single Shared `RecoveryManager` (`src/rbe_501_so101/tasks/skills/recovery.py`):**
   - Replaces copy-pasted `_safe_park()` in `PickPlaceTask` and `StackingTask` (and reused by Phase 4's `BoundedToolSandbox`).
   - Checks **encoder truth** (`grasp_guard` / `state.gripper_qpos`) alongside `ctx.world.held_object_id`:
     - If empty-handed: ramps cleanly to `observation_deg` with `open_rad`.
     - If physically holding a cube (e.g., after `LOWER_TIMEOUT_HIGH` or `JAW_OPEN_FAILED`): keeps jaws **closed (`grasp_rad`)**, performs a safe vertical lift if low, parks **closed** (never opening mid-air during an arm sweep!), leaves `ctx.world.held_object_id` intact, and marks recovery as requiring clearance/controlled drop-off rather than blind retry.

---

### 3.3 Cluster 2 — True `WORLD`-Everywhere Perception, Single-Writer `WorldModel`, Burst Hardening & Live Capture

#### A. Pure-NumPy Exact 3D Assignment & `Hungarian3DAssociator` (`src/rbe_501_so101/core/matching.py`)
- `AssignmentResult(frozen=True, slots=True)`: `matched`, `unmatched_prior`, `unmatched_det`, `total_cost_m`.
- `match_positions_3d(prior_xyz: np.ndarray, det_xyz: np.ndarray, *, max_distance_m: float) -> AssignmentResult`:
  - Pure NumPy + `itertools.permutations` (exact minimum-cost maximum-cardinality bipartite matching for `max(M, K) <= 8`, deterministic lexicographic tie-breaking).
- `Hungarian3DAssociator`: default Layer-0 `ObjectAssociator` matching anonymous/identical detections against non-held `WorldModel` objects in `FrameId.WORLD`—**raising `ValueError` if any input `FramePose.frame` is not `FrameId.WORLD`**.

#### B. `WORLD`-Everywhere Perception Boundary (`perception/planar.py`, `perception/object_localizer.py`, `perception/sim_observer.py`, `perception/cube_cv.py`)
- **Single conversion at `anchor_camera()`:** Inside `PlanarLocalizer.observe_frame()` (keeping legacy single-cube `estimate_frame()` / `SceneEstimate` untouched for backward compatibility), convert `mount_from_camera → world_from_camera = world_from_mount @ mount_from_camera` once right after solving desk anchors (using injected `FrameConverter`).
- **All multi-object localizers speak `WORLD`:** `MultiObjectLocalizationContext` carries `world_from_camera`, `table_z_world_m`, and `prior: WorldModel` (all strictly `FrameId.WORLD`, failing fast with `ValueError` if any prior pose is not `WORLD`). `AprilTagMultiObjectLocalizer`, `MultiColorCubeLocalizer`, and future Phase 2/4 localizers emit `DetectedObject` and `SceneObservation` in **`FrameId.WORLD`**.
- **Fix `SimSceneObserver`:** Emit `FrameId.WORLD` directly (removing the round-trip through `ROBOT_MOUNT`) and load the real calibrated `world_from_camera` extrinsics from `physical_setup.json` (replacing the broken identity-rotation placeholder).
- **Height-aware workspace ROI (`perception/cube_cv.py`):** Add `max_stack_height: int = 1` (and optional top pixel margin) to `project_workspace_mask()` so sweeping up to `(max_stack_height + 0.5) * cube_side_m` never clips Level-2 cubes off the top of oblique ROI crops, paired with `RoiTransform` for exact crop/uncrop conversion.

#### C. Single-Writer `WORLD`-Only `WorldModel`, `TrackedObject` & `SkillContext` (`core/types.py`, `tasks/skills/context.py`)
1. **Extend `TrackedObject` (backward-compatible defaults):**
   - `is_visible: bool = True`
   - `last_observed_s: float | None = None`
   - `extents_m: tuple[float, float, float] | None = None`
2. **Fix `WorldModel.to_collision_scene()`:**
   - Remove `if obj.status is ObjectStatus.OCCLUDED: continue`.
   - Include every non-`IN_HAND` object at its last-known `WORLD` pose (using `resolved_extents_m / 2` and relying on `SafetyMonitor.obstacle_clearance_m`—no double-counted box inflation).
3. **Strict `WORLD`-only `WorldModel.with_observation(obs, *, converter: FrameConverter | None = None, associator: ObjectAssociator | None = None)`:**
   - Reject any non-`WORLD` pose unless an explicit `converter` is supplied (for legacy single-cube adapters); all modern multi-object observers already emit `FrameId.WORLD`.
   - Keep `SceneObservation` strictly raw camera output.
   - Delegate anonymous detection matching to `associator` (default: `Hungarian3DAssociator(max_distance_m=0.045)`).
   - Matched objects: update `pose` (in `WORLD`), `stack_level`, `confidence`, `source`, `is_visible=True`, `last_observed_s=obs.timestamp_s`, and `status` (`STACKED` if `stack_level > 0` else `ON_TABLE`, clearing `support_id` if a stacked cube dropped to level 0).
   - Unmatched non-held prior objects: retain last-known `pose`, `status`, `support_id`, `stack_level`, and set `is_visible=False` (keeping `last_observed_s` unchanged).
   - Unmatched new detections: if exactly one stationary non-held object simultaneously vanished (catching a nudge >45 mm), bind to that ID; otherwise register under its reported `object_id` with `is_visible=True`.
4. **Eliminate shadow flags on `SkillContext`:**
   - Add `ctx.commit_world(new_world, *, exempt_object_ids=frozenset())` as the single mutation gateway updating `ctx.world` and syncing `CollisionScene` atomically.
   - Replace mutable `ctx.is_parked: bool` with a derived `ctx.is_parked()` method comparing measured `state.qpos` against `ctx.config.observation_deg` within tolerance.
   - Add `ctx.resume_control_clock()` calling `ctx.backend.reset_control_clock()` + `ctx.anomaly.reset_continuity()` atomically after stationary captures or VLM pauses.

#### D. `ObserveSkill` & `StackingTask` Reading `ctx.world` Everywhere (`tasks/skills/observe.py`, `tasks/stacking/task.py`)
1. **`ObserveSkill.run()`:**
   - Calls `ctx.observer.capture(...)`, calls `ctx.resume_control_clock()` (preventing false control-loop overruns and bogus `qvel` spikes after stationary perception), and commits `ctx.commit_world(ctx.world.with_observation(obs, converter=ctx.converter, associator=ctx.associator))`.
   - Validates `required_visible_objects` (must have `is_visible is True`) and `required_objects` (must exist in `ctx.world`, visible unless in `allow_occluded_objects`).
   - Logs per-object `is_visible`, `last_observed_s`, `has_image`, and optional saved artifact path in `ctx.observations`.
2. **`StackingTask` (`_stack_one_level` AND `_verify_level_stability`):**
   - `_stack_one_level()` reads `support_obj = ctx.world.get(support_id)` and `top_obj = ctx.world.get(top_id)` instead of raw `obs.object(...)`—requiring `top_id` (the pickup target) to be freshly visible while permitting `support_id` to come from `WorldModel` memory if partially occluded.
   - `_verify_level_stability()` reads `ctx.world`, requires `top_id` freshly visible (`required_visible_objects=(top_id,)`), permits `allow_occluded_objects={support_id}`, and only runs the base-shift abort check when `base_tracked.is_visible is True` (logging `base_shift_measured: bool` + `base_shift_mm: float | None`).

#### E. Burst-Only `StationaryObservationCapturer`, `UsbObservationSource`, Pre-Flight Health & Extrinsics-Drift Watchdog (`perception/stationary_capture.py`, `hardware/preflight.py`)
1. **Within-burst aggregation only in `StationaryObservationCapturer`:**
   - Add `close()` delegating to `self._source.close()`.
   - Add `min_frame_quorum` (`default=ceil(num_frames / 2)`) and `burst_match_max_dist_m: float = 0.020` to `StationaryCaptureConfig`.
   - Cluster frames within the burst using `match_positions_3d(..., max_distance_m=burst_match_max_dist_m)`, reject tracks below quorum (eliminates 1-frame glare ghosts), apply per-track pure-source selection (mirroring `_select_pure_cube_frames`), and attach `image=frames[-1].image`. Across-time ID association stays cleanly in `ObjectAssociator` / `WorldModel`—not duplicated here.
2. **Live `UsbObservationSource` with V4L2 Enforcement, Extrinsics-Drift Check & Replay Artifacts:**
   - Extract `_UsbCameraSession` shared with `UsbEstimateSource` (preserving all legacy `pick_place` scripts and monkeypatch tests).
   - Add `read_camera_settings() -> dict[str, float | int | str]` reading back actual V4L2 `focus`, `auto_focus`, `exposure`, `auto_exposure`, `wb_temperature`, `fps`, and resolution after warmup (logged into `trial.json` provenance; **fails fast** on `--live` pre-flight if locked manual focus/exposure did not stick).
   - **Per-`Observe` camera extrinsics-drift watchdog:** Compare each capture's anchor-solved `world_from_camera` against calibrated `physical_setup.json`; raise `LocalizationError` / `FailureCategory.CALIBRATION_DRIFT` if position shifted `> 2.0 mm` or orientation shifted `> 0.5°`.
   - Call `PlanarLocalizer(..., require_destination=require_destination, converter=converter).observe_frame(...)` and attach `SceneImage`.
   - Save timestamped per-observation raw RGB PNG + annotated overlay JPEG + observation JSON under `artifacts_dir / f"obs_{idx:03d}_*"` (when configured) so every live capture can be replayed deterministically offline.
3. **Automated 2-Second Live Pre-Flight Health Check (`hardware/preflight.py`):**
   - Runs automatically at `--live` startup (bypassed only via explicit `--skip-preflight` for calibration utilities): verifies all 6 STS3215 servos respond, bus voltage `> min_voltage_v` (catching PSU sag that breaks `kp`/gravity-FF), servo `MotorSettings` (`P_Coefficient`, `Max_Torque_Limit`) match calibrated expectations, and V4L2 camera locks stuck. Fails closed with `FailureCategory.HARDWARE_PREFLIGHT`.

---

### 3.4 Open-Ended 3-Axis Registries, Schema-Driven Policy Loading, 3-Blue Sim & CLI

#### A. Open-Ended Layer-4 Registries (`src/rbe_501_so101/app/registries.py`)
Mirror `TaskRegistry` across all three experiment axes (string-keyed plugins, zero Layer-0 enum churn):
- **`ControllerRegistry`:**
  - `"classical"`: `ResidualSegmentTracker(policy=None, obs_builder=..., downward_ff_scale=...)` + `GuardedLoweringStrategy`. Fails fast if `--policy` is passed with `--controller classical`.
  - `"residual_sac"`: requires `--policy`, validates full `PolicyMetadata` contract (`obs_schema`, `obs_dim`, `history_len`, `max_stack_level`, `downward_ff_scale`, `held_jaw_offset_m`), loads `VecNormalize` stats via a lightweight dummy Gymnasium env factory whenever present (**failing closed** with `PolicyCompatibilityError` if `vecnormalize*.pkl` exists on disk or `vecnormalize_sha256` is set and cannot be loaded), instantiates the shared `ObservationBuilder`, injects `ResidualPolicy` into `ResidualSegmentTracker`, and wires `TrajectoryLoweringStrategy` (with an optional `--lowering guarded` override to support the Phase 3 *"RL transport + guarded lowering"* ablation cleanly!).
- **`PerceptionRegistry`:** registers `"apriltag"`, `"cv"`, `"hybrid"` now; clean `NotImplementedError` plugin stubs for `"yolo_seg"` (Phase 2) and `"gemini_er"` (Phase 4).
- **`PlannerRegistry`:** registers `"fsm"` now; clean `NotImplementedError` plugin stub for `"gemini_er"` (Phase 4).

#### B. 3-Identical-Blue-Cube `--sim` Scene Layout (`app/wiring.py`)
- Update `_default_sim_scene_layout("stacking", env_cfg)` to spawn **three identical blue 25.4 mm cubes** (`rgba=(0.15, 0.35, 0.85, 1.0)`), keeping `pick_place` unchanged.

#### C. 3-Axis CLI, Shadow Mode (`--dry-run`) & Provenance Telemetry (`scripts/runs/run_task.py`, `app/wiring.py`)
- Add `--perception`, `--planner`, `--controller`, `--lowering` (`auto | guarded | trajectory`), `--goal`, `--downward-ff-scale`, `--dry-run` (shadow mode: runs live camera, perception, planner, 3D sanity overlay, and `SafetyMonitor` checks without opening the motor bus), and `--skip-preflight` flags (auto-inferring `--controller residual_sac` when `--policy` is passed without `--controller`, preserving backward compatibility).
- Reject `--goal` with `--planner fsm` (exit code 2).
- Record `"axes"`, `"failure_category"`, `"config_overrides"` (diff from frozen defaults), `"stage_latencies_ms"` (`capture_ms`, `plan_ms`, `control_p99_ms`), `"camera_settings_readback"`, and `"motor_settings_readback"` in `TaskTrialResult` / `calibration_provenance`.

---

### 3.5 TDD Execution Order & Verification Gates

Implement in four tight TDD vertical slices (on top of merged Phase 0A):

| Slice | New / Updated Tests (Write First) | Modules Implemented |
| :---: | :--- | :--- |
| **0B-1: Layer-0 Contracts, Failure Taxonomy, DI Protocols & Boundaries** | `tests/test_phase0b_core_contracts.py`, update `tests/test_architecture_boundaries.py`, `tests/test_protocol_conformance.py` | `core/enums.py` (`FailureCategory`), `core/types.py` (`RoiTransform`, `SceneImage`, `ObjectMask`), `core/protocols.py`, `core/matching.py`, `core/config.py`, `safety/monitor.py` (`reset_timing`), `hardware/real_backend.py` (`reset_control_clock`) |
| **0B-2: `PlaceSkill`/`PickSkill` Parity, Pure-Detector Lowering, `RecoveryManager` & Shared `ObservationBuilder`** | `tests/test_phase0b_place_and_rl_parity.py` (verifies pure-detector `GuardedLoweringController`, tick-0 `z_eff_cmd_m`, single `_zero_stress_relax`, `mark_placed` skipped on mid-place failure, `TIMEOUT` height guard, pre-retreat jaw-open check, `RecoveryManager` closed-jaw park when holding, continuous `held=False/True` `X_site` transition across `descend→lift→carry`, shared `blend_ff_scale` across `descend→close→lift`, `139D`/`141D` shared `ObservationBuilder` bit-for-bit parity with `SO101StackRealEnv`, post-`_settle()` tracker reset) | `planning/config.py`, `planning/planner.py`, `control/guards.py`, `control/step_helpers.py`, `control/obs_builders.py`, `control/residual_tracker.py`, `control/lowering_strategies.py`, `tasks/skills/place.py`, `tasks/skills/pick.py`, `tasks/skills/recovery.py`, `tasks/skills/context.py`, `tasks/stacking/env.py` |
| **0B-3: `WORLD`-Everywhere Perception, Single-Writer `WorldModel`, Pre-Flight Health & Drift Watchdog** | `tests/test_phase0b_world_and_capture.py` + update existing `test_pr5`/`pr6`/`pr7`/`test_core_and_safety` multi-object frame assertions (verifies `PlanarLocalizer.observe_frame()` & `SimSceneObserver` emit `WORLD` with real calibrated camera extrinsics, height-aware `project_workspace_mask()` + `RoiTransform`, `ctx.commit_world()` atomic `CollisionScene` sync, derived `ctx.is_parked()`, `OCCLUDED`/`is_visible=False` stays in `CollisionScene`, burst quorum + pure-source filter, `ObjectAssociator` ID preservation, `StackingTask` reading `ctx.world` in both `_stack_one_level` and `_verify_level_stability`, `UsbObservationSource` without tag `7` + V4L2 enforcement + extrinsics-drift watchdog + pre-flight health check + per-observe replay saving + clean `close()`) | `core/types.py`, `core/matching.py`, `perception/planar.py`, `perception/object_localizer.py`, `perception/sim_observer.py`, `perception/cube_cv.py`, `perception/stationary_capture.py`, `hardware/preflight.py`, `tasks/skills/observe.py`, `tasks/stacking/task.py`, `tasks/pick_place/task.py` |
| **0B-4: 3-Axis Registries, Fail-Closed Policy, 3-Blue Sim, Shadow Mode, Fault Injection & CLI** | `tests/test_phase0b_wiring_and_cli.py`, `tests/test_phase0b_fault_injection.py` (1-frame glare ghost, ID permutation, occluded base during verify, grasp miss/carry slip, high lowering timeout verifying zero mid-air drop & synced `WorldModel`), update `tests/test_live_task_runner_wiring.py` | `app/registries.py`, `app/wiring.py`, `rl/policy_repo.py`, `scripts/runs/run_task.py` |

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

### 4.6 Coordinate-Frame Boundary: Converting at `anchor_camera()` (`WORLD`-Everywhere) vs. Two-Way Conversion at `WorldModel`
- **Alternative:** Keep `PlanarLocalizer`, `MultiObjectLocalizer`, and `SimSceneObserver` in `FrameId.ROBOT_MOUNT` and convert `MOUNT → WORLD` entering `WorldModel` and `WORLD → MOUNT` entering `PlanarLocalizer(prior=...)`.
- **Why rejected:** Keeping two frames alive across `perception/` forces every upcoming localizer (Phase 2 `YoloMultiObjectLocalizer`, Phase 4 `GeminiErObjectLocalizer`, and `place_on_table` ray-casting) to juggle `table_z_base_m` vs. `table_z_world_m` and convert priors back and forth. Converting once right after `anchor_camera()` (`world_from_camera = world_from_mount @ mount_from_camera`) while keeping legacy single-cube `estimate_frame()` untouched makes all multi-object perception, `SceneObservation`, `WorldModel`, planners, and `SafetyMonitor` 100% `FrameId.WORLD`.
