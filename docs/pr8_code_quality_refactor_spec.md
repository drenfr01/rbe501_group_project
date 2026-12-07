# PR 8 Spec: Code Quality, Shared Types, Enums, Config Hygiene, and Complexity Enforcement

> **Purpose:** Define a concrete, test-driven code-quality refactoring pass branching off
> `duncan/refactor-pr7-multi-cube-stacking` (`duncan/refactor-pr8-code-quality`) that
> strengthens static typing across active `src/rbe_501_so101/` modules, eliminates stringly-typed
> APIs and magic numbers, removes remaining config/DTO duplicates, and enforces cognitive and
> cyclomatic complexity bounds with `complexipy` and `ruff`.

---

## 1. Context, Scope, and Goals

### Where We Are After PR 7
PRs 1–7 established a strict layered architecture (`core/` -> domain layers -> `envs/`/`hardware/`/`tasks/`/`rl/` -> `app/`), quarantined legacy experiment stacks into `src/rbe_501_so101/legacy/`, unified sim/real control parity, and delivered multi-cube `StackingTask` + `SO101StackReal-v0` backed by 783 passing tests and AST layer-boundary checks ([`tests/test_architecture_boundaries.py`](../tests/test_architecture_boundaries.py)).

An audit of the 1,406 active non-legacy functions under `src/rbe_501_so101/` identified four high-value code-quality gaps remaining from rapid feature delivery:

1. **Complex raw tuples and untyped dicts:** Positional `tuple[float, float]` ranges (46 sites), `tuple[float, float, float]` 3D vectors (19 sites), `tuple[int, int, int]` HSV/BGR triples (8 sites), overloaded `tuple[float, float, float, float]` (used for both RGBA and `(x, y, yaw, iou)` fits), `tuple[np.ndarray, np.ndarray]` pose/velocity pairs (9 sites), `tuple[np.ndarray, float, float]` object placements, multi-element outcome tuples, and `tuple[dict[str, Any], ...]` logs on `TaskTrialResult`.
2. **Stringly-typed APIs:** While 7 `StrEnum` types already exist (`FrameId`, `SafetyAbortSeverity`, `ObjectStatus`, `RungMode`, `CubeDetectorMode`, `LoweringStatus`, `AnomalySeverity`), core control phases (`"descend"`, `"lift"`, `"carry"`, `"lower"`), anomaly kinds (12 strings), localization sources, anchor modes, task names, observation schemas, runner modes, and config `Literal[...]` aliases are still raw strings—and `tasks/skills/place.py` casts `LoweringStatus` back to `str` before comparing.
3. **Magic numbers and split/duplicated configs:** Several packages (`app/`, `backends/sim/`, `control/`, `envs/`, `hardware/`, `perception/`, `tasks/`) inline config dataclasses or loop/tolerance literals outside `config.py`. Several defaults are duplicated or slightly inconsistent across modules (e.g., cube side `0.0254` m vs. `0.025` m, camera warmup `12` vs. `15` frames, `StationaryCaptureConfig` vs. `PhysicalPickPlaceConfig`, `TaskTrainConfig` vs. `RealPickPlaceTrainConfig`, and duplicate `RungMode`/`PhaseTransitionRecord`/`StepTraceRecord` in `hardware/pick_place_runner.py`).
4. **Complexity and lint enforcement:** `complexipy` is not yet configured in `pyproject.toml`, `ruff` McCabe complexity is capped at `12` (with 66 unfixed lint issues—mostly `I001` import ordering and `B905` `zip(..., strict=True)`), and 39 active functions exceed cognitive complexity `10`, McCabe `10`, or `40` lines (up to cognitive complexity `21` and `86` lines).

### Scope
- **Branch base:** `duncan/refactor-pr7-multi-cube-stacking`
- **Target branch:** `duncan/refactor-pr8-code-quality`
- **Included code:** All active modules under `src/rbe_501_so101/` (excluding `src/rbe_501_so101/legacy/`), corresponding tests in `tests/`, and tooling configuration in `pyproject.toml`.
- **Included cleanup:** Deduplicating runner DTOs (`hardware/pick_place_runner.py`), deduplicating parallel config classes (`TaskTrainConfig`, `SkillConfig`, `StationaryCaptureConfig`), and fixing all 66 active `ruff check` findings.

### Non-Goals
- Modifying quarantined code under `src/rbe_501_so101/legacy/` or `pick_place/`.
- Refactoring `scripts/` beyond minimal import/type compatibility updates if a shared public API signature changes.
- Changing physical control math, RL observation vector dimensions (139D / 141D), or serialized JSON trial/checkpoint schemas.
- Breaking backward compatibility for existing calibration JSON files (`data/calibration/*.json`) or `run_config.json` checkpoints.

---

## 2. Architecture-Safe Placement

All newly introduced types, enums, and configs must preserve the strict downward DAG enforced by [`tests/test_architecture_boundaries.py`](../tests/test_architecture_boundaries.py):

- **Layer 0 (`core/`)** remains pure Python + NumPy (no `mujoco`, `cv2`, `torch`, `stable_baselines3`, `lerobot`, or `gymnasium`).
- **Layer 3 (`tasks/skills/`, `tasks/*/task.py`, `rl/policy_repo.py`, `rl/train.py`)** continues importing only `core/` (and sibling `tasks/` or `rl/` modules).

```mermaid
flowchart TB
    subgraph L0 [Layer 0: core - pure Python and NumPy]
        CorePrim[core/primitives.py: Vec3M, Vec2M, FloatRange, IntRange, HsvColor, HSVBounds, RGBA, ImageSize]
        CoreEnums[core/enums.py: RlResidualPhase, PlannedSegmentPhase, SkillPhase, TaskName, ObsSchema, AnchorMode, LocalizationSource, ActionMode, MassMode, TimeScalingProfile, RenderMode]
        CoreTypes[core/types.py: ObjectPlacement, TcpPose, BodyVelocity, ShieldProjection, GraspTelemetrySample, outcome DTOs, SceneObservationSummary, AnomalySnapshot]
        CoreCfg[core/config.py: paths, canonical constants, SkillConfig, shared base configs]
    end
    subgraph L1_2 [Layers 1-2: domain packages]
        PercMod[perception/types.py and perception/config.py: BGRColor, PixelPoint, CubePoseIou, CaptureBanner, SceneAggregateResult, LocalizationConfig, PlaneConfig, StationaryCaptureConfig, CameraConfig, TagSheetConfig, BoardConfig]
        CtrlMod[control/config.py and guards.py: ResidualObsScaleConfig, TouchdownTrigger, load/shield defaults]
        SafetyMod[safety/anomalies.py and monitor.py: AnomalyKind, helper decomposition]
        SimMod[backends/sim/config.py: StackStabilityTolerances, CubeContactConfig, spawn/camera defaults]
        KinMod[kinematics/config.py: JawIKConfig, PAN_PROBE_RAD, PARKED_POSITION]
    end
    subgraph L3_4 [Layers 3-4: envs, hardware, tasks, rl, app]
        EnvsMod[envs/types.py and envs/config.py: PhaseStepResult, viewer/replay defaults]
        HwMod[hardware/types.py, hardware/config.py, sag.py, pick_place_runner.py: SagApproach, PassiveJawLandmarks, GripperHoldSample, runner budgets, deduplicated core DTOs]
        TasksMod[tasks/pick_place, tasks/stacking, tasks/skills]
        RlMod[rl/config.py and rl/train.py: RlAlgorithm, BaselineName, CorrectionKind, CheckpointTag, unified train config]
        AppMod[app/config.py and app/wiring.py: RunnerMode, SimSilConfig]
    end
    L1_2 --> L0
    L3_4 --> L1_2
    L3_4 --> L0
```

---

## 3. Area 1: Shared Descriptive Dataclasses (Replacing Raw Tuples & Untyped Dicts)

### 3.1 New Layer 0 Primitives (`src/rbe_501_so101/core/primitives.py`)

All primitives are `@dataclass(frozen=True, slots=True)` with `__post_init__` validation and lightweight `.as_array()` / `.as_tuple()` helpers so NumPy and JSON boundaries remain ergonomic.

```python
@dataclass(frozen=True, slots=True)
class Vec3M:
    """3D Cartesian vector or point in meters."""
    x: float
    y: float
    z: float

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @classmethod
    def from_iterable(cls, values: Sequence[float]) -> Vec3M:
        x, y, z = values
        return cls(float(x), float(y), float(z))


@dataclass(frozen=True, slots=True)
class Vec2M:
    """2D planar point or offset in meters."""
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class FloatRange:
    """Validated closed scalar interval [lower, upper]."""
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError(f"FloatRange lower ({self.lower}) > upper ({self.upper})")

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    def clip(self, value: float) -> float:
        return float(np.clip(value, self.lower, self.upper))


@dataclass(frozen=True, slots=True)
class IntRange:
    """Validated closed integer interval [lower, upper]."""
    lower: int
    upper: int

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError(f"IntRange lower ({self.lower}) > upper ({self.upper})")


@dataclass(frozen=True, slots=True)
class HsvColor:
    """OpenCV HSV triple (H in [0, 180], S/V in [0, 255])."""
    h: int
    s: int
    v: int


@dataclass(frozen=True, slots=True)
class HSVBounds:
    """Validated HSV thresholding box."""
    lower: HsvColor
    upper: HsvColor


@dataclass(frozen=True, slots=True)
class RGBA:
    """Normalized RGBA color in [0.0, 1.0]."""
    r: float
    g: float
    b: float
    a: float = 1.0


@dataclass(frozen=True, slots=True)
class ImageSize:
    """Camera or ROI dimensions in pixels."""
    width: int
    height: int
```

### 3.2 Domain & Protocol DTO Additions

| Proposed Dataclass | Module | Replaces | Primary Call Sites |
| --- | --- | --- | --- |
| `Vec3M` | `core/primitives.py` | `tuple[float, float, float]` (19 sites) | `core/config.py` (`SIM_ROBOT_MOUNT_POS_M`, `CameraConfig.lookat`, `GripperConfig.pinch_point_b`), `core/geometry.py` (`from_mount_position`), `core/types.py` (`StepTraceRecord.pinch_fk_m`), `core/calibration_models.py`, `config.py`, `perception/localization.py`, `hardware/pick_place_runner.py` (`VisionSnapshotSummary`) |
| `Vec2M` | `core/primitives.py` | `tuple[float, float]` planar points | `core/config.py` (`SIM_PAN_AXIS_XY`), `planning/paths.py` (`polar_around_pan`) |
| `FloatRange` | `core/primitives.py` | `tuple[float, float]` scalar ranges (46 sites) | `HardwareCapabilities.gripper_limits_rad` (6 backends/protocols), `JointBus.limits_deg` / `joint_map` (7 sites), DR/workspace ranges in `core/config.py`, `rl/config.py`, `tasks/stacking/config.py`, `calibration/config.py`, `hardware/sag.py`, `rl/robustness.py` |
| `IntRange` | `core/primitives.py` | `tuple[int, int]` ranges | `rl/config.py` (`delay_steps_range`), `backends/sim/realistic_scene.py`, `calibration/config.py` (`position_p_gain_range`) |
| `ImageSize` | `core/primitives.py` | `tuple[int, int]` resolution / ROI shape | `core/calibration_models.py` (`resolution_width_height`), `perception/camera.py`, `perception/calibration.py`, `perception/cube_cv.py` |
| `HsvColor` / `HSVBounds` | `core/primitives.py` | `tuple[int, int, int]` and nested `tuple[tuple[int,int,int], tuple[int,int,int]]` | `core/config.py` (`CubeCvConfig`), `core/types.py` (`ObjectSpec.color_hsv`) |
| `RGBA` | `core/primitives.py` | `tuple[float, float, float, float]` color | `core/types.py` (`ObjectSpec.rgba`), `app/wiring.py` |
| `TcpPose` | `core/geometry.py` | `tuple[np.ndarray, np.ndarray]` | `core/protocols.py` (`MotionPlanner.tcp_pose`), `planning/planner.py`, `kinematics/pinch_ik.py` |
| `BodyVelocity` | `core/types.py` | `tuple[np.ndarray, np.ndarray]` | `backends/sim/scene_backend.py` & `realistic_scene.py` (`object_velocity`) |
| `ObjectPlacement` | `core/types.py` | `tuple[np.ndarray, float, float]` | `core/protocols.py` (`SimWorldBackend.place_objects`), `backends/sim/*`, `app/wiring.py` (`build_sim_scene`) |
| `ShieldProjection` | `core/types.py` | `tuple[np.ndarray, float]` | `core/protocols.py` (`ResidualShield.project`), `safety/shield.py` |
| `GraspTelemetrySample` | `core/types.py` | `tuple[tuple[float, float], ...]` | `control/guards.py` (`confirm_grasp`) |
| `ArmObservationPoseDeg` | `core/types.py` | `tuple[float, float, float, float, float, float]` | `SkillConfig.observation_deg` |
| `StackRunOutcome`, `StackLevelOutcome`, `LevelStabilityVerdict` | `core/types.py` | 3-to-5-element return tuples | `tasks/stacking/task.py` (`_run_stack_levels`, `_stack_one_level`, `_verify_level_stability`) |
| `RungCOutcome`, `GraspConfirmResult` | `core/types.py` | 2-element return tuples | `tasks/pick_place/task.py` (`_run_rung_c`), `tasks/skills/pick.py` (`_close_and_confirm`) |
| `SceneObservationSummary`, `AnomalySnapshot` | `core/types.py` | `tuple[dict[str, Any], ...]` | `TaskTrialResult.observations`, `TaskTrialResult.anomalies`, `tasks/skills/context.py`, `tasks/skills/observe.py` (`to_dict()` preserves exact JSON output) |
| `BGRColor`, `PixelPoint`, `CubePoseIou`, `CaptureBanner`, `SceneAggregateResult` | `perception/types.py` | `tuple[int, int, int]`, `tuple[int, int]`, 4-float pose+IoU tuples | `perception/overlay.py`, `perception/cube_cv.py` (5 functions), `perception/stationary_capture.py` |
| `PhaseStepResult` | `envs/types.py` | `tuple[bool, float]` | `tasks/stacking/env.py`, `envs/pick_place_real_env.py` |
| `PassiveJawLandmarks`, `GripperHoldSample` | `hardware/types.py` | `tuple[float, float, float]` | `hardware/gripper_calibration.py` |

### 3.3 Deduplicate Runner DTOs
- Remove the duplicate definitions of `RungMode`, `PhaseTransitionRecord`, and `StepTraceRecord` in `src/rbe_501_so101/hardware/pick_place_runner.py` (lines 53–88) and import the canonical definitions from `rbe_501_so101.core.types`.

### 3.4 Intentionally Retained Tuples / Mappings
- Homogeneous sequences (`tuple[MotorStatus, ...]`, `tuple[PlannedSegment, ...]`, `tuple[str, ...]`), MuJoCo's 5-element `solimp` physics tuple, `Mapping[str, Any]` strictly at JSON ingress parsers (`core/calibration_models.py`), and Gymnasium's external `info: dict[str, Any]` return contract remain unchanged.

---

## 4. Area 2: `StrEnum` Migration (Replacing Stringly-Typed APIs)

Python 3.12 `StrEnum` inherits from `str`, preserving `json.dumps(...)`, string formatting, and backward-compatible parsing of existing trial and checkpoint JSON files.

### 4.1 Shared Layer 0 Enums (`src/rbe_501_so101/core/enums.py`)

Re-exported from `core/types.py` and `core/config.py` so existing import surfaces remain clean:

- `RlResidualPhase`: `DESCEND = "descend"`, `LIFT = "lift"`, `CARRY = "carry"`, `LOWER = "lower"` (replaces `ACTIVE_PHASES` strings in `control/residual_tracker.py`, `tasks/stacking/env.py`, `envs/pick_place_real_env.py`, `hardware/pick_place_runner.py`, `envs/sim2real_replay.py`).
- `PlannedSegmentPhase`: `HOVER_CUBE = "hover_cube"`, `DESCEND = "descend"`, `LIFT = "lift"`, `CARRY = "carry"`, `LOWER = "lower"`, `LOWER_APPROACH = "lower_approach"`, `RETREAT = "retreat"` (types `PlannedSegment.phase` and `planning/planner.py`).
- `SkillPhase`: `INIT`, `PARK`, `OBSERVE`, `HOVER`, `SETTLE`, `CLOSE`, `HOLD`, `DESCEND`, `LIFT`, `CARRY`, `LOWER`, `LOWER_APPROACH`, `LOWER_GUARDED`, `LOWER_RELAXED`, `RELEASE`, `RETREAT`, `VERIFY`, `ABORT`, `RETRY_RECOVER`, `OBSERVATION` (types `SkillContext.phase` and `PhaseTransitionRecord.from_phase` / `to_phase`).
- `TaskName`: `PICK_PLACE = "pick_place"`, `STACKING = "stacking"` (types `TaskPlugin.name`, `PolicyMetadata.task`, `TaskTrialResult.task`, `app/registry.py`, `app/wiring.py`).
- `ObsSchema`: `REAL_PICK_PLACE_V1 = "real_pick_place_v1"`, `STACK_V1 = "stack_v1"` (replaces `Literal[...]` in `tasks/stacking/config.py` and raw strings in `control/residual_tracker.py`, `rl/policy_repo.py`, `core/types.py`).
- `WorkspaceZoneId`: `DESTINATION = "destination"`.
- `PhysicalSetupStatus`: `MEASURED = "MEASURED_FOR_LOCALIZATION_VALIDATION"`.
- `AprilTagDictionary`: `DICT_36H11 = "DICT_APRILTAG_36h11"`.
- `AnchorMode`: `PRIMARY = "primary"`, `JOINT = "joint"` (types `perception/anchors.py`, `planar.py`, `localization.py`, `physical_setup.py`, `stationary_capture.py`).
- `LocalizationSource`: `APRILTAG_PLANAR = "apriltag_planar"`, `CV_CUBE_3D = "cv_cube_3d"` (types `DetectedObject.source`, `TrackedObject.source`, `SceneEstimate.cube_source`, `MultiObjectStage.name`).
- Config `StrEnum`s replacing `Literal[...]` aliases:
  - `ActionMode`: `DELTA = "delta"`, `RESIDUAL_IK = "residual_ik"` (`config.py`, `envs/actions.py`, `envs/reach_env.py`).
  - `MassMode`: `FIXED = "fixed"`, `RANDOM = "random"` (`config.py`).
  - `TimeScalingProfile`: `MINIMUM_JERK = "minimum_jerk"`, `TRAPEZOIDAL = "trapezoidal"`, `LINEAR = "linear"` (`planning/config.py`, `planning/time_scaling.py`).
  - `RenderMode`: `HUMAN = "human"`, `RGB_ARRAY = "rgb_array"` (`envs/mujoco_backend.py`, `app/envs.py`).

### 4.2 Domain-Local `StrEnum`s

- `safety/anomalies.py` -> `AnomalyKind` (all 12 values: `ENCODER_JUMP`, `COMMAND_DISCONTINUITY`, `ARM_TRACKING_ERROR`, `JAW_TRACKING_ERROR`, `SUSTAINED_STALL`, `COMMAND_DITHER`, `PRE_ABORT_LOAD`, `PRE_ABORT_TEMPERATURE`, `PRE_ABORT_VOLTAGE`, `EMPTY_JAW_JAM`, `LOOP_JITTER`, `PHASE_NEAR_TIMEOUT`) typing `AnomalyRecord.kind`.
- `control/guards.py` -> `TouchdownTrigger` (`LOWER_TIMEOUT`, `PROPRIOCEPTIVE_Z_STALL`, `CALIBRATED_FLOOR`) typing `LoweringDecision.trigger_reason`. Also fix the string comparison regression in `src/rbe_501_so101/tasks/skills/place.py` (lines 130–134) to compare `decision.status is LoweringStatus.*`.
- `rl/config.py` -> `RlAlgorithm` (`SAC`, `PPO`), `BaselineName` (`IK_HOLD`, `GRAVITY_COMP`, `INTEGRAL`), `CorrectionKind` (`FEEDBACK`, `FEEDFORWARD`, `INCONCLUSIVE`), `CheckpointTag` (`BEST`, `FINAL`).
- `hardware/sag.py` -> `SagApproach` (`ABOVE`, `BELOW`), replacing `Approach = Literal[...]`.
- `app/wiring.py` -> `RunnerMode` (`SIM`, `LIVE`), typing `build_task_runner(..., mode: RunnerMode = RunnerMode.SIM)`.

### 4.3 Intentionally Retained Strings
Human-readable diagnostic fields (`failure_reason`, transition `reason`), MuJoCo XML body/joint identifiers, and open-ended `object_id` keys remain `str`.

---

## 5. Area 3: Eliminating Magic Numbers & Consolidating Domain Configs

### 5.1 Domain `config.py` Additions & Consolidation

Every active package follows the repository convention: `@dataclass(frozen=True)` with `__post_init__` validation and zero inline tunable literals in execution code.

- **`core/config.py`:**
  - Relocate `SkillConfig` from `core/types.py` (keeping a re-export in `core/types.py` if needed for smooth transition) so `core/types.py` stays pure DTOs while Layer 3 `tasks/skills/` retains pure Layer 0 imports.
  - Define canonical `NOMINAL_CUBE_SIDE_M = 0.0254` (physical 1-inch cube) and `NOMINAL_CUBE_MASS_KG = 0.015`.
- **`perception/config.py`** (currently a thin re-export of `CubeCvConfig`):
  - Consolidate `LocalizationConfig` (from `localization.py`), `PlaneConfig` (from `planar.py`), `StationaryCaptureConfig` (from `stationary_capture.py`), `CameraConfig` (from `camera.py`), `TagSheetConfig` (from `tag_sheet.py`), `BoardConfig` (from `calibration.py`), plus AprilTag fallback constants (`WHITE_BORDER_RATIO`, adaptive threshold params) and overlay UI constants.
  - Eliminate the duplicated stationary-capture thresholds between `PhysicalPickPlaceConfig` and `StationaryCaptureConfig` by composing `StationaryCaptureConfig` inside `PhysicalPickPlaceConfig`.
  - Reuse `CubeCvConfig.initial_ray_height_fraction` instead of re-declaring `0.45` in `perception/cube_cv.py`.
- **`kinematics/config.py`:**
  - Move `JawIKConfig` from `kinematics/oracle_jaw_ik.py` and hoist `PAN_PROBE_RAD` (`kinematics/ik.py`) and `PARKED_POSITION` (`kinematics/model_indices.py`).
- **`control/config.py`** (new):
  - Hoist `ResidualObsScaleConfig` (the 7 `OBS_SCALE_*` constants and default `history_len=6` from `control/residual_tracker.py`), `DEFAULT_MAX_SAFE_LOAD_FRACTION` (`control/guards.py`), and `DEFAULT_SHIELD_ITERATIONS` (`safety/shield.py`).
- **`backends/sim/config.py`** (new):
  - Define `StackStabilityTolerances` (`xy_tol_m=0.006`, `z_tol_m=0.003`, `speed_tol_m_s=0.02`, `tilt_tol_rad=0.15`, `angular_speed_multiplier=10.0`) shared by `scene_backend.py`, `realistic_scene.py`, `StackingConfig`, and `StackingRLConfig`.
  - Define `CubeContactConfig`, `DEFAULT_MAX_GRIPPER_STEP_RAD = 0.030`, multi-cube spawn/park geometry (`grasp_model.py`), and default sim camera mount pose (`sim_observer.py`).
- **`envs/config.py`** (new):
  - Hoist `VIEWER_JOIN_TIMEOUT_S`, `INITIAL_CLAMP_FILTER_DEG`, `max_gripper_step_rad`, and placement yaw sampling range (`pick_place_real_env.py`, `tasks/stacking/env.py` scripted close/open/settle ticks, fallback base/top XY, pan-axis offset, and base-disturbance scaling).
- **`hardware/config.py`** (new, or extending `calibration/config.py`):
  - Define `RunnerExecutionBudgets` hoisting loop budgets and tolerances out of `hardware/pick_place_runner.py` (`hover_settle_lag_deg=4.0`, `hover_settle_budget_steps=90`, `hover_settle_consecutive_frames=3`, `close_extra_budget_steps=60`, `release_extra_budget_steps=30`, `segment_timeout_min_steps=30`, `segment_timeout_multiplier=8`, `command_sync_tol_rad=1e-3`).
  - Hoist bus scaling/defaults (`LOAD_FULL_SCALE`, `VOLTAGE_LSB_V`, nominal motor status defaults) from `hardware/bus.py`.
- **`rl/config.py`:**
  - Delete duplicate `TaskTrainConfig` in `rl/train.py` and unify on `RealPickPlaceTrainConfig` (or a shared `TaskTrainConfig` living in `rl/config.py`).
- **`app/config.py`** (new):
  - Define `SimSilConfig` hoisting `SIM_DEFAULT_GRIPPER_CAL`, default sim cube placements/colors/masses, destination zone coordinate, skill step floors, and `max_retries=2` out of `app/wiring.py`.

### 5.2 Constant Reconciliation & Sim2Real Documentation
When reconciling conflicting defaults, verify whether any difference reflects a deliberate sim-vs-real parameter and log findings in `reports/findings/` per `AGENTS.md`:
- Cube side length: `0.0254` m (`PhysicalEnvironmentConfig`, `wiring.py`, `stationary_capture.py`) vs. `0.025` m (`ObjectConfig`, `localization.py`, `core/geometry.py`).
- Camera warmup frames: `12` (`PhysicalEnvironmentConfig`) vs. `15` (`CameraStreamConfig`).
- Max safe load fraction: `0.70` (`control/guards.py`, `app/wiring.py`) vs. `0.60` (`calibration/config.py`).

---

## 6. Area 4: `complexipy`, `ruff C90`, and Function Decomposition

### 6.1 Tooling & Target Thresholds
Update `pyproject.toml`:
- Add `"complexipy"` to `[dependency-groups].dev`.
- Tighten `[tool.ruff.lint.mccabe]` to `max-complexity = 10` (down from `12`).
- Enforce three automated gates across active `src/rbe_501_so101/` (excluding `legacy/`):
  1. **Cognitive complexity (`complexipy`):** `<= 10` per function.
  2. **Cyclomatic complexity (`ruff C901`):** `<= 10` per function.
  3. **Function length:** `<= 40` lines per function (with extracted helpers targeting `< 25` lines per `AGENTS.md`).

### 6.2 Baseline Inventory (39 Target Functions)

From our AST scan of all 1,406 active functions (to be re-verified with the `complexipy` CLI immediately after installation):

- **Perception (6 functions):**
  - `src/rbe_501_so101/perception/object_localizer.py:128` `localize_all` (cog=21, cc=12, lines=65) -> extract `_localize_spec_across_levels`, `_fit_spec_at_level`.
  - `src/rbe_501_so101/perception/cube_cv.py:250` `_search_stage` (cog=14, cc=6, lines=34) -> extract `_evaluate_yaw_grid` and `_select_best_candidate`.
  - `src/rbe_501_so101/perception/cube_cv.py:337` `_polish_stage_soft` (cog=11, cc=6, lines=36) -> extract `_score_soft_candidate`.
  - `src/rbe_501_so101/perception/localization.py:72` `estimate` (cog=9, cc=19, lines=28) -> extract anchor/cube/destination sub-steps.
  - `src/rbe_501_so101/perception/anchors.py:26` `anchor_camera` (cog=8, cc=13, lines=28) -> extract anchor filtering & pose selection helper.
  - `src/rbe_501_so101/perception/planar.py:86` `observe_frame` (cog=5, cc=6, lines=48) -> extract tag-to-detection conversion helpers.
- **Tasks & Skills (8 functions):**
  - `src/rbe_501_so101/tasks/pick_place/task.py:46` `run` (cog=15, cc=9, lines=51) -> extract `_dispatch_rung` and `_build_trial_result`.
  - `src/rbe_501_so101/tasks/stacking/task.py:46` `run` (cog=7, cc=6, lines=44) and `:147` `_stack_one_level` (cog=8, cc=5, lines=61) -> extract `_plan_and_pick_level_cube` and `_place_and_check_level`.
  - `src/rbe_501_so101/tasks/stacking/env.py:60` `__init__` (lines=74), `:140` `reset` (lines=43), `:363` `_handle_release_and_grade` (cc=11, lines=47) -> extract space/component init helpers, reset sampler, and release grading helper.
  - `src/rbe_501_so101/tasks/skills/context.py:154` `track_segment` (lines=45) -> extract `_step_segment_frame`.
  - `src/rbe_501_so101/tasks/skills/place.py:16` `run` (lines=48) -> extract `_lower_and_release`.
- **Safety, Control, and Planning (7 functions):**
  - `src/rbe_501_so101/safety/monitor.py:117` `_obstacle_distance` (cog=11, lines=18) and `:228` `_obb_separation_m` (cog=13, lines=26) -> extract separating-axis test helpers.
  - `src/rbe_501_so101/safety/anomalies.py:169` `_check_tracking_and_stall` (lines=42) and `:231` `_check_status` (cc=13, lines=32) -> split per-metric threshold helpers (`_check_load_and_temp`, `_check_voltage`).
  - `src/rbe_501_so101/control/guards.py:134` `step` (cog=12, lines=34) -> extract `_evaluate_touchdown` and `_step_relaxing`.
  - `src/rbe_501_so101/planning/planner.py:231` `plan_place` (lines=58) and `:290` `plan_transfer` (lines=72) -> extract shared waypoint-height and segment-assembly helpers.
- **Hardware, Envs, Backends, RL, App, and Config Validators (18 functions):**
  - `src/rbe_501_so101/app/wiring.py:157` `_skill_config_from_pp` (lines=41), `:291` `_build_sim_task_runner` (lines=86), `:379` `_build_live_task_runner` (lines=69) -> split into calibration/backend/observer/planner assembly helpers.
  - `src/rbe_501_so101/hardware/gripper_calibration.py:267` `sweep_inward` (cog=12, lines=31) -> extract stop-condition predicate helper.
  - `src/rbe_501_so101/hardware/pick_place_runner.py:196` `__init__` (lines=41), `:468` `_follow_segment_rl` (lines=41), `:552` `_step_and_record` (lines=45) -> extract RL step compute & trace builder helpers.
  - `src/rbe_501_so101/envs/pick_place_real_env.py:51` `__init__` (lines=67) and `src/rbe_501_so101/envs/reach_env.py:56` `__init__` (cc=11, lines=33).
  - `src/rbe_501_so101/backends/sim/realistic_scene.py:246` `__init__` (lines=44).
  - `src/rbe_501_so101/rl/train.py:62` `evaluate_policy_on_factory` (cog=12, cc=11, lines=46) and `:120` `train_task_sac` (lines=61).
  - `src/rbe_501_so101/rl/real_pick_place_train.py:407` `_summarize_episodes` (cc=11) and `src/rbe_501_so101/rl/robustness.py:179` `working_range` (cc=12).
  - `src/rbe_501_so101/core/types.py:484` `to_dict` (lines=43), `src/rbe_501_so101/core/config.py:322` `_validate_blob_and_fit` (cc=11), `src/rbe_501_so101/calibration/config.py:99` `__post_init__` (cc=12), and `src/rbe_501_so101/config.py:108` `__post_init__` (cc=13).

---

## 7. Phased TDD Execution Sequence

Each phase follows strict TDD (`define failing test -> implement -> verify green`) so regressions are caught immediately:

1. **Phase 0 — Branch & Tooling Baseline:**
   - Branch `duncan/refactor-pr8-code-quality` from `duncan/refactor-pr7-multi-cube-stacking`.
   - Add `complexipy` to `pyproject.toml`, install it, tighten `ruff` `max-complexity = 10`, and capture baseline `complexipy`, `ruff`, and `pytest` outputs.
2. **Phase 1 — Layer 0 Primitives & Enums (`core/primitives.py`, `core/enums.py`):**
   - Write unit tests in `tests/test_pr8_types_enums_configs.py` validating all primitive dataclasses, bounds checks, NumPy/tuple conversions, `StrEnum` values, and JSON round-tripping; verify failure.
   - Implement `core/primitives.py`, `core/enums.py`, and domain DTOs in `core/types.py`, `core/geometry.py`, `perception/types.py`, `envs/types.py`, and `hardware/types.py`; verify green.
3. **Phase 2 — Active Module Migration & Runner Deduplication:**
   - Update protocols (`core/protocols.py`) and implementations across `perception/`, `planning/`, `control/`, `safety/`, `backends/`, `envs/`, `hardware/`, `tasks/`, `rl/`, and `app/` to consume the new dataclasses and `StrEnum`s.
   - Remove duplicate `RungMode`, `PhaseTransitionRecord`, and `StepTraceRecord` from `hardware/pick_place_runner.py`.
   - Fix `tasks/skills/place.py` `LoweringStatus` comparisons.
4. **Phase 3 — Config Consolidation & Magic-Number Hoisting:**
   - Add/expand domain `config.py` modules (`perception`, `kinematics`, `control`, `backends/sim`, `envs`, `hardware`, `app`, `rl`) and relocate `SkillConfig` out of `core/types.py`.
   - Reconcile conflicting constants (`0.0254` vs `0.025`, warmup `12` vs `15`, safe load fraction) with unit tests verifying single-source-of-truth behavior.
5. **Phase 4 — Complexity & Length Decomposition:**
   - Refactor all functions flagged by `complexipy > 10`, `ruff C901 > 10`, or `> 40` lines into cohesive helper functions (`< 25` lines target) with full docstrings.
   - Fix all remaining `ruff check` findings (`I001`, `B905`, `F401`, `W292`).
6. **Phase 5 — Automated Enforcement & Paper Notes:**
   - Add an AST/tooling check (or extend `tests/test_architecture_boundaries.py`) verifying active function length and layer purity.
   - Record any reconciled sim-vs-real constant discrepancies in `reports/findings/`.

---

## 8. Acceptance Criteria & Verification Gates

Before opening PR 8, every gate must pass cleanly with zero warnings or exclusions beyond `legacy/` and `pick_place/`:

- `pytest` — all existing 783+ tests plus new `tests/test_pr8_types_enums_configs.py` pass, including `tests/test_architecture_boundaries.py`.
- `ruff check src/rbe_501_so101 tests` — `0` errors (`E`, `F`, `W`, `I`, `UP`, `B`, `C90` with `max-complexity = 10`).
- `complexipy src/rbe_501_so101` (excluding `legacy/`) — `0` functions with cognitive complexity `> 10`.
- Active function length check — `0` functions under `src/rbe_501_so101/` (excluding `legacy/`) exceeding `40` lines.
- Smoke test of physics-backed SIL CLI (`python3 scripts/runs/run_task.py --task pick_place --rung c --sim` and `--task stacking --rung c --sim`) confirms zero runtime regressions.
