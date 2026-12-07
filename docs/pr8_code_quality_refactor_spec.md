# PR 8 Spec: Static Typing (`pyright`), Shared Types, Enums, Safety Hardening, Config Hygiene, and Complexity Enforcement

> **Purpose:** Define a two-PR, test-driven code-quality and robotics-hardening pass branching off
> `duncan/refactor-pr7-multi-cube-stacking`:
> 1. **PR 8A (`duncan/refactor-pr8a-pyright-protocols`) — First PR:** Add `pyright` static type checking
>    (scoped to core robotics layers), unify divergent `Protocol` definitions (`JointBus`, `Clock`,
>    `LoweringController`, `AnomalyDetector`), and enforce runtime protocol conformance tests so
>    static checking guards every subsequent refactor.
> 2. **PR 8B (`duncan/refactor-pr8b-code-quality`) — Second PR:** Replace raw tuples and untyped dicts
>    with validated, JSON-compatible dataclasses and read-only NumPy DTOs, eliminate stringly-typed APIs
>    and magic numbers, add cross-config pre-torque safety invariant checks, and enforce cognitive and
>    cyclomatic complexity bounds with `complexipy` and `ruff`.

---

## 1. Context, Scope, and Goals

### Where We Are After PR 7
PRs 1–7 established a strict layered architecture (`core/` -> domain layers -> `envs/`/`hardware/`/`tasks/`/`rl/` -> `app/`), quarantined legacy experiment stacks into `src/rbe_501_so101/legacy/`, unified sim/real control parity, and delivered multi-cube `StackingTask` + `SO101StackReal-v0` backed by 783 passing tests and AST layer-boundary checks ([`tests/test_architecture_boundaries.py`](../tests/test_architecture_boundaries.py)).

An audit of active non-legacy modules under `src/rbe_501_so101/` identified six high-value engineering and robotics safety gaps remaining from rapid feature delivery:

1. **Missing static type checking & divergent protocols:** Neither `pyright` nor `mypy` is configured in `pyproject.toml`. Three core interfaces already drifted into conflicting definitions: `core.protocols.JointBus` (`write_goals`) vs. `hardware.bus.JointBus` (`send_positions`, `set_torque`, `limits_deg`); `core.protocols.Clock` (`now`) vs. `hardware.clock.Clock` (`monotonic`); and `core.calibration_models.CameraIntrinsicsModel` vs. `perception.types.CameraIntrinsics`. In addition, `SkillContext.lowering_factory` is untyped (`Callable[[float], Any]`).
2. **Complex raw tuples, writable arrays, and untyped dicts:** Positional `tuple[float, float]` ranges (46 sites), `tuple[float, float, float]` 3D vectors (19 sites), `tuple[int, int, int]` HSV/BGR triples (8 sites), overloaded `tuple[float, float, float, float]` (used for both RGBA and `(x, y, yaw, iou)` fits), `tuple[np.ndarray, np.ndarray]` pose/velocity pairs (9 sites), `tuple[np.ndarray, float, float]` object placements, multi-element outcome tuples, `tuple[dict[str, Any], ...]` logs on `TaskTrialResult`, raw `[:5]`/`[5]` joint slicing across 5-DOF arm vs. 6-DOF full-robot vectors, and writable `np.ndarray`s inside `@dataclass(frozen=True)` DTOs (`RobotState`, `JointLimits`, `PlannedSegment`, `ObstacleBox`).
3. **Stringly-typed APIs:** While 7 `StrEnum` types already exist (`FrameId`, `SafetyAbortSeverity`, `ObjectStatus`, `RungMode`, `CubeDetectorMode`, `LoweringStatus`, `AnomalySeverity`), core control phases (`"descend"`, `"lift"`, `"carry"`, `"lower"`), anomaly kinds (12 strings), localization sources (including `"sim_ground_truth"`), anchor modes, task names, observation schemas, runner modes, and config `Literal[...]` aliases are still raw strings—and `tasks/skills/place.py` casts `LoweringStatus` back to `str` because `LoweringStatus` currently lives in Layer 2 (`control/guards.py`) instead of Layer 0 (`core/`).
4. **Magic numbers, duplicated configs, and RL config divergence:** Several packages inline config dataclasses or loop/tolerance literals outside `config.py`. Parallel configs exist for `StationaryCaptureConfig` vs. `PhysicalPickPlaceConfig`, `TaskTrainConfig` (hardcoding `VecNormalize(norm_obs=True)`) vs. `RealPickPlaceTrainConfig` (`norm_obs=False`), and duplicate `RungMode`/`PhaseTransitionRecord`/`StepTraceRecord` in `hardware/pick_place_runner.py`. Several numeric defaults differ across modules—some intentionally (`0.025` m sim XML cube vs. `0.0254` m physical 1-inch cube; 3-tier load safety limits `0.60` / `0.70` / `0.80`) and one with an inverted sign (`lower_floor_margin_m`: `-0.002` in `SkillConfig` vs. `+0.002` in `PhysicalPickPlaceConfig`).
5. **Hardware safety gaps on the `SkillContext`/Task path:**
   - `RuntimeAnomalyDetector.record_step()` fills in hardcoded placeholders (`jaw_pct=50.0`, `jaw_cmd_pct=50.0`, `phase="run"`, `phase_budget=10_000`), leaving `PickPlaceTask` and `StackingTask` blind to `JAW_TRACKING_ERROR`, `EMPTY_JAW_JAM`, and `PHASE_NEAR_TIMEOUT`.
   - Individual configs validate fields in isolation, with no cross-config pre-torque invariant check verifying safety tier ordering, step-rate caps, or loop-timing margins before motor torque is enabled.
6. **Complexity and lint enforcement:** `complexipy` is not yet configured in `pyproject.toml`, `ruff` McCabe complexity is capped at `12` (with 66 unfixed lint issues—mostly `I001` import ordering and `B905` `zip(..., strict=True)`), and several active functions exceed cognitive complexity `10` or McCabe `10` (up to cognitive complexity `21`).

### Scope & Two-PR Split
- **Branch base:** `duncan/refactor-pr7-multi-cube-stacking`
- **PR 8A (`duncan/refactor-pr8a-pyright-protocols`) — Execute First:**
  - Add `pyright` to `[dependency-groups].dev` and configure `[tool.pyright]` in `pyproject.toml` scoped to `core/`, `control/`, `safety/`, `planning/`, and `tasks/`.
  - Unify `JointBus` and `Clock` in `core/protocols.py` (deleting duplicates in `hardware/bus.py` and `hardware/clock.py`), unify `CameraIntrinsicsModel` (removing duplicate `CameraIntrinsics` in `perception/types.py`), add `LoweringController` protocol, and introduce `AnomalyStepInput` on `AnomalyDetector.record_step()`.
  - Fix all `pyright` errors in the scoped packages and add `isinstance(impl, Protocol)` conformance tests for every concrete adapter.
- **PR 8B (`duncan/refactor-pr8b-code-quality`) — Branch off PR 8A:**
  - Shared Layer 0 primitives, `core/arrays.py` read-only NumPy helpers, `RobotState` arm/gripper properties (`ARM_DOF = 5`, `TOTAL_DOF = 6`), JSON-backward-compatible serializers, and domain DTOs.
  - Complete `StrEnum` migration and Layer-0-safe placement of `LoweringStatus` / `TouchdownTrigger` / `LoweringDecision`.
  - Config consolidation, `TaskTrainConfig` + `RealPickPlaceTrainConfig` unification (`norm_obs=False` default wired into `rl/train.py`), constant reconciliation, cross-config pre-torque safety invariant validator, and runner DTO deduplication.
  - `complexipy <= 10` and `ruff C901 <= 10` enforcement (no rigid raw line-count gate), 30 Hz control-loop latency regression test, and fixing all `ruff check` findings.

### Non-Goals
- Modifying quarantined code under `src/rbe_501_so101/legacy/` or `pick_place/`.
- Refactoring `scripts/` beyond minimal import/type compatibility updates if a shared public API signature changes.
- Changing physical control math, RL observation vector dimensions (`139D` / `141D`), or serialized JSON trial/checkpoint schemas.
- Breaking backward compatibility for existing calibration JSON files (`data/calibration/*.json`), `trial.json` logs, or `models/real_pick_place/*/run_config.json` checkpoints.

---

## 2. Architecture-Safe Placement

All newly introduced types, enums, protocols, and configs must strictly preserve the downward DAG and Layer 2 sibling isolation enforced by [`tests/test_architecture_boundaries.py`](../tests/test_architecture_boundaries.py):

- **Layer 0 (`core/`)** remains pure Python + NumPy (no `mujoco`, `cv2`, `torch`, `stable_baselines3`, `lerobot`, or `gymnasium`).
- **Layer 2 packages** (`calibration`, `safety`, `perception`, `planning`, `control`, `backends`) must **never** import sibling Layer 2 packages. Anything shared between Layer 2 siblings (or between Layer 2 and Layer 3 `tasks/skills/`) belongs in **Layer 0 (`core/`)**.
- **Layer 3 (`tasks/skills/`, `tasks/*/task.py`, `rl/policy_repo.py`, `rl/train.py`)** continues importing only `core/` (and sibling `tasks/` or `rl/` modules).

```mermaid
flowchart TB
    subgraph L0 [Layer 0: core - pure Python and NumPy]
        CorePrim[core/primitives.py & core/arrays.py: Vec3M, Vec2M, FloatRange, IntRange, HsvColor, HSVBounds, RGBA, ImageSize, freeze_array, JSON helpers]
        CoreEnums[core/enums.py: RlResidualPhase, PlannedSegmentPhase, SkillPhase, LoweringStatus, TouchdownTrigger, TaskName, ObsSchema, AnchorMode, LocalizationSource, ActionMode, MassMode, TimeScalingProfile, RenderMode]
        CoreTypes[core/types.py & core/protocols.py: RobotState arm/gripper props, LoweringDecision, AnomalyStepInput, LoweringController, unified JointBus & Clock, ObjectPlacement, TcpPose, BodyVelocity, ShieldProjection, GraspTelemetrySample, outcome DTOs, SceneObservationSummary, AnomalySnapshot]
        CoreCfg[core/config.py: ARM_DOF, TOTAL_DOF, SIM_NOMINAL_CUBE_SIDE_M, PHYSICAL_CUBE_SIDE_M, SkillConfig, StationaryCaptureConfig, StackStabilityTolerances]
    end
    subgraph L1_2 [Layers 1-2: domain packages - zero sibling imports]
        PercMod[perception/types.py & config.py: BGRColor, PixelPoint, CubePoseIou, CaptureBanner, SceneAggregateResult, LocalizationConfig, PlaneConfig, CameraConfig, CameraStreamConfig, TagSheetConfig, BoardConfig; re-export StationaryCaptureConfig]
        CtrlMod[control/config.py & guards.py: ResidualObsScaleConfig, DEFAULT_MAX_SAFE_LOAD_FRACTION]
        SafetyMod[safety/config.py, anomalies.py & monitor.py: DEFAULT_SHIELD_ITERATIONS, AnomalyKind, real AnomalyStepInput telemetry, helper decomposition]
        SimMod[backends/sim/config.py: CubeContactConfig, DEFAULT_MAX_GRIPPER_STEP_RAD, spawn/camera defaults]
        KinMod[kinematics/config.py: JawIKConfig, PAN_PROBE_RAD, PARKED_POSITION]
    end
    subgraph L3_4 [Layers 3-4: envs, hardware, tasks, rl, app]
        EnvsMod[envs/types.py & config.py: PhaseStepResult, viewer/replay defaults]
        HwMod[hardware/types.py, config.py, sag.py, pick_place_runner.py: SagApproach, PassiveJawLandmarks, GripperHoldSample, RunnerExecutionBudgets, deduplicated core DTOs]
        TasksMod[tasks/pick_place, tasks/stacking, tasks/skills - imports LoweringStatus/TouchdownTrigger from core]
        RlMod[rl/config.py & rl/train.py: RlAlgorithm, BaselineName, CorrectionKind, CheckpointTag, unified train config with norm_obs=False default]
        AppMod[app/config.py & app/wiring.py: RunnerMode, SimSilConfig, validate_safety_invariants]
    end
    L1_2 --> L0
    L3_4 --> L1_2
    L3_4 --> L0
```

---

## 3. PR 8A (First PR): Static Type Checking (`pyright`) & Protocol Unification

PR 8A lands **first** so static type checking actively verifies every signature change, enum migration, and config consolidation made in PR 8B.

### 3.1 `pyright` Configuration (`pyproject.toml`)
- Add `"pyright>=1.1.390"` to `[dependency-groups].dev`.
- Add `[tool.pyright]` targeting Python `3.12`, initially scoped to core robotics layers:
  ```toml
  [tool.pyright]
  pythonVersion = "3.12"
  typeCheckingMode = "standard"
  include = [
      "src/rbe_501_so101/core",
      "src/rbe_501_so101/control",
      "src/rbe_501_so101/safety",
      "src/rbe_501_so101/planning",
      "src/rbe_501_so101/tasks",
  ]
  exclude = ["src/rbe_501_so101/legacy", "pick_place"]
  ```
- Expand `include` incrementally in follow-up PRs once `core/`, `control/`, `safety/`, `planning/`, and `tasks/` are clean.

### 3.2 Single Source of Truth for Divergent Protocols & Calibration Models
1. **Unify `JointBus` in `core/protocols.py`:**
   - Replace the unused `write_goals()` signature with the real working hardware/sim methods (`send_positions(goal: dict[str, float]) -> dict[str, float]`, `set_torque(enabled: bool) -> None`, `limits_deg() -> dict[str, tuple[float, float]]`—upgraded to `FloatRange` in PR 8B).
   - Delete the duplicate `JointBus` protocol in `src/rbe_501_so101/hardware/bus.py` and re-export from `rbe_501_so101.core.protocols`.
2. **Unify `Clock` in `core/protocols.py`:**
   - Rename `now() -> float` to `monotonic() -> float` to match `SystemClock`, `FakeClock`, and `SimJointBus`.
   - Delete the duplicate `Clock` protocol in `src/rbe_501_so101/hardware/clock.py` and re-export from `rbe_501_so101.core.protocols`.
3. **Unify `CameraIntrinsicsModel`:**
   - Make `core.calibration_models.CameraIntrinsicsModel` the canonical intrinsics DTO (adding `.k_matrix()` / `.dist_array()` helpers if needed for parity) and remove the duplicate `CameraIntrinsics` class from `src/rbe_501_so101/perception/types.py` (keeping a compatibility alias only if external scripts require it).
4. **Add `LoweringController` Protocol & Layer-0 Lowering Types:**
   - Move `LoweringStatus`, `TouchdownTrigger`, and `LoweringDecision` into Layer 0 (`core/enums.py` / `core/types.py`, re-exported from `control/guards.py` for compatibility).
   - Define `LoweringController(Protocol)` in `core/protocols.py` and type `SkillContext.lowering_factory: Callable[[float], LoweringController]` (replacing `Callable[[float], Any]`).
   - Fix `tasks/skills/place.py` (lines 130–134) to compare `decision.status is LoweringStatus.*` using Layer 0 imports.
5. **Fix Blind Anomaly Detection on the `SkillContext`/Task Path:**
   - Define a frozen, `slots=True` `AnomalyStepInput` dataclass in `core/types.py` containing:
     `q_cmd: np.ndarray`, `q_pos: np.ndarray`, `q_vel: np.ndarray`, `status: tuple[MotorStatus, ...]`, `loop_dt_s: float`, `phase: str` (typed as `SkillPhase | str` in PR 8B), `phase_step: int`, `phase_budget: int`, `jaw_pct: float`, `jaw_cmd_pct: float`.
   - Update `AnomalyDetector.record_step(step_input: AnomalyStepInput)` in `core/protocols.py`, `RuntimeAnomalyDetector.record_step()` in `safety/anomalies.py`, and `SkillContext.step_and_trace()` in `tasks/skills/context.py` so `PickPlaceTask` and `StackingTask` pass real jaw/velocity/phase telemetry instead of hardcoded `50.0` / `10_000` / `"run"` placeholders.

### 3.3 Runtime Protocol Conformance Tests (`tests/test_protocol_conformance.py`)
Add unit tests asserting `isinstance(impl, Protocol)` for every concrete adapter against its Layer 0 protocol:
- `LeRobotJointBus`, `SimJointBus`, and test fake bus -> `JointBus`
- `SystemClock`, `FakeClock`, `SimJointBus` -> `Clock`
- `SafetyMonitor` -> `SafetyChecker` & `CollisionScenePort`
- `ResidualSafetyShield` -> `ResidualShield`
- `RuntimeAnomalyDetector` -> `AnomalyDetector`
- `PhysicalTrajectoryPlanner` -> `MotionPlanner`
- `ResidualSegmentTracker` -> `SegmentTracker`
- `PhysicalGraspGuard` -> `GraspGuard`
- `GuardedLoweringController` -> `LoweringController`
- `MujocoSceneBackend`, `RealisticSceneBackend` -> `SimWorldBackend`
- `SimSceneObserver` -> `SceneObserver`
- `PickPlaceTask`, `StackingTask` -> `ManipulationTask`

---

## 4. PR 8B Area 1: Shared Descriptive Dataclasses, Array Safety & JSON Compatibility

### 4.1 New Layer 0 Primitives (`src/rbe_501_so101/core/primitives.py`) & Array Helpers (`core/arrays.py`)

All primitives use `@dataclass(frozen=True, slots=True)` with strict `__post_init__` validation—including **`math.isfinite()` checks** so `NaN` and `inf` can never slip past inequality comparisons—and `.as_array()` / `.as_tuple()` / `.from_raw()` helpers for NumPy and backward-compatible JSON boundaries.

```python
@dataclass(frozen=True, slots=True)
class Vec3M:
    """3D Cartesian vector or point in meters."""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.x) and math.isfinite(self.y) and math.isfinite(self.z)):
            raise ValueError(f"Vec3M coordinates must be finite, got ({self.x}, {self.y}, {self.z})")

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @classmethod
    def from_raw(cls, raw: Sequence[float] | Mapping[str, float] | Vec3M) -> Vec3M:
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, Mapping):
            return cls(float(raw["x"]), float(raw["y"]), float(raw["z"]))
        x, y, z = raw
        return cls(float(x), float(y), float(z))


@dataclass(frozen=True, slots=True)
class Vec2M:
    """2D planar point or offset in meters."""

    x: float
    y: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.x) and math.isfinite(self.y)):
            raise ValueError(f"Vec2M coordinates must be finite, got ({self.x}, {self.y})")


@dataclass(frozen=True, slots=True)
class FloatRange:
    """Validated finite closed scalar interval [lower, upper]."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lower) and math.isfinite(self.upper)):
            raise ValueError(f"FloatRange bounds must be finite, got ({self.lower}, {self.upper})")
        if self.lower > self.upper:
            raise ValueError(f"FloatRange lower ({self.lower}) > upper ({self.upper})")

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    def clip(self, value: float) -> float:
        return float(np.clip(value, self.lower, self.upper))

    def as_tuple(self) -> tuple[float, float]:
        return (self.lower, self.upper)

    @classmethod
    def from_raw(cls, raw: Sequence[float] | Mapping[str, float] | FloatRange) -> FloatRange:
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, Mapping):
            return cls(float(raw["lower"]), float(raw["upper"]))
        lo, hi = raw
        return cls(float(lo), float(hi))


@dataclass(frozen=True, slots=True)
class IntRange:
    """Validated closed integer interval [lower, upper]."""

    lower: int
    upper: int

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError(f"IntRange lower ({self.lower}) > upper ({self.upper})")

    def as_tuple(self) -> tuple[int, int]:
        return (self.lower, self.upper)

    @classmethod
    def from_raw(cls, raw: Sequence[int] | Mapping[str, int] | IntRange) -> IntRange:
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, Mapping):
            return cls(int(raw["lower"]), int(raw["upper"]))
        lo, hi = raw
        return cls(int(lo), int(hi))


@dataclass(frozen=True, slots=True)
class HsvColor:
    """OpenCV 8-bit HSV triple (H in [0, 179], S/V in [0, 255])."""

    h: int
    s: int
    v: int

    def __post_init__(self) -> None:
        if not (0 <= self.h <= 179 and 0 <= self.s <= 255 and 0 <= self.v <= 255):
            raise ValueError(f"OpenCV HSV out of range (H in [0, 179], S/V in [0, 255]): ({self.h}, {self.s}, {self.v})")


@dataclass(frozen=True, slots=True)
class HSVBounds:
    """Validated OpenCV HSV thresholding box (lower <= upper per channel)."""

    lower: HsvColor
    upper: HsvColor

    def __post_init__(self) -> None:
        if self.lower.h > self.upper.h or self.lower.s > self.upper.s or self.lower.v > self.upper.v:
            raise ValueError(f"HSVBounds lower {self.lower} exceeds upper {self.upper}")


@dataclass(frozen=True, slots=True)
class RGBA:
    """Normalized RGBA color in [0.0, 1.0]."""

    r: float
    g: float
    b: float
    a: float = 1.0

    def __post_init__(self) -> None:
        vals = (self.r, self.g, self.b, self.a)
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
            raise ValueError(f"RGBA channels must be finite and in [0, 1], got {vals}")


@dataclass(frozen=True, slots=True)
class ImageSize:
    """Positive camera or ROI dimensions in pixels."""

    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"ImageSize must be positive, got ({self.width}, {self.height})")
```

### 4.2 Immutable NumPy Arrays & Eliminating Magic `[:5]` / `[5]` Slicing
1. **Read-only NumPy helper (`src/rbe_501_so101/core/arrays.py`):**
   - Provide `freeze_array(values, *, shape=None, finite=True, dtype=np.float64) -> np.ndarray`, which copies (only if writable or wrong dtype), checks optional `shape` and `np.all(np.isfinite(...))`, and sets `arr.setflags(write=False)`.
   - Apply `freeze_array` in `__post_init__` on core frozen DTOs (`RobotState`, `JointLimits`, `ObjectState`, `PlannedSegment`, `TrackingCommand`, `ObstacleBox`, `HeldObjectSpec`) matching `Pose`'s existing immutability guarantee.
2. **Named DOF constants & `RobotState` accessors:**
   - Define canonical `ARM_DOF: int = 5` and `TOTAL_DOF: int = 6` in `core/config.py` (re-exported by `control/residual_tracker.py`).
   - Add convenience properties on `RobotState` (`slots=True`): `arm_qpos`, `gripper_qpos`, `arm_qvel`, `arm_q_cmd`, `gripper_q_cmd`, and replace raw `[:5]` / `[5]` slicing across `tasks/skills/`, `control/`, `planning/`, and `safety/`.

### 4.3 Backward-Compatible JSON Serialization Contract
Because `dataclasses.asdict()` recursively turns `FloatRange(0.85, 1.35)` into `{"lower": 0.85, "upper": 1.35}` and `Vec3M(x, y, z)` into `{"x": x, "y": y, "z": z}`, naive use of `asdict()` would silently break existing `run_config.json`, `trial.json`, and calibration schemas.

- Provide a shared Layer 0 helper `to_json_value(obj)` (in `core/primitives.py`) that serializes `Vec3M`, `Vec2M`, `FloatRange`, `IntRange`, `ImageSize`, `HsvColor`, and `RGBA` as plain JSON lists (`[x, y, z]`, `[lo, hi]`, `[w, h]`, etc.), `StrEnum` as `str`, `Path` as `str`, and `np.ndarray` as nested lists.
- Update all JSON persistence sites to use `to_json_value(...)` / explicit `to_dict()` + `.from_raw()` deserialization:
  - `RealPickPlacePolicyRepository.save_run_config()` / `load_rl_config()` (`rl/real_pick_place_train.py`)
  - `ExperimentPreset.to_dict()` / `EnvOptions.from_dict()` (`config.py`)
  - `PhysicalTrialResult.to_dict()` (`hardware/pick_place_runner.py`)
  - `TaskTrialResult.to_dict()` (`core/types.py` — using `.as_tuple()` rather than `list(s.pinch_fk_m)`)
  - `core/calibration_models.py` parsers
- Add regression tests in `tests/test_pr8_types_enums_configs.py` that load **real committed JSON fixtures** from `models/real_pick_place/*/run_config.json` and `data/calibration/*.json` and verify lossless round-trip serialization matching existing list schemas.

### 4.4 Domain & Protocol DTO Additions (`slots=True` on Hot-Path DTOs)

| Proposed Dataclass | Module | Replaces | Primary Call Sites |
| --- | --- | --- | --- |
| `Vec3M` | `core/primitives.py` | `tuple[float, float, float]` (19 sites) | `core/config.py` (`SIM_ROBOT_MOUNT_POS_M`, `RenderConfig.lookat`, `GripperConfig.pinch_point_b`), `core/geometry.py` (`from_mount_position`), `core/types.py` (`StepTraceRecord.pinch_fk_m`), `core/calibration_models.py`, `config.py`, `perception/localization.py`, `hardware/pick_place_runner.py` (`VisionSnapshotSummary`) |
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

### 4.5 Real-Time 30 Hz Control-Loop Protection
- Use `slots=True` on all Layer 0 primitives and hot-path DTOs (`RobotState`, `TrackingCommand`, `ShieldProjection`, `LoweringDecision`, `AnomalyStepInput`, `StepTraceRecord`).
- Keep inner numerical/geometric math loops (`SafetyMonitor._obb_separation_m`, `ResidualSafetyShield._is_candidate_safe`, IK iterations) operating directly on raw NumPy arrays—construct `Vec3M` / `ShieldProjection` only at public API boundaries.
- Add a 1,000-step benchmark test for `ResidualSegmentTracker.compute_step()` in `tests/test_pr8_types_enums_configs.py` verifying per-step median latency stays well below the 33.3 ms (30 Hz) control period budget (e.g., `< 2.0 ms/step` in pure Python/MuJoCo CPU).

### 4.6 Deduplicate Runner DTOs
- Remove the duplicate definitions of `RungMode`, `PhaseTransitionRecord`, and `StepTraceRecord` in `src/rbe_501_so101/hardware/pick_place_runner.py` (lines 53–88) and import the canonical definitions from `rbe_501_so101.core.types`.

### 4.7 Intentionally Retained Tuples / Mappings
- Homogeneous sequences (`tuple[MotorStatus, ...]`, `tuple[PlannedSegment, ...]`, `tuple[str, ...]`), MuJoCo's 5-element `solimp` physics tuple, `Mapping[str, Any]` strictly at JSON ingress parsers (`core/calibration_models.py`), and Gymnasium's external `info: dict[str, Any]` return contract remain unchanged.

---

## 5. PR 8B Area 2: `StrEnum` Migration (Replacing Stringly-Typed APIs)

Python 3.12 `StrEnum` inherits from `str`, preserving `json.dumps(...)`, string formatting, and backward-compatible parsing of existing trial and checkpoint JSON files.

### 5.1 Shared Layer 0 Enums (`src/rbe_501_so101/core/enums.py`)

Re-exported from `core/types.py` and `core/config.py` so existing import surfaces remain clean:

- `RlResidualPhase`: `DESCEND = "descend"`, `LIFT = "lift"`, `CARRY = "carry"`, `LOWER = "lower"` (replaces `ACTIVE_PHASES` strings in `control/residual_tracker.py`, `tasks/stacking/env.py`, `envs/pick_place_real_env.py`, `hardware/pick_place_runner.py`, `envs/sim2real_replay.py`).
- `PlannedSegmentPhase`: `HOVER_CUBE = "hover_cube"`, `DESCEND = "descend"`, `LIFT = "lift"`, `CARRY = "carry"`, `LOWER = "lower"`, `LOWER_APPROACH = "lower_approach"`, `RETREAT = "retreat"` (types `PlannedSegment.phase` and `planning/planner.py`).
- `SkillPhase`: `INIT`, `PARK`, `OBSERVE`, `HOVER`, `SETTLE`, `CLOSE`, `HOLD`, `DESCEND`, `LIFT`, `CARRY`, `LOWER`, `LOWER_APPROACH`, `LOWER_GUARDED`, `LOWER_RELAXED`, `RELEASE`, `RETREAT`, `VERIFY`, `ABORT`, `RETRY_RECOVER`, `OBSERVATION`, `RUN` (types `SkillContext.phase` and `PhaseTransitionRecord.from_phase` / `to_phase`). Provide a helper `SkillPhase.to_rl_phase() -> RlResidualPhase | None` instead of ad-hoc cross-enum string equality.
- `LoweringStatus`: `DESCENDING = "descending"`, `RELAXING = "relaxing"`, `READY_TO_RELEASE = "ready_to_release"`, `TIMEOUT = "timeout"` (moved from `control/guards.py` to Layer 0 so `tasks/skills/place.py` imports it legally).
- `TouchdownTrigger`: `NONE = ""`, `LOWER_TIMEOUT = "lower_timeout"`, `PROPRIOCEPTIVE_Z_STALL = "proprioceptive_z_stall"`, `CALIBRATED_FLOOR = "calibrated_floor"` (types `LoweringDecision.trigger_reason`).
- `TaskName`: `PICK_PLACE = "pick_place"`, `STACKING = "stacking"` (types `TaskPlugin.name`, `PolicyMetadata.task`, `TaskTrialResult.task`, `app/registry.py`, `app/wiring.py`).
- `ObsSchema`: `REAL_PICK_PLACE_V1 = "real_pick_place_v1"`, `STACK_V1 = "stack_v1"` (replaces `Literal[...]` in `tasks/stacking/config.py` and raw strings in `control/residual_tracker.py`, `rl/policy_repo.py`, `core/types.py`).
- `WorkspaceZoneId`: `DESTINATION = "destination"`.
- `PhysicalSetupStatus`: `MEASURED = "MEASURED_FOR_LOCALIZATION_VALIDATION"`.
- `AprilTagDictionary`: `DICT_36H11 = "DICT_APRILTAG_36h11"`.
- `AnchorMode`: `PRIMARY = "primary"`, `JOINT = "joint"` (types `perception/anchors.py`, `planar.py`, `localization.py`, `physical_setup.py`, `stationary_capture.py`).
- `LocalizationSource`: `APRILTAG_PLANAR = "apriltag_planar"`, `CV_CUBE_3D = "cv_cube_3d"`, `SIM_GROUND_TRUTH = "sim_ground_truth"` (types `DetectedObject.source`, `SceneEstimate.cube_source`, `MultiObjectStage.name`, `SimSceneObserver`; `TrackedObject.source` becomes `LocalizationSource | None = None`).
- Config `StrEnum`s replacing `Literal[...]` aliases:
  - `ActionMode`: `DELTA = "delta"`, `RESIDUAL_IK = "residual_ik"` (`config.py`, `envs/actions.py`, `envs/reach_env.py`).
  - `MassMode`: `FIXED = "fixed"`, `RANDOM = "random"` (`config.py`).
  - `TimeScalingProfile`: `MINIMUM_JERK = "minimum_jerk"`, `TRAPEZOIDAL = "trapezoidal"`, `LINEAR = "linear"` (`planning/config.py`, `planning/time_scaling.py`).
  - `RenderMode`: `HUMAN = "human"`, `RGB_ARRAY = "rgb_array"` (`envs/mujoco_backend.py`, `app/envs.py`).

### 5.2 Domain-Local `StrEnum`s

- `safety/anomalies.py` -> `AnomalyKind` (all 12 values: `ENCODER_JUMP`, `COMMAND_DISCONTINUITY`, `ARM_TRACKING_ERROR`, `JAW_TRACKING_ERROR`, `SUSTAINED_STALL`, `COMMAND_DITHER`, `PRE_ABORT_LOAD`, `PRE_ABORT_TEMPERATURE`, `PRE_ABORT_VOLTAGE`, `EMPTY_JAW_JAM`, `LOOP_JITTER`, `PHASE_NEAR_TIMEOUT`) typing `AnomalyRecord.kind`.
- `rl/config.py` -> `RlAlgorithm` (`SAC`, `PPO`), `BaselineName` (`IK_HOLD`, `GRAVITY_COMP`, `INTEGRAL`), `CorrectionKind` (`FEEDBACK`, `FEEDFORWARD`, `INCONCLUSIVE`), `CheckpointTag` (`BEST`, `FINAL`).
- `hardware/sag.py` -> `SagApproach` (`ABOVE`, `BELOW`), replacing `Approach = Literal[...]`.
- `app/wiring.py` -> `RunnerMode` (`SIM`, `LIVE`), typing `build_task_runner(..., mode: RunnerMode = RunnerMode.SIM)`.

### 5.3 Intentionally Retained Strings
Human-readable diagnostic fields (`failure_reason`, transition `reason`), MuJoCo XML body/joint identifiers, and open-ended `object_id` keys remain `str`.

---

## 6. PR 8B Area 3: Config Consolidation, RL Unification & Pre-Torque Safety Invariants

### 6.1 Domain `config.py` Additions & Consolidation (Layer-DAG Compliant)

Every active package follows the repository convention: `@dataclass(frozen=True)` with `__post_init__` validation and zero inline tunable literals in execution code.

- **`core/config.py` (Layer 0 — shared cross-domain configs & constants):**
  - Define canonical `ARM_DOF = 5`, `TOTAL_DOF = 6`, `SIM_NOMINAL_CUBE_SIDE_M = 0.025`, `PHYSICAL_CUBE_SIDE_M = 0.0254`, and `NOMINAL_CUBE_MASS_KG = 0.015`.
  - Relocate `SkillConfig` from `core/types.py` (keeping a re-export in `core/types.py` for compatibility).
  - Relocate `StationaryCaptureConfig` from `perception/stationary_capture.py` into `core/config.py` (re-exported by `perception/config.py`) so `planning/config.py`'s `PhysicalPickPlaceConfig` can legally compose `StationaryCaptureConfig` without violating Layer 2 sibling isolation.
  - Define `StackStabilityTolerances` (`xy_tol_m=0.006`, `z_tol_m=0.003`, `speed_tol_m_s=0.02`, `tilt_tol_rad=0.15`, `angular_speed_multiplier=10.0`) in `core/config.py` so `backends/sim/`, `StackingConfig`, and `StackingRLConfig` share one source of truth without coupling task definitions to a simulator package.
- **`perception/config.py`:**
  - Re-export `CubeCvConfig`, `CubeDetectorMode`, and `StationaryCaptureConfig` from `core/config.py`.
  - Consolidate `LocalizationConfig` (from `localization.py`), `PlaneConfig` (from `planar.py`), `CameraConfig` (from `camera.py`), `CameraStreamConfig` (from `perception/types.py`), `TagSheetConfig` (from `tag_sheet.py`), `BoardConfig` (from `calibration.py`), plus AprilTag fallback constants (`WHITE_BORDER_RATIO`, adaptive threshold params) and overlay UI constants.
  - Reuse `CubeCvConfig.initial_ray_height_fraction` instead of re-declaring `0.45` in `perception/cube_cv.py`.
- **`kinematics/config.py`:**
  - Move `JawIKConfig` from `kinematics/oracle_jaw_ik.py` and hoist `PAN_PROBE_RAD` (`kinematics/ik.py`) and `PARKED_POSITION` (`kinematics/model_indices.py`).
- **`control/config.py` (new):**
  - Hoist `ResidualObsScaleConfig` (the 7 `OBS_SCALE_*` constants and default `history_len=6` from `control/residual_tracker.py`) and `DEFAULT_MAX_SAFE_LOAD_FRACTION = 0.70` (`control/guards.py`).
- **`safety/config.py`:**
  - Hoist `DEFAULT_SHIELD_ITERATIONS = 6` (or `ShieldConfig`) from `safety/shield.py` into `safety/config.py` (keeping `safety/` completely independent of `control/`).
- **`backends/sim/config.py` (new):**
  - Define `CubeContactConfig`, `DEFAULT_MAX_GRIPPER_STEP_RAD = 0.030`, multi-cube spawn/park geometry (`grasp_model.py`), and default sim camera mount pose (`sim_observer.py`).
- **`envs/config.py` (new):**
  - Hoist `VIEWER_JOIN_TIMEOUT_S`, `INITIAL_CLAMP_FILTER_DEG`, `max_gripper_step_rad`, and placement yaw sampling range (`pick_place_real_env.py`, `tasks/stacking/env.py` scripted close/open/settle ticks, fallback base/top XY, pan-axis offset, and base-disturbance scaling).
- **`hardware/config.py` (new, or extending `calibration/config.py`):**
  - Define `RunnerExecutionBudgets` hoisting loop budgets and tolerances out of `hardware/pick_place_runner.py` (`hover_settle_lag_deg=4.0`, `hover_settle_budget_steps=90`, `hover_settle_consecutive_frames=3`, `close_extra_budget_steps=60`, `release_extra_budget_steps=30`, `segment_timeout_min_steps=30`, `segment_timeout_multiplier=8`, `command_sync_tol_rad=1e-3`).
  - Hoist bus scaling/defaults (`LOAD_FULL_SCALE`, `VOLTAGE_LSB_V`, nominal motor status defaults) from `hardware/bus.py`.
- **`rl/config.py` & `rl/train.py` (Unified RL Train Config):**
  - Delete duplicate `TaskTrainConfig` in `rl/train.py` and unify on `RealPickPlaceTrainConfig` (or alias `TaskTrainConfig = RealPickPlaceTrainConfig` in `rl/config.py`).
  - Wire `train_cfg.norm_obs` (default `False`, matching the hand-scaled 139D stationary residual observation design in `control/residual_tracker.py`), `train_cfg.obs_clip`, `train_cfg.train_freq`, `train_cfg.gradient_steps`, and `train_cfg.device` explicitly into `rl/train.py` instead of hardcoding `VecNormalize(..., norm_obs=True)` and SB3 defaults.
- **`app/config.py` (new):**
  - Define `SimSilConfig` hoisting `SIM_DEFAULT_GRIPPER_CAL`, default sim cube placements/colors/masses, destination zone coordinate, skill step floors, and `max_retries=2` out of `app/wiring.py`.

### 6.2 Constant Reconciliation & Sim2Real Documentation
Reconcile numeric discrepancies carefully—preserving deliberate physical/safety distinctions and logging findings in `reports/findings/` per `AGENTS.md`:
- **Cube side length (keep distinct):** Preserve `SIM_NOMINAL_CUBE_SIDE_M = 0.025` (legacy MuJoCo XML / sim tests) distinct from `PHYSICAL_CUBE_SIDE_M = 0.0254` (measured 1-inch physical cube used by `PhysicalEnvironmentConfig`, `wiring.py`, and stacking) so legacy tests don't break and 3-cube physical stacks don't accumulate 1.2 mm of Z error.
- **Load limits (preserve 3-tier safety hierarchy):** Keep `AnomalyThresholdsConfig.warn_load_fraction (0.55)` < `GripperCalibrationConfig.max_safe_load_fraction (0.60)` <= `PhysicalGraspGuard (0.70)` < `SafetyConfig.max_load_fraction (0.80)` as an explicit, validated safety progression rather than collapsing `0.60` and `0.70`.
- **`lower_floor_margin_m` sign audit (critical physical verification):** `SkillConfig` defaults to `-0.002` (2 mm *below* `rest_z`) while `PhysicalPickPlaceConfig` defaults to `+0.002` (2 mm *above* `rest_z`), and `GuardedLoweringController` computes `self._floor_z = self._rest_z + cfg.lower_floor_margin_m`. Audit against physical guarded-lowering tests/logs, document the canonical sign convention in `reports/findings/`, and align defaults only after verifying physical intent.
- **Camera warmup frames:** Reconcile `12` (`PhysicalEnvironmentConfig`) vs. `15` (`CameraStreamConfig` in `perception/types.py`) under one documented default.

### 6.3 Cross-Config Pre-Torque Safety Invariant Validator
Add `validate_safety_invariants(...)` (implemented in `safety/config.py` or `app/wiring.py` and executed at startup inside `build_task_runner()` before motor torque is enabled) enforcing:
- Load safety hierarchy: `warn_load_fraction < gripper_cal_max_load <= grasp_guard_max_load < safety_max_load_fraction`.
- Thermal hierarchy: `warn_temperature_c < safety_max_temperature_c`.
- Control timing: `warn_loop_dt_ms > control_dt_s * 1000.0`.
- Step-rate safety: `pp_cfg.arm_rate_rad <= hw_cfg.max_command_step_rad` and `math.degrees(pp_cfg.arm_rate_rad) <= hw_cfg.max_relative_target_deg`.
- Geometric/guarded-move invariants: `lower_step_m <= guard_window_m`, `carry_clearance_m >= cube_side_m`, `hover_clearance_m > 0.0`.

---

## 7. PR 8B Area 4: `complexipy` & `ruff C90` Complexity Enforcement

### 7.1 Tooling & Target Thresholds
Update `pyproject.toml`:
- Add `"complexipy"` to `[dependency-groups].dev`.
- Tighten `[tool.ruff.lint.mccabe]` to `max-complexity = 10` (down from `12`).
- Enforce **two complexity-based automated gates** across active `src/rbe_501_so101/` (excluding `legacy/`):
  1. **Cognitive complexity (`complexipy`):** `<= 10` per function.
  2. **Cyclomatic complexity (`ruff C901`):** `<= 10` per function.
- **No rigid raw line-count AST gate:** Complexity bounds (`complexipy <= 10` + `ruff C901 <= 10`) plus code review catch genuinely complex control flow without forcing artificial splits on well-documented `__init__` constructors, config validators, or declarative `to_dict()` serializers. Extracted helpers should still aim for `< 25` lines per `AGENTS.md`.

### 7.2 Baseline Complexity Targets (Functions Exceeding `complexipy > 10` or `ruff C901 > 10`)

From our AST scan of active functions (to be re-verified with the `complexipy` CLI immediately after installation):

- **Perception (5 functions):**
  - `src/rbe_501_so101/perception/object_localizer.py:128` `localize_all` (cog=21, cc=12) -> extract `_localize_spec_across_levels`, `_fit_spec_at_level`.
  - `src/rbe_501_so101/perception/cube_cv.py:250` `_search_stage` (cog=14, cc=6) -> extract `_evaluate_yaw_grid`, `_select_best_candidate`.
  - `src/rbe_501_so101/perception/cube_cv.py:337` `_polish_stage_soft` (cog=11, cc=6) -> extract `_score_soft_candidate`.
  - `src/rbe_501_so101/perception/localization.py:72` `estimate` (cog=9, cc=19) -> extract anchor/cube/destination sub-steps.
  - `src/rbe_501_so101/perception/anchors.py:26` `anchor_camera` (cog=8, cc=13) -> extract anchor filtering & pose selection helper.
- **Tasks & Skills (2 functions):**
  - `src/rbe_501_so101/tasks/pick_place/task.py:46` `run` (cog=15, cc=9) -> extract `_dispatch_rung` and `_build_trial_result`.
  - `src/rbe_501_so101/tasks/stacking/env.py:363` `_handle_release_and_grade` (cc=11) -> extract release grading helper.
- **Safety & Control (4 functions):**
  - `src/rbe_501_so101/safety/monitor.py:117` `_obstacle_distance` (cog=11) and `:228` `_obb_separation_m` (cog=13) -> extract separating-axis test helpers (keeping inner math on raw NumPy arrays).
  - `src/rbe_501_so101/safety/anomalies.py:231` `_check_status` (cc=13) -> split `_check_load_and_temp` and `_check_voltage`.
  - `src/rbe_501_so101/control/guards.py:134` `step` (cog=12) -> extract `_evaluate_touchdown` and `_step_relaxing`.
- **Hardware, Envs, RL, and Config Validators (8 functions):**
  - `src/rbe_501_so101/hardware/gripper_calibration.py:267` `sweep_inward` (cog=12) -> extract stop-condition predicate helper.
  - `src/rbe_501_so101/envs/reach_env.py:56` `__init__` (cc=11).
  - `src/rbe_501_so101/rl/train.py:62` `evaluate_policy_on_factory` (cog=12, cc=11).
  - `src/rbe_501_so101/rl/real_pick_place_train.py:407` `_summarize_episodes` (cc=11).
  - `src/rbe_501_so101/rl/robustness.py:179` `working_range` (cc=12).
  - `src/rbe_501_so101/core/config.py:322` `_validate_blob_and_fit` (cc=11), `src/rbe_501_so101/calibration/config.py:99` `__post_init__` (cc=12), and `src/rbe_501_so101/config.py:108` `__post_init__` (cc=13).

*(Any additional functions flagged by the `complexipy` CLI over threshold `10` are refactored alongside this set; long but low-complexity functions such as `app/wiring.py` builders or `planning/planner.py` may be opportunistically decomposed where it improves readability.)*

---

## 8. Phased TDD Execution Sequence

Each phase follows strict TDD (`define failing test -> implement -> verify green`):

### PR 8A (`duncan/refactor-pr8a-pyright-protocols`) — First PR
1. **Phase A0 — Branch & `pyright` Baseline:**
   - Branch `duncan/refactor-pr8a-pyright-protocols` from `duncan/refactor-pr7-multi-cube-stacking`.
   - Add `pyright` to `pyproject.toml`, configure `[tool.pyright]` scoped to `core/`, `control/`, `safety/`, `planning/`, `tasks/`, and capture baseline diagnostics.
2. **Phase A1 — Protocol Unification, Layer-0 Lowering Types & Real Anomaly Telemetry:**
   - Write failing tests in `tests/test_protocol_conformance.py` asserting `isinstance(impl, Protocol)` for all concrete adapters, verifying `PlaceSkill` uses `LoweringStatus` directly, and verifying `SkillContext.step_and_trace()` forwards real `jaw_pct`/`qvel`/`phase` into `RuntimeAnomalyDetector`.
   - Unify `JointBus`, `Clock`, and `CameraIntrinsicsModel`; move `LoweringStatus`/`TouchdownTrigger`/`LoweringDecision` + `LoweringController` to `core/`; introduce `AnomalyStepInput` on `AnomalyDetector.record_step()`.
   - Resolve all `pyright` errors in scoped packages; verify `pytest`, `pyright`, and `tests/test_architecture_boundaries.py` pass green.

### PR 8B (`duncan/refactor-pr8b-code-quality`) — Second PR (branched off PR 8A)
3. **Phase B0 — Tooling Baseline:**
   - Add `complexipy` to `pyproject.toml`, tighten `ruff` `max-complexity = 10`, and capture baseline `complexipy` and `ruff` outputs.
4. **Phase B1 — Layer 0 Primitives, Frozen Arrays, Enums & JSON Helpers:**
   - Write failing tests in `tests/test_pr8_types_enums_configs.py` validating `Vec3M`, `Vec2M`, `FloatRange`, `IntRange`, `HsvColor` (`H in [0, 179]`), `HSVBounds`, `RGBA`, `ImageSize` (including `NaN`/`inf` rejection), `freeze_array` read-only enforcement, `RobotState` arm/gripper properties, `StrEnum` values (`LocalizationSource.SIM_GROUND_TRUTH`, `SkillPhase.to_rl_phase()`), and lossless round-trip serialization against real `models/real_pick_place/*/run_config.json` and `data/calibration/*.json` fixtures.
   - Implement `core/primitives.py`, `core/arrays.py`, `core/enums.py`, and domain DTOs in `core/types.py`, `core/geometry.py`, `perception/types.py`, `envs/types.py`, and `hardware/types.py`; verify green.
5. **Phase B2 — Active Module Migration & Runner Deduplication:**
   - Update `core/protocols.py` and implementations across `perception/`, `planning/`, `control/`, `safety/`, `backends/`, `envs/`, `hardware/`, `tasks/`, `rl/`, and `app/` to consume the new dataclasses, `RobotState` accessors, and `StrEnum`s while keeping `pyright` green.
   - Remove duplicate `RungMode`, `PhaseTransitionRecord`, and `StepTraceRecord` from `hardware/pick_place_runner.py`.
6. **Phase B3 — Config Consolidation, RL Unification & Safety Invariants:**
   - Add/expand domain `config.py` modules (`core`, `perception`, `kinematics`, `control`, `safety`, `backends/sim`, `envs`, `hardware`, `rl`, `app`) preserving strict Layer 2 sibling isolation.
   - Unify `TaskTrainConfig` + `RealPickPlaceTrainConfig` with `norm_obs: bool = False` wired into `rl/train.py`.
   - Implement and test `validate_safety_invariants(...)` in startup wiring, reconcile constants (`SIM_NOMINAL_CUBE_SIDE_M` vs. `PHYSICAL_CUBE_SIDE_M`, 3-tier load limits, warmup frames, `lower_floor_margin_m` sign audit), and log sim-vs-real findings in `reports/findings/`.
7. **Phase B4 — Complexity Decomposition, Lint Cleanup & Control-Loop Timing Gate:**
   - Refactor all functions flagged by `complexipy > 10` or `ruff C901 > 10` into cohesive helper functions (`< 25` lines target) with full docstrings, keeping inner geometric/shield math on raw NumPy arrays.
   - Add the 1,000-step `ResidualSegmentTracker.compute_step()` timing test.
   - Fix all remaining `ruff check` findings (`I001`, `B905`, `F401`, `W292`).

---

## 9. Acceptance Criteria & Verification Gates

### PR 8A Gates
- `pyright` — `0` errors across `core/`, `control/`, `safety/`, `planning/`, and `tasks/`.
- `pytest` — all existing 783+ tests plus `tests/test_protocol_conformance.py` and `tests/test_architecture_boundaries.py` pass.
- `ruff check src/rbe_501_so101 tests` — zero new lint errors introduced.

### PR 8B Gates (Zero Exclusions Beyond `legacy/` and `pick_place/`)
- `pyright` — `0` errors across all scoped packages.
- `pytest` — all existing tests plus `tests/test_pr8_types_enums_configs.py` (including real `run_config.json` / calibration JSON round-trip tests, cross-config safety invariant tests, and the 1,000-step 30 Hz control-loop latency check) and `tests/test_architecture_boundaries.py` pass.
- `ruff check src/rbe_501_so101 tests` — `0` errors (`E`, `F`, `W`, `I`, `UP`, `B`, `C90` with `max-complexity = 10`).
- `complexipy src/rbe_501_so101` (excluding `legacy/`) — `0` functions with cognitive complexity `> 10`.
- Smoke test of physics-backed SIL CLI (`python3 scripts/runs/run_task.py --task pick_place --rung c --sim` and `--task stacking --rung c --sim`) confirms zero runtime regressions.
