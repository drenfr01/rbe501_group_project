# Architecture Refactor & Multi-Cube Stacking Readiness Spec

> **Purpose:** Define a phased, test-driven architectural refactoring plan that consolidates
> our working SO-101 sim2real pick-and-place codebase into a clean, layered robotics
> architecture capable of supporting multi-cube stacking (and future manipulation tasks)
> without breaking existing hardware functionality or paper reproducibility.

---

## 1. Where We Are & Goals Moving Forward

### Where We Are Today
We have achieved our primary milestone: an end-to-end, vision-guided sim2real pick-and-place
pipeline running on the physical SO-101 arm. Calibrated actuators, camera extrinsics, hybrid
AprilTag/CV cube localization, pre-planned cylindrical trajectories, hardware safety guards,
and a 5D joint-residual SAC policy all work together and are backed by 97 test files.

However, because we iterated quickly across several course milestones (`reach` → `pick_lift`
→ heavy-cube mass study → sim pick-and-place → physical vision-guided pick-and-place), the
codebase has accumulated structural debt:
- **Three separate pick-and-place stacks** live side-by-side in the same package, with
  duplicate class names (`PickPlaceConfig`, `SO101PickPlaceEnv`) and dead prototypes mixed
  into production modules.
- **Circular dependencies across 9 package pairs** (`envs ↔ hardware`, `planning ↔ hardware`,
  `envs ↔ planning`, etc.) make small changes ripple unexpectedly across unrelated modules.
- **One 1,387-line `config.py`** and **four disconnected calibration flows** (including
  hardcoded joint-mapping constants and two separate parsers for `physical_setup.json`)
  make it easy for sim, training, and hardware to drift out of sync.
- **Duplicated control math** between sim training (`SO101PickPlaceRealEnv`) and hardware
  execution (`PhysicalPickPlaceRunner`) has already introduced subtle sim2real discrepancies
  (for example, safety residual projection runs on hardware but not during sim training).
- **Single-cube, tabletop-only assumptions** are baked into perception, MuJoCo scene setup,
  trajectory planning, collision checking, and execution—blocking multi-cube stacking.

### Goals Moving Forward
1. **One canonical, layered codebase:** Archive legacy experiment stacks out of the active
   package and enforce strict one-way module dependencies.
2. **Guaranteed sim-real parity:** Share the exact same residual control loop, safety shield,
   and cross-validated calibration bundle across training, sim dry-runs, and physical hardware.
3. **Composable manipulation primitives:** Replace the monolithic pick-and-place runner with
   small, reusable skills (`Observe`, `Pick`, `Place`, `Park`) operating over a multi-object
   world state.
4. **Stacking-ready foundations:** Support multiple cubes at arbitrary heights (tabletop and
   elevated stack layers), obstacle-aware collision checks (so the arm never knocks over an
   existing tower), and re-observation between placements.
5. **Zero regression at every step:** Keep all tests passing and maintain `--sim` and `--live`
   Rung A/B/C pick-and-place compatibility throughout the refactor.

### Non-Goals
- Rewriting working physics math, IK algorithms, or OpenCV silhouette fitting from scratch.
- Changing the physical robot hardware, LeRobot bus protocol, or MuJoCo robot mesh (`so101.xml`).
- Deleting historical experiment data (`data/`, `experiments/`, `reports/`) needed for the
  academic paper.

---

## 2. High-Level Plan (Plain English)

We will transform the codebase in six logical steps, keeping the robot working after each step:

1. **Separate active code from past milestones.** Move older experiment stacks (the heavy-cube
   mass study, `SO101PickPlace-v1`, and unused `control/` prototypes) into a clearly isolated
   `studies/` (or `legacy/`) namespace while preserving their tests and scripts.
2. **Create clean foundation layers and break import cycles.** Move shared data types,
   protocols, and geometric safety checks into low-level `core/` and `safety/` packages so
   higher layers depend downward only. Add an automated test that fails if any future commit
   reintroduces a forbidden cross-layer import.
3. **Split `config.py` and unify calibration.** Break the 1,387-line config file into
   domain-owned configs and introduce a single `RobotCalibrationBundle` that loads and
   cross-validates all four physical calibrations (joint mapping, actuator dynamics, gripper,
   and camera/desk survey) at startup.
4. **Unify the sim and hardware control loop.** Extract one shared `ResidualSegmentTracker`
   and `SafetyShield` used identically by both the RL Gymnasium environment and the physical
   runner, and align the sim/real backend method signatures.
5. **Generalize perception, simulation, and planning from one cube to many objects.** Upgrade
   the single-cube `SceneEstimate` into a multi-object `SceneState`, allow MuJoCo to spawn
   multiple cubes dynamically, and upgrade the planner and safety monitor to handle arbitrary
   3D target heights and avoid static tower obstacles.
6. **Refactor execution into composable skills and build cube stacking.** Break the 660-line
   `PhysicalPickPlaceRunner` into independent `Observe`, `Pick`, `Place`, and `Park` skills.
   Express pick-and-place as a 1-step composition of those skills, then build the multi-cube
   stacking task, Gym environment, and physical runner on top of the same building blocks.

### Target Architecture (Clean Layered DAG + Dependency Inversion)

We combine **strict layering** with **Dependency Inversion (DIP)** and constructor
**Dependency Injection (DI)**:
- Every shared data structure and interface ("port" `Protocol`) lives in Layer 0 (`core/`).
- Every subsystem in Layer 2 (`calibration/`, `safety/`, `perception/`, `planning/`,
  `control/`, `backends/`) is an **isolated adapter** that depends **only** on `core/` (and
  `kinematics/` where MuJoCo geometry is needed)—**zero sibling imports**.
- Task logic (`tasks/`) and RL training (`rl/`) depend **only on `core/` protocols**, never on
  concrete sim or real hardware classes.
- One dedicated **Composition Root** (`app/` + thin CLI `scripts/`) instantiates the concrete
  adapters (e.g., MuJoCo vs. LeRobot, AprilTag vs. Multi-Color CV, Pick-and-Place vs. Stacking)
  and injects them via constructors.

```mermaid
flowchart TB
    L4["Layer 4: Composition Root & Entrypoints<br/>app/ (DI wiring & factories) · scripts/ (thin CLIs)"]
    L3["Layer 3: Pure Orchestration & Learning (Protocols Only)<br/>tasks/ (skills, pick_place, stacking, Gym envs) · rl/ (SAC trainer, eval gate, policy repo)"]
    subgraph L2 ["Layer 2: Independent Adapters & Subsystems (ZERO sibling imports)"]
        direction LR
        CAL["calibration/"]
        SAF["safety/"]
        PER["perception/"]
        PLN["planning/"]
        CTL["control/"]
        BCK["backends/<br/>sim/ · real/"]
    end
    L1["Layer 1: Robot Geometry & Static Mechanics<br/>kinematics/ (FK, IK, gravity, model indices)"]
    L0["Layer 0: Core Domain Types & Port Protocols (Pure Python + NumPy)<br/>core/ (Pose, RobotState, SceneState, calibration models, all Protocols)"]

    L4 -->|"instantiates & wires"| L3
    L4 -->|"instantiates & injects"| L2
    L3 -->|"protocols only"| L0
    CAL --> L1
    SAF --> L1
    PLN --> L1
    CTL --> L1
    BCK --> L1
    L2 --> L0
    L1 --> L0
```

---

## 3. Phased PR Roadmap

Each PR is scoped to be independently reviewable, strictly test-driven (TDD per `AGENTS.md`),
and safe to merge without leaving the robot or test suite broken.

| PR | Title | Plain-English Goal | Key Risk Mitigated | Verification Gate |
| :--- | :--- | :--- | :--- | :--- |
| **PR 1** | Quarantine Legacy Stacks & Enforce Tooling | Isolate *strictly legacy* stacks (`pick_place/` mass study, `SO101PickPlace-v1`, unused `control/`, older reach/pick-lift studies) into `studies/`—leaving 100% of active pick-and-place sim training, real inference, calibration, and replay untouched; configure `ruff` rules. | Confusion from duplicate classes and dead code without risking regression in the working pick-and-place stack. | Full `pytest` green; active `--sim` Rung C + `train_real_pick_place.py --eval-only` pass unchanged. |
| **PR 2** | Layered `core/` & `safety/` + Architecture Test | Extract `core/` (domain types, calibration models, port protocols) and `safety/` (`SafetyMonitor`), fix encapsulation leaks (`_arm_range`, `_servo._goal`), introduce `app/` Composition Root, and add an AST layer-boundary pytest. | Circular imports across 9 package pairs; hidden private-attribute mutation. | `test_architecture_boundaries.py` passes (0 cycles, 0 sibling imports); full `pytest` green. |
| **PR 3** | Domain Configs, Unified `CalibrationBundle` & `scripts/calibration/` | Split `config.py` by domain, export joint mapping to JSON, unify `physical_setup.json` parsing, cross-validate all 4 calibrations at startup, and consolidate all calibration CLIs under `scripts/calibration/`. | Silent sim/real drift (mismatched P-gain, cube size, or table height) and duplicate/scattered calibration scripts. | New cross-validation unit tests pass; `--sim` & `--live` Rung A hover verified. |
| **PR 4** | Unified Control Loop & Backend Interface Parity | Share `ResidualSegmentTracker` + `SafetyShield` between `SO101PickPlaceRealEnv` and `PhysicalPickPlaceRunner`; unify sim/real `set_gripper_rad` and `sync_to_pose`. | Sim2real mismatch in residual projection and rate limiting. | Bit-for-bit action equivalence test (env vs. runner); existing SAC checkpoint passes sim acceptance gate. |
| **PR 5** | Multi-Object `SceneState`, Multi-Cube Sim & Obstacle-Aware Planning | Generalize perception to `N` objects at arbitrary Z heights, add multi-cube `MjSpec` sim builder, and add primitive motion planners + tower obstacle clearance checks. | Tabletop-only and single-cube hardcoding blocking stacking. | Multi-cube perception tests, multi-cube sim contact tests, and obstacle-avoidance planner tests pass. |
| **PR 6** | Composable Skills, `TaskRegistry` & `scripts/runs/` Migration | Replace `PhysicalPickPlaceRunner` monolith with `ObserveSkill`, `PickSkill`, `PlaceSkill`, `ParkSkill`, `PickPlaceTask`, `TaskRegistry`, and unified `scripts/runs/` CLIs (preserving legacy wrappers). | Duplicating state-machine or CLI/training boilerplate when adding new tasks; mixing run scripts with calibration scripts. | All existing Rung A/B/C runner tests + live Rung C pick-and-place trial pass with zero regression. |
| **PR 7** | Multi-Cube Stacking Task, RL Env & Physical Ladder | Register `stacking` plugin in `TaskRegistry` (`StackingTask`, elevated-layer perception, `SO101StackReal-v0`), sharing the exact same `train.py` & `run_task.py` stack alongside `pick_place`. | Knocking over base cube, cumulative XY drift across stack layers, or breaking pick-and-place training/inference. | Both `--task pick_place` and `--task stacking` acceptance gates pass; supervised `--live` 2-cube stack succeeds. |

---

## 4. Technical Details

### 4.1 Target Package Layout & Strict Dependency DAG (PRs 1–2)

```text
src/rbe_501_so101/
├── core/                       # Layer 0 — Pure Python + NumPy ONLY (no MuJoCo, OpenCV, SB3, LeRobot)
│   ├── geometry.py             # Pose, rotation helpers (moved from perception/geometry.py)
│   ├── types.py                # RobotState, JointLimits, DetectedObject, SceneState, PlannedSegment, ObstacleBox, EpisodeMetrics
│   ├── calibration_models.py   # Frozen data models: PhysicalSetupConfig, CameraIntrinsics, JointMappingCalibration, ActuatorCalibration, GripperCalibration, RobotCalibrationBundle
│   ├── protocols.py            # Port protocols: RobotBackend, SimWorldBackend, HardwareCapabilities, SafetyChecker, ResidualShield, SceneObserver, MotionPlanner, SegmentTracker, GraspGuard, AnomalyDetector, ResidualPolicy, Skill, CalibrationSource, TrialRepository, PolicyRepository
│   └── config.py               # Project path resolution, shared physical constants
├── kinematics/                 # Layer 1 — MuJoCo kinematics & static mechanics
│   ├── model_indices.py        # ModelIndices, load_sim_model, table_clearance_z (moved from envs/)
│   ├── ik.py, pinch_ik.py, oracle_jaw_ik.py  # Public joint-limit & nominal-solve APIs (no _arm_range hacks)
│   └── gravity.py              # GravityTorqueModel + compensate() (moved from control/aligned_pick_lift.py)
├── calibration/                # Layer 2 — Calibration repositories, sag analysis & replay (NO perception/ or backends/ imports)
│   ├── bundle.py               # CalibrationBundleRepository (loads & cross-validates all 4 JSON calibrations)
│   ├── camera.py               # CameraCalibrationRepository (JSON persistence -> core.CameraIntrinsics)
│   ├── joint_mapping.py        # JointMap + JSON repository (replaces hardcoded HardwareConfig.joint_map)
│   ├── actuator.py             # ActuatorCalibrationRepository + sag fitting
│   ├── gripper.py              # GripperCalibrationRepository (Rung 0)
│   ├── setup.py                # Single verified parser for configs/vision/physical_setup.json
│   └── replay.py               # Open-loop trial replay system-ID (injects SimWorldBackend & TrialRepository protocols)
├── safety/                     # Layer 2 — Pure geometric & runtime safety (NO hardware/ or calibration/ imports)
│   ├── monitor.py              # SafetyMonitor implementing SafetyChecker (table + ObstacleBox clearance), SafetyAbort
│   ├── shield.py               # ResidualSafetyShield implementing ResidualShield (binary-search alpha projection)
│   └── anomalies.py            # RuntimeAnomalyDetector implementing AnomalyDetector
├── perception/                 # Layer 2 — Camera, tags, CV, stationary capture (injects core.CameraIntrinsics & PhysicalSetupConfig)
│   ├── config.py               # CubeCvConfig, CubeDetectorMode, StationaryCaptureConfig
│   ├── camera.py, usb_camera.py, charuco.py, detection.py, anchors.py, planar.py
│   ├── object_localizer.py     # MultiObjectLocalizer + AprilTag / MultiColorCubeCV / Fallback
│   └── stationary_capture.py   # StationarySceneCapturer implementing SceneObserver -> SceneState
├── planning/                   # Layer 2 — Generic primitive trajectory planning (injects SafetyChecker & kp)
│   ├── config.py               # PlannerConfig
│   ├── paths.py, time_scaling.py, protocols.py, types.py
│   └── planner.py              # MotionPlanner (plan_hover, plan_pick, plan_place, plan_pick_place)
├── control/                    # Layer 2 — Shared real-time tracking & guards (injects ResidualShield & GripperCalibration)
│   ├── residual_tracker.py     # ResidualSegmentTracker + RealPickPlaceObservationBuilder
│   └── guards.py               # PhysicalGraspGuard, GuardedLoweringController
├── backends/                   # Layer 2 — Concrete sim & physical backends (injects SafetyChecker & JointMapper)
│   ├── sim/                    # MujocoSceneBackend, GraspModelBuilder (N cubes), ServoEffects, Perturbed, RealisticBackend
│   └── real/                   # LeRobotJointBus, SimJointBus, LeRobotSo101Backend, Clock
├── tasks/                      # Layer 3 — Pure skills, task orchestrators & Gym envs (core/ PROTOCOLS ONLY)
│   ├── skills/                 # ObserveSkill, PickSkill, PlaceSkill, ParkSkill, SkillContext
│   ├── pick_place/             # PickPlaceTask, SO101PickPlaceRealEnv, TrialArtifactRepository
│   └── stacking/               # StackingTask, SO101StackRealEnv
├── rl/                         # Layer 3 — Task-agnostic SAC training, eval gate & SB3 policy adapter (core/ PROTOCOLS ONLY)
│   ├── config.py               # RL/train/gate configs
│   ├── policy_repo.py          # PolicyRepository, SB3ResidualPolicy (implements core.ResidualPolicy)
│   └── train.py                # Generic SAC trainer + paired nominal/DR acceptance gate (injects env_factory)
├── app/                        # Layer 4 — Composition Root (ONLY package that wires concrete adapters together)
│   ├── registry.py             # TaskRegistry mapping task name ("pick_place", "stacking") -> TaskPlugin
│   ├── wiring.py               # build_task_runner(task, mode="sim"|"live", ...)
│   └── envs.py                 # Gymnasium registration factories: make_pick_place_env(...), make_stacking_env(...)
└── studies/                    # Quarantined historical course milestones (reach, pick_lift, mass-study, v1)
```

#### PR 1 Boundary Rule: What Stays Active vs. What Moves to `studies/`
Nothing required by the **current successful pick-and-place stack**—sim training
(`scripts/train_real_pick_place.py`), real/sim inference
(`scripts/sim2real/collect/run_physical_pick_place.py`), physical calibration
(`calibrate_gripper.py`, `calibrate_camera.py`, `sag_check.py`, `analyze_sag.py`, `jog.py`),
or sim2real open-loop replay (`envs/sim2real_replay.py`)—is ever moved into `studies/`:

- **Strictly kept in active `src/rbe_501_so101/`:**
  - `envs/pick_place_real_env.py`, `envs/real_pick_place_backend.py`, `envs/real_pick_place_obs.py`, `envs/sim2real_replay.py`, `envs/pick_lift_backend.py`, `envs/mujoco_backend.py`, `envs/grasp_model.py`, `envs/model_indices.py`, `envs/servo_effects.py`, `envs/perturbed_backend.py`, `envs/calibration.py`, `envs/protocols.py`, `envs/types.py`
  - `rl/real_pick_place_train.py` (and `plot_real_sag` extracted out of `rl/plots.py` for `analyze_sag.py`)
  - `planning/*`, `kinematics/*` (plus `compensate()` extracted out of `control/aligned_pick_lift.py`)
  - `hardware/` active modules (`pick_place_runner.py`, `pick_place_guards.py`, `real_backend.py`, `bus.py`, `sim_bus.py`, `session.py`, `safety.py`, `path_safety.py`, `joint_mapping.py`, `environment_config.py`, `gripper_calibration.py`, `sag*.py`, `pose_check.py`, `clock.py`, `operator.py`, `protocols.py`, `types.py`)
  - `perception/` active modules (`stationary_capture.py`, `cube_localizer.py`, `cube_cv.py`, `planar.py`, `localization.py`, `physical_setup.py`, `detection.py`, `anchors.py`, `camera.py`, `usb_camera.py`, `calibration.py`, `geometry.py`, `tag_sheet.py`, `types.py`)
- **Quarantined into `studies/` (verified unreachable from all active entrypoints):**
  - `pick_place/` (750-LOC heavy-cube mass study `env.py` & `torque.py`)
  - `envs/pick_place_env.py`, `envs/pick_place_config.py`, `envs/grasp_servo_backend.py` (`SO101PickPlace-v1`)
  - Unused `control/` prototypes (`carry_place.py`, `contact_tracked_place.py`, `tracked_place.py`, `supported_place.py`, `pick_place_stepper.py`, `timed_oracle_acquisition.py`, `oracle_acquisition.py`, `cartesian_descent.py`, `raised_approach.py`, `guarded_pick_lift.py`, `gripper_closing.py`, `aligned_pick_lift.py` after extracting `compensate()`)
  - Legacy sim-vision / reach-only helpers (`perception/vision_control.py`, `perception/scene.py`, `perception/session.py`, `perception/workspace.py`, `perception/observation.py`, `perception/visualization.py`, `rl/pick_place_training.py`, `rl/cartesian_zero_training.py`, `rl/calibrated_pick_lift.py`, `rl/limited_lift_training.py`, `rl/lift_residual_limits.py`, `rl/pick_lift*.py`, `rl/residual.py`, `rl/acceptance.py`, `rl/robustness_report.py`, `rl/cli.py`, `rl/real_pick_place_obs.py` shim, `hardware/sim_gate.py`, `hardware/direction_errors.py`, `hardware/figures.py`, `hardware/references.py`, `hardware/trials.py`)

In PR 1 we also add a test asserting that zero modules under active entrypoints (`train_real_pick_place.py`, `run_physical_pick_place.py`, calibration scripts) import anything from `studies/`.

#### Automated Layer-Boundary Enforcement (`tests/test_architecture_boundaries.py`)
Define an explicit allow-list map of permitted subpackage imports and assert zero violations via Python's `ast` module:

```python
ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    # Layer 0: Pure domain types & port protocols
    "core":        frozenset(),
    # Layer 1: Robot geometry & static mechanics
    "kinematics":  frozenset({"core"}),
    # Layer 2: Independent adapters/subsystems (ZERO sibling imports!)
    "calibration": frozenset({"core", "kinematics"}),
    "safety":      frozenset({"core", "kinematics"}),
    "perception":  frozenset({"core"}),
    "planning":    frozenset({"core", "kinematics"}),
    "control":     frozenset({"core", "kinematics"}),
    "backends":    frozenset({"core", "kinematics"}),
    # Layer 3: Pure orchestration & task-agnostic RL (protocols only!)
    "tasks":       frozenset({"core"}),
    "rl":          frozenset({"core"}),
    # Layer 4: Composition Root — wires concrete adapters via constructor DI
    "app":         frozenset({"core", "kinematics", "calibration", "safety", "perception", "planning", "control", "backends", "tasks", "rl"}),
}
```

Additionally enforce that `core/` never imports third-party heavy frameworks (`mujoco`, `cv2`, `torch`, `stable_baselines3`, `lerobot`).

#### Constructor Dependency Injection in Action (`app/wiring.py`)
Because every Layer 2 adapter and Layer 3 task accepts its collaborators as protocols via
`__init__`, swapping between `--sim` vs. `--live`, classical vs. RL, AprilTag vs. multi-color
CV, or pick-and-place vs. stacking happens in **one** wiring file without modifying any task,
planner, or control code:

```python
# Conceptual Composition Root wiring (app/wiring.py)
bundle = CalibrationBundleRepository(paths).load(require_live_vision=live, require_gripper=True)
safety = SafetyMonitor(model, ids, sim_cfg, safety_cfg)
shield = ResidualSafetyShield(safety)
planner = PhysicalTrajectoryPlanner(model, ids, safety=safety, kp=bundle.actuator.kp, ...)
tracker = ResidualSegmentTracker(fk=planner, gravity=gravity, shield=shield, obs_builder=obs_builder)
backend = build_real_backend(bundle, safety) if live else build_sim_bus_backend(bundle, safety)
observer = build_usb_observer(bundle, mode) if live else SyntheticSceneObserver(...)

skills = SkillKit(
    park=ParkSkill(backend, anomalies),
    observe=ObserveSkill(observer, park_skill),
    pick=PickSkill(backend, planner, tracker, grasp_guard, policy),
    place=PlaceSkill(backend, planner, tracker, lowering_ctrl, policy),
)
task = StackingTask(skills, cfg) if task_name == "stacking" else PickPlaceTask(skills, cfg)
```

For RL training, `app/envs.py` injects concrete MuJoCo adapters into `SO101PickPlaceRealEnv`
or `SO101StackRealEnv`, and passes the resulting `env_factory` into the task-agnostic
`rl/train.py`—eliminating duplicated training harnesses across tasks.

---

### 4.2 Unified Calibration Bundle & Domain Configs (PR 3)

#### Eliminate Split Parsing of `physical_setup.json`
Currently `hardware/environment_config.py` (`PhysicalEnvironmentRepository`) and
`perception/physical_setup.py` (`PhysicalSetup.load()`) independently read and validate
`configs/vision/physical_setup.json`, while `PhysicalEnvironmentConfig` duplicates defaults in
`config.py`. Replace both with a single `PhysicalSetupRepository` in `calibration/setup.py`
returning a unified, frozen `PhysicalSetupConfig` containing:
- Desk/mount geometry (`robot_mount_pos_m`, `table_z_base_m`, derived `table_z_world_m`),
- Cube geometry (`cube_side_m`, per-object specs),
- Camera intrinsics path + stream settings (`fps`, `resolution`, `focus`),
- Surveyed desk anchors (`0`, `6`), destination tag (`7`), and tag black-square sizes.

#### Export Joint Mapping to JSON & Introduce `RobotCalibrationBundle`
Move `joint_map`, `real_half_range_deg`, `rest_deg`, and `position_p_gain` out of hardcoded
`HardwareConfig` defaults into `data/calibration/joint_mapping.json` (versioned schema `v1`),
loaded alongside the other three calibration artifacts by `CalibrationBundleRepository`:

```python
@dataclass(frozen=True)
class RobotCalibrationBundle:
    """Validated snapshot of all physical calibrations required before training or hardware motion."""
    setup: PhysicalSetupConfig
    joint_mapping: JointMappingCalibration
    actuator: ActuatorCalibration
    gripper: GripperCalibration | None  # Required for live manipulation; optional for reach/sim-only
    camera: CameraIntrinsics | None     # Required for live vision

    def validate_consistency(self, *, require_live_vision: bool, require_gripper: bool) -> None:
        """Fail fast on cross-file mismatches before torque is enabled or training starts."""
        ...
```

**Startup cross-checks enforced by `validate_consistency()`:**
1. `actuator.p_gain == joint_mapping.position_p_gain` (prevents training or running with a
   stiffness calibration measured at a different servo `P_Coefficient`).
2. `abs(gripper.cube_width_mm - setup.cube_side_m * 1000.0) <= 0.5` (prevents using grasp
   thresholds calibrated for a different cube size).
3. `camera.width, camera.height == setup.resolution_width_height`.
4. All required calibration schemas match supported `SCHEMA_VERSION`s.

---

### 4.3 Unified Residual Control Loop & Backend Parity (PR 4)

#### Encapsulation & Protocol Cleanup
1. **Explicit `sync_to_pose(q_full: np.ndarray) -> RobotState`** on `MujocoSo101Backend`,
   `ServoEffectsBackend`, and `PerturbedBackend`. Removes direct mutation of `_command`,
   `_goal`, `_target`, `_inner_cmd`, `_queue`, `_pending`, `_prev_q` in
   `RealisticPickPlaceBackend.sync_to_pose()`.
2. **Public `JawIKSolver` methods:**
   - Pass `joint_limits: JointLimits | None = None` into `JawIKSolver.__init__()` instead of
     overwriting `self._solver._arm_range` externally.
   - Add `solve_nominal(xyz, q_seed, top_down=True)` instead of `super(JawIKSolver, solver).solve(...)`.
   - Expose `planner.tcp_pose(q)` so callers never access `self._planner._solver`.
3. **Unified `RobotBackend` protocol (Interface Segregation):**
   - `RobotBackend` (shared by sim and real): `reset()`, `apply_delta(delta_arm_rad)`,
     `set_gripper_rad(target_rad)` (rate-limited internally using backend's configured
     `max_gripper_step_rad`), `step()`, `joint_limits()`, `gripper_limits_rad()`, `close()`.
   - `HardwareCapabilities` (real/sim-bus only): `ramp_to()`, `latest_status()`,
     `gripper_pct_from_rad()`, `gripper_rad_from_pct()`, `last_loop_dt_s`.
   - `SimWorldBackend` (sim training only): `place_objects(...)`, `sync_to_pose(...)`,
     `object_poses()`, `grasp_state(object_id)`.

#### Single Shared `ResidualSegmentTracker` & `ResidualSafetyShield`
Extract the step computation currently duplicated in `SO101PickPlaceRealEnv.step()` and
`PhysicalPickPlaceRunner._follow_segment_rl()`:

```python
@dataclass(frozen=True)
class TrackingCommand:
    delta_arm_rad: np.ndarray
    raw_residual_rad: np.ndarray
    applied_residual_rad: np.ndarray   # After ResidualSafetyShield projection
    shield_alpha: float                # 1.0 if unclipped, < 1.0 if projected for clearance


class ResidualSafetyShield:
    """Binary-search scaling of residual into [0, 1] so rate-limited next q_cmd passes SafetyMonitor."""
    def project(self, q_ff: np.ndarray, q_cmd: np.ndarray, residual: np.ndarray, arm_rate_rad: float) -> tuple[np.ndarray, float]: ...


class ResidualSegmentTracker:
    """Shared 30 Hz step controller used identically by Gym training envs and physical runners."""
    def compute_step(
        self,
        *,
        state: RobotState,
        q_ref: np.ndarray,
        phase: str,
        phase_progress: float,
        is_grasped: bool,
        policy: ResidualPolicy | None,
    ) -> TrackingCommand: ...
```

**Sim2Real win:** During RL training, `SO101PickPlaceRealEnv` now executes the *exact* same
`ResidualSafetyShield` projection as hardware (and can still apply a smooth penalty proportional
to `1.0 - shield_alpha` so the policy learns to stay well inside safe margins without relying on
clipping). A dedicated unit test verifies bit-for-bit identical `delta_arm_rad` outputs given the
same state, waypoint, and policy.

---

### 4.4 Multi-Object World State, Multi-Cube Sim & Obstacle-Aware Planning (PR 5)

#### Multi-Object `SceneState` (Core + Perception)
Replace the single-cube `SceneEstimate(base_from_cube, base_from_destination, ...)` with a
generalized `SceneState` (retaining a small compatibility property/adapter during migration):

```python
@dataclass(frozen=True)
class ObjectSpec:
    """Known physical properties of a manipulable cube (or target)."""
    object_id: str                     # e.g., "blue_cube", "red_cube", "cube_0"
    side_m: float                      # 0.0254
    color_hsv: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None
    top_tag_id: int | None = None


@dataclass(frozen=True)
class DetectedObject:
    """One localized 3D object in robot_mount coordinates."""
    object_id: str
    pose: Pose                         # 3D object center in robot_mount frame
    side_m: float
    source: str                        # "apriltag_planar" | "cv_3d_silhouette"
    confidence: float
    yaw_mod90: bool = False
    stack_level: int = 0               # 0 = table, 1 = on top of 1 cube, etc.


@dataclass(frozen=True)
class SceneState:
    """All localized objects and named reference zones in one stationary capture."""
    objects: tuple[DetectedObject, ...]
    zones: Mapping[str, Pose]          # e.g., {"destination": Pose(...)}
    base_from_camera: Pose
    anchor_ids: tuple[int, ...]
    timestamp_s: float

    def object(self, object_id: str) -> DetectedObject: ...
    def other_objects(self, exclude_id: str) -> tuple[DetectedObject, ...]: ...
```

**Elevated-layer perception (needed for stacking verification & multi-level picking):**
- Extend `AprilTagCubeLocalizer` and `BlueCubeLocalizer` to accept a list of candidate support
  heights `z_levels = [table_z + k * side_m for k in range(max_stack_height)]` (or an explicit
  expected `stack_level` from prior task state).
- For AprilTag: intersect rays against `table_z + (k + 1) * side_m` and select the level whose
  reconstructed tag side length best matches `tag_black_m` (shape residual check naturally
  disambiguates Z height because a tag one cube higher projects ~8–10% larger at our oblique
  camera geometry).
- For multi-color CV (`MultiColorCubeLocalizer`): run HSV segmentation per configured
  `ObjectSpec` (e.g., blue, red, green/yellow cubes) and fit the 3D visible-face silhouette at
  each candidate height, returning all detected objects above `min_iou`.

#### Dynamic Multi-Cube MuJoCo Scene Builder (`backends/sim/grasp_model.py`)
Refactor `build_grasp_model()` so instead of mutating a single hardcoded `"cube"` body from
`so101.xml`, it builds a scene via `mujoco.MjSpec` with `N` named free-joint cube bodies
(`cube_0`, `cube_1`, ..., `cube_{N-1}`), each with configurable `side_m`, `mass_kg`, and RGBA
color. `MujocoSceneBackend` tracks per-object free-joint addresses and exposes:
- `place_objects(placements: Mapping[str, tuple[np.ndarray, float, float]])` (`xyz`, `yaw`, `mass_kg`),
- `object_state(object_id: str) -> ObjectState`,
- `grasp_state(object_id: str) -> GraspState`,
- `is_stacked_stable(top_id: str, bottom_id: str, xy_tol_m: float, speed_tol: float) -> bool`.

#### Obstacle-Aware `SafetyMonitor` & Generalized `MotionPlanner`
1. **Static Obstacle Registry on `SafetyMonitor`:**
   Add `ObstacleBox(center_world_m, half_extents_m, yaw_rad)` representing non-target cubes
   currently sitting on the desk/tower. `check_command(q, obstacles=..., held_cube_side_m=...)`
   checks:
   - Existing arm/finger collision geoms vs. `table_top_geom` (`>= table_clearance_m`), AND
   - Arm/finger geoms + optional swept bounding sphere/box of the **held cube** (attached at
     `pinch_forward(q)`) against every static `ObstacleBox` (excluding the support cube during
     the final vertical `lower` window directly above it).
2. **Primitive-Based `MotionPlanner` (replaces hardcoded `PlannedPickPlace`):**
   Replace the monolithic 6-segment `plan_full()` with composable primitives that accept
   **arbitrary 3D world poses** (not hardcoded `base_to_world_rest` tabletop Z):
   - `plan_hover(target_world_m, yaw_rad, q_start, open_rad, *, hover_clearance_m, obstacles)`
   - `plan_pick(cube_world_m, cube_yaw_rad, q_start, *, open_rad, grasp_rad, lift_height_m, obstacles) -> PickPlan`
   - `plan_place(start_world_m, start_axis, target_world_m, q_start, *, grasp_rad, open_rad, carry_z_world_m, retreat_clearance_m, obstacles) -> PlacePlan`
   - Preserve `plan_pick_place(...)` as a thin composition of `plan_pick` + `plan_place` that
     jointly selects the optimal 4-fold `wrist_roll` branch across both pick and place.

   Notice `carry_z_world_m`: for stacking cube #2 onto cube #1 (or cube #3 onto cube #2),
   `carry_z_world_m = max(pick_z, target_z) + carry_clearance_m` automatically clears the
   growing tower!

---

### 4.5 Composable Skills & Task Orchestrators (PRs 6–7)

Break the 660-line `PhysicalPickPlaceRunner` into four focused skills implementing a single
`Skill` protocol (`run(ctx: SkillContext) -> SkillOutcome`):

| Skill | Inputs | Responsibility | Outputs / Failure Mode |
| :--- | :--- | :--- | :--- |
| **`ParkSkill`** | `pose_deg`, `open_rad` | Smoothly ramp to unobstructed observation pose; reset anomaly continuity baseline. | `RobotState` |
| **`ObserveSkill`** | `required_objects: tuple[str, ...]` | Ensure parked, run `StationarySceneCapturer`, validate spread & required objects. | `StationarySceneResult` (`SceneState`) or `LocalizationError` |
| **`PickSkill`** | `target: DetectedObject`, `obstacles`, `policy` | Plan pick (4-branch `wrist_roll`), hover → settle → descend (classical or RL) → close → `PhysicalGraspGuard` confirm → lift. | `PickOutcome(held_object, lift_state, jaw_axis)` or `RecoverablePickFailure` |
| **`PlaceSkill`** | `target_world_m`, `support_z_world_m`, `held_object`, `obstacles`, `policy` | Plan cylindrical carry above `max(current_z, target_z) + clearance` → lower (guarded move or RL `lower_full`) → zero-stress relax → open jaw → vertical retreat. | `PlaceOutcome(retreat_state)` or `RecoverableSlipFailure` |

#### How Pick-and-Place and Stacking Share the Same Skills
- **`PickPlaceTask` (PR 6):**
  - Rung A: `Park → Observe → Hover → Park`
  - Rung B: `Park → Observe → Pick → Hold → Reverse-Lower → Release → Retreat → Park`
  - Rung C: `Park → Observe → Pick → Place(dest, table_z) → Park → Observe(verify ≤10 mm)`
- **`StackingTask` (PR 7):**
  - Given ordered `cube_ids = ("cube_0", "cube_1", "cube_2")` (where `cube_0` is the base):
  - **Rung A (Tower Hover):** `Park → Observe → Hover above base cube + N * cube_side_m → Park`.
  - **Rung B (2-Cube Stack):**
    1. `Park → Observe` (locate `cube_0` and `cube_1`).
    2. `Pick(cube_1, obstacles=[cube_0])`.
    3. `Place(target=cube_0.xy + [0, 0, table_z + 1.5 * side_m], support_z=table_z + side_m, obstacles=[cube_0])`.
    4. `Park → Observe` (verify `cube_1` sits within `xy_tol` of `cube_0` at `stack_level=1`).
  - **Rung C (3-Cube Stack):** Loop `level = 1, 2`, **re-observing after every placement** so
    `level 2` targets the *actual* measured XY center of `cube_1` (preventing error
    accumulation) and aborts cleanly if the tower shifted or toppled.

#### Stacking RL Environment (`SO101StackReal-v0`) & Training Considerations
- **Observation space:** Keeps the exact 139D hardware-observable structure from
  `RealPickPlaceObservationBuilder`, optionally extending context by `2` scalars:
  `target_stack_level` (normalized) and `z_above_support_m` (computed from encoder FK minus
  planned `support_z_world_m`) so the policy adapts its descent/touchdown stiffness when placing
  onto a rigid cube vs. the desk.
- **Reward shaping for stacking:**
  - Dense joint + 3D pinch tracking & smoothness penalties (identical to `SO101PickPlaceReal-v0`),
  - Strict **base-cube disturbance penalty** (penalize any lateral shift `> 2 mm` of the
    supporting cube during `lower`, `relax`, and `retreat`),
  - Terminal success requires: top cube released, `xy_error <= 6 mm` relative to base cube
    center, `z` resting at `table_z + (level + 0.5) * side_m ± 3 mm`, linear/angular velocity
    near zero after settling, and base cube upright/undisturbed.
- **Curriculum / Policy Reuse:** Start by validating zero-shot transfer of the existing
  pick-and-place residual policy on `descend`/`lift`/`carry`, and train a dedicated or
  fine-tuned stacking policy on `SO101StackReal-v0` with randomized base-cube positions and
  contact friction before running the paired nominal + DR Sim Acceptance Gate.

---

### 4.6 Multi-Task Plugin Architecture (`TaskRegistry`, Unified CLIs & Compatibility) (PRs 6–7)

The refactored stack supports **training and running multiple manipulation tasks side by side**
(`pick_place`, `stacking`, and any future task) through the exact same perception, planning,
safety, backend, skill, and RL infrastructure.

#### Task Plugin Contract (`core/protocols.py` + `app/registry.py`)
Each task under `tasks/<task_name>/` registers a frozen `TaskPlugin` entry in `app/registry.py`:

```python
@dataclass(frozen=True)
class TaskPlugin:
    """Self-contained registration for one manipulation task in the shared stack."""
    name: str                                               # e.g., "pick_place", "stacking"
    default_rl_config: Callable[[], BaseRLConfig]
    build_env_factory: Callable[..., Callable[[], gym.Env]] # Injects concrete sim backend/planner/tracker
    build_task: Callable[..., ManipulationTask]             # Injects shared SkillKit (Park/Observe/Pick/Place)
    default_trials_dir: Path                                # e.g., data/trials/pick_place
```

#### Clean `scripts/` Separation: Calibration vs. Runs vs. Tools
Right now `scripts/sim2real/collect/` mixes calibration (`calibrate_gripper.py`,
`calibrate_camera.py`, `sag_check.py`, `mirror_arm.py`, `pose_check.py`), utilities (`jog.py`),
and live inference runs (`run_physical_pick_place.py`, `run_policy_real.py`), and
`calibrate_camera.py` is duplicated under both `scripts/perception/` and
`scripts/sim2real/collect/`. We reorganize `scripts/` cleanly by operator intent:

```text
scripts/
├── calibration/                # All physical calibration & system-ID procedures (PR 3)
│   ├── camera.py               # Focus lock + ChArUco intrinsics (removes duplicate calibrate_camera.py)
│   ├── gripper.py              # Rung 0 passive + powered gripper calibration
│   ├── joints.py               # Joint mapping mirror / pose check -> data/calibration/joint_mapping.json
│   ├── sag.py                  # Phase 0 sag collection + offline stiffness/stiction fit
│   └── generate_tags.py        # Printable AprilTag / ChArUco tag sheet generator
├── runs/                       # All training, evaluation, and sim/live inference runs (PR 6–7)
│   ├── train.py                # Unified SAC training + paired acceptance gate (--task pick_place|stacking)
│   └── run_task.py             # Unified sim/live task runner (--task pick_place|stacking --rung a|b|c)
├── tools/                      # Operational utilities & offline diagnostics
│   ├── jog.py                  # Manual keyboard jogging
│   ├── replay_trials.py        # Open-loop sim2real dynamics replay against recorded trials
│   └── inspect_camera.py       # Live USB camera preview & stationary localization check
└── studies/                    # Quarantined legacy course/ablation scripts (PR 1)
```

#### Unified Multi-Task Run Commands (Plus Backward-Compatible Wrappers)
```bash
# Train any registered task with the same SAC + paired nominal/DR acceptance gate:
python3 scripts/runs/train.py --task pick_place --timesteps 100000 --run-dir models/pick_place/run1
python3 scripts/runs/train.py --task stacking   --timesteps 150000 --run-dir models/stacking/run1

# Run any registered task in sim dry-run or supervised live hardware:
python3 scripts/runs/run_task.py --task pick_place --rung c --sim  --policy models/pick_place/run1
python3 scripts/runs/run_task.py --task stacking   --rung b --live --policy models/stacking/run1
```

Existing entrypoints (`scripts/train_real_pick_place.py` and
`scripts/sim2real/collect/run_physical_pick_place.py`) remain as thin forwarding shims
delegating to `scripts/runs/` with `--task pick_place`, and `HOWTO.txt` is updated to the new
paths.

#### Multi-Task Safety & Artifact Compatibility Contracts
1. **Task-tagged checkpoints (`run_config.json`):** Record `"task": "<name>"` alongside
   `"obs_dim"` and `"schema"` in `run_config.json`. Existing pre-refactor checkpoints (such as
   `models/real_pick_place/sac_100k_v2_s0`) default to `"task": "pick_place"` when the field is
   absent. `PolicyRepository.load_policy(..., expected_task=..., allow_transfer=False)` fails
   fast on mismatched `obs_dim` or unintended cross-task loading, while explicitly allowing
   compatible zero-shot transfer (`allow_transfer=True`) when `obs_dim` matches.
2. **Task-partitioned trial logs:** `PhysicalTrialResult` records `task: str` and writes to
   `data/trials/<task>/<timestamp>_<rung>/trial.json` so paper benchmarks for pick-and-place
   and stacking never collide.
3. **Shared calibration, task-scoped object specs:** Both tasks consume the exact same
   `RobotCalibrationBundle` (joints, actuators, gripper, camera, desk height); only the object
   set (`1` blue cube vs. `N` labeled/colored cubes) and target height geometry come from the
   selected `TaskPlugin`.

---

### 4.7 Code Quality & TDD Standards Applied Across All PRs

Per `AGENTS.md`, every PR must satisfy:
1. **TDD workflow:** Write failing unit/integration tests for the new protocol, config, or
   behavior first, verify failure, implement cleanly, and verify green.
2. **Small, cohesive functions:** Target `< 25 lines` per function; extract helpers instead of
   deep nesting; full class and function docstrings.
3. **Strong typing & no magic numbers:** Frozen dataclasses (or Pydantic models for JSON
   artifact/config boundaries) with `__post_init__` validation; all physical tolerances and
   thresholds in domain configs.
4. **Automated quality gates:**
   - `pytest` (all unit, architecture-boundary, and sim-parity tests pass),
   - `ruff check` (import order, unused code, complexity cap `C901`),
   - `--sim` dry-run smoke test of the full CLI runner,
   - Document any sim2real dynamics or stacking contact discoveries in `reports/findings/`.
