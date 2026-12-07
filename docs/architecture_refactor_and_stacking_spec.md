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
5. **Generalize perception, world modeling, simulation, and planning from one cube to many objects.**
   Upgrade the single-cube `SceneEstimate` into a stateless `SceneObservation` plus a stateful
   `WorldModel` / `CollisionScene`, allow MuJoCo to spawn multiple cubes dynamically (backing
   both RL training and closed-loop `--sim` SIL runs), and upgrade the planner and safety
   monitor to handle arbitrary 3D target heights, joint `wrist_roll`/yaw planning, and static
   tower obstacles.
6. **Refactor execution into composable skills and build cube stacking.** Break the 660-line
   `PhysicalPickPlaceRunner` into independent `Observe`, `Pick`, `Place`, and `Park` skills.
   Express pick-and-place as a 1-step composition of those skills, then build the multi-cube
   stacking task, Gym environment, and physical runner on top of the same building blocks.

### Target Architecture (Pragmatic Layered DAG + Dependency Inversion)

We combine a **strict downward-only DAG** with **Dependency Inversion (DIP)** and constructor
**Dependency Injection (DI)** where hardware/sim portability matters most:
- Every shared data structure and interface ("port" `Protocol`) lives in Layer 0 (`core/`).
- Every subsystem in Layer 2 (`calibration/`, `safety/`, `perception/`, `planning/`,
  `control/`, `backends/`) is an **isolated adapter** that depends **only** on `core/` (and
  `kinematics/` where MuJoCo geometry is needed)—**zero sibling imports**.
- **Hardware-portable orchestration (`tasks/skills/`, task state machines) and RL training
  (`rl/`) depend only on `core/` protocols**, never on concrete sim or hardware classes.
- **Simulation-only Gym environments (`tasks/*/env.py`)** accept optional injected adapters
  for testing, while Pragmatically defaulting to concrete Layer 2 MuJoCo adapters (strictly
  downward imports, zero cycles, and naturally picklable for SB3 `SubprocVecEnv` workers).
- One dedicated **Composition Root** (`app/` + thin CLI `scripts/`) instantiates concrete
  adapters (e.g., physics-backed MuJoCo SIL vs. LeRobot hardware, AprilTag vs. Multi-Color CV,
  Pick-and-Place vs. Stacking) and injects them via constructors.

```mermaid
flowchart TB
    L4["Layer 4: Composition Root & Entrypoints<br/>app/ (DI wiring & picklable env factories) · scripts/ (thin CLIs)"]
    subgraph L3 ["Layer 3: Orchestration & Learning"]
        direction LR
        T_PORT["tasks/skills/ & task runners<br/>(Protocols Only)"]
        T_ENV["tasks/*/env.py<br/>(Gym Envs — optional DI + Layer 2 sim defaults)"]
        RL["rl/<br/>(SAC trainer, eval gate — Protocols Only)"]
    end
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
    L0["Layer 0: Core Domain Types & Port Protocols (Pure Python + NumPy)<br/>core/ (FramePose, WorldModel, CollisionScene, calibration models, all Protocols)"]

    L4 -->|"instantiates & wires"| L3
    L4 -->|"instantiates & injects"| L2
    T_PORT -->|"protocols only"| L0
    RL -->|"protocols only"| L0
    T_ENV -->|"downward sim defaults"| L2
    T_ENV --> L0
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
and safe to merge without leaving the robot or test suite broken. We cut active pick-and-place
cleanly over to the new architecture (no parallel legacy runtime shims inside `src/`).

| PR | Title | Plain-English Goal | Key Risk Mitigated | Verification Gate |
| :--- | :--- | :--- | :--- | :--- |
| **PR 1** | Quarantine Legacy Stacks & Enforce Tooling | Isolate *strictly legacy* stacks (`pick_place/` mass study, `SO101PickPlace-v1`, unused `control/`, older reach/pick-lift studies) into `studies/`—leaving 100% of active pick-and-place sim training, real inference, calibration, and replay untouched; configure `ruff` rules. | Confusion from duplicate classes and dead code without risking regression in the working pick-and-place stack. | Full `pytest` green; `--sim --rung a` smoke run + `train_real_pick_place.py --eval-only` pass unchanged. |
| **PR 2** | Layered `core/` & `safety/` + Architecture Test | Extract `core/` (`FramePose`, domain types, `WorldModel` / `CollisionScene` models, calibration models, complete port protocols including `JointBus`, `Clock`, `ForwardKinematics`, `TimeScaler`, `AbortToken`) and `safety/` (`SafetyMonitor`), fix encapsulation leaks, introduce `app/`, and add an AST layer-boundary pytest. | Circular imports across 9 package pairs; `base` vs. `world` frame mixups; hidden private-attribute mutation. | `test_architecture_boundaries.py` passes (0 cycles, 0 Layer 2 sibling imports); full `pytest` green. |
| **PR 3** | Domain Configs, Unified `CalibrationBundle` & `scripts/calibration/` | Split `config.py` by domain, export joint mapping to JSON, migrate `actuator_calibration.json` to schema v1 with explicit `position_p_gain`, unify `physical_setup.json` parsing, cross-validate all 4 calibrations + record SHA-256 provenance at startup, and consolidate calibration CLIs under `scripts/calibration/`. | Silent sim/real drift (mismatched P-gain, cube size, or table height) and unreproducible paper artifacts. | New cross-validation unit tests pass; `--sim` & `--live` Rung A hover verified. |
| **PR 4** | Unified Control Loop & Backend Interface Parity | Share `ResidualSegmentTracker` + `ResidualSafetyShield` between `SO101PickPlaceRealEnv` (backed by a **separate nominal, unjittered `MjModel`**) and `PhysicalPickPlaceRunner`; unify sim/real `set_gripper_rad` and `sync_to_pose`. | Sim2real mismatch in residual projection, rate limiting, and privileged table-jitter leakage into the sim shield. | Bit-for-bit action equivalence test (env vs. runner); existing SAC checkpoint passes sim acceptance gate. |
| **PR 5** | Multi-Object `SceneObservation`, `WorldModel`, Multi-Cube Sim & Obstacle-Aware Planning | Separate stateless `SceneObservation` (with optional `WorldModel` prior hook) from stateful `WorldModel` + shared `CollisionScene` on `SafetyMonitor`, add multi-cube `MjSpec` sim builder, and add joint `TransferPlan` + primitive motion planners with optional target yaw & obstacle clearance. | Tabletop-only and single-cube hardcoding; `SafetyMonitor` / backend blindness to standing towers and held cubes; `wrist_roll` limit failures mid-carry. | Multi-cube perception tests, multi-cube sim contact tests, and obstacle/yaw-aware planner tests pass. |
| **PR 6** | Composable Skills, Cooperative E-Stop, Physics SIL `--sim` & `TaskRegistry` | Replace `PhysicalPickPlaceRunner` monolith with `ObserveSkill`, `PickSkill`, `PlaceSkill`, `ParkSkill`, `PickPlaceTask`, cooperative `AbortToken` (`q` + `SIGINT`/`SIGTERM`), physics-backed `--sim` SIL (`MujocoSceneBackend` + `SimSceneObserver`), `TaskRegistry`, and unified `scripts/runs/` CLIs. | Duplicating state-machine/CLI boilerplate; unsafe mid-USB aborts; kinematics-only `--sim` unable to test Rung B/C. | All runner tests + closed-loop `--sim --rung c` SIL + live Rung C pick-and-place trial pass with zero regression. |
| **PR 7** | Multi-Cube Stacking Task, RL Env & Physical Ladder | Register `stacking` plugin in `TaskRegistry` (`StackingTask`, `WorldModel`-guided elevated-layer perception, `SO101StackReal-v0` on shared 139D obs contract), sharing `train.py` & `run_task.py` alongside `pick_place`. | Knocking over base cube, cumulative XY drift across stack layers, or breaking pick-and-place training/inference. | Both `--task pick_place` and `--task stacking` acceptance gates + `--sim --task stacking` SIL pass; supervised `--live` 2-cube stack succeeds. |

---

## 4. Technical Details

### 4.1 Target Package Layout & Strict Dependency DAG (PRs 1–2)

```text
src/rbe_501_so101/
├── core/                       # Layer 0 — Pure Python + NumPy ONLY (no MuJoCo, OpenCV, SB3, LeRobot)
│   ├── geometry.py             # Pose, FrameId (WORLD/ROBOT_MOUNT/CAMERA), FramePose, FrameConverter, rotation helpers
│   ├── types.py                # RobotState, JointLimits, DetectedObject, SceneObservation, WorldModel, CollisionScene, ObstacleBox, PlannedSegment, TransferPlan, EpisodeMetrics
│   ├── calibration_models.py   # Frozen data models: PhysicalSetupConfig, CameraIntrinsics, JointMappingCalibration, ActuatorCalibration, GripperCalibration, RobotCalibrationBundle (with SHA-256 provenance)
│   ├── protocols.py            # Port protocols: JointBus, Clock, ForwardKinematics, TimeScaler, AbortToken, RobotBackend, SimWorldBackend, HardwareCapabilities, SafetyChecker, CollisionScenePort, ResidualShield, SceneObserver, MotionPlanner, SegmentTracker, GraspGuard, AnomalyDetector, ResidualPolicy, Skill, CalibrationSource, TrialRepository, PolicyRepository
│   └── config.py               # Project path resolution, shared physical constants
├── kinematics/                 # Layer 1 — MuJoCo kinematics & static mechanics
│   ├── model_indices.py        # ModelIndices, load_sim_model, table_clearance_z (moved from envs/)
│   ├── ik.py, pinch_ik.py, oracle_jaw_ik.py  # Public joint-limit & nominal-solve APIs (no _arm_range hacks)
│   └── gravity.py              # GravityTorqueModel + compensate() (moved from control/aligned_pick_lift.py)
├── calibration/                # Layer 2 — Calibration repositories, sag analysis & replay (NO sibling imports)
│   ├── bundle.py               # CalibrationBundleRepository (loads, cross-validates & hashes all 4 JSON calibrations)
│   ├── camera.py               # CameraCalibrationRepository (JSON persistence -> core.CameraIntrinsics)
│   ├── joint_mapping.py        # JointMap + JSON repository (replaces hardcoded HardwareConfig.joint_map)
│   ├── actuator.py             # ActuatorCalibrationRepository + sag fitting (schema v1 + position_p_gain)
│   ├── gripper.py              # GripperCalibrationRepository (Rung 0; uses core.JointBus & core.Clock)
│   ├── setup.py                # Single verified parser for configs/vision/physical_setup.json
│   └── replay.py               # Open-loop trial replay system-ID (injects SimWorldBackend & TrialRepository protocols)
├── safety/                     # Layer 2 — Pure geometric & runtime safety (NO sibling imports)
│   ├── monitor.py              # SafetyMonitor implementing SafetyChecker + live CollisionScene (table + obstacles + held cube), SafetyAbort
│   ├── shield.py               # ResidualSafetyShield implementing ResidualShield (binary-search alpha projection)
│   ├── abort.py                # Cooperative AbortToken implementations (Keyboard + SIGINT/SIGTERM for live; NoOp for sim/tests)
│   └── anomalies.py            # RuntimeAnomalyDetector implementing AnomalyDetector
├── perception/                 # Layer 2 — Camera, tags, CV, stationary capture (injects core.CameraIntrinsics & PhysicalSetupConfig)
│   ├── config.py               # CubeCvConfig, CubeDetectorMode, StationaryCaptureConfig
│   ├── camera.py, usb_camera.py, charuco.py, detection.py, anchors.py, planar.py
│   ├── object_localizer.py     # MultiObjectLocalizer + AprilTag / MultiColorCubeCV / Fallback
│   ├── stationary_capture.py   # StationarySceneCapturer implementing SceneObserver (accepts optional WorldModel prior) -> SceneObservation
│   └── sim_observer.py         # SimSceneObserver reading live object poses from SimWorldBackend for physics-backed `--sim` SIL
├── planning/                   # Layer 2 — Generic primitive & joint-transfer planning (injects SafetyChecker & kp)
│   ├── config.py               # PlannerConfig
│   ├── paths.py, time_scaling.py, types.py
│   └── planner.py              # MotionPlanner (plan_hover, plan_pick, plan_place, plan_transfer with 4-branch wrist_roll & optional target yaw)
├── control/                    # Layer 2 — Shared real-time tracking & guards (injects ResidualShield & GripperCalibration)
│   ├── residual_tracker.py     # ResidualSegmentTracker + RealPickPlaceObservationBuilder (shared 139D contract)
│   └── guards.py               # PhysicalGraspGuard, GuardedLoweringController
├── backends/                   # Layer 2 — Concrete sim & physical backends (injects SafetyChecker, JointMapper & AbortToken)
│   ├── sim/                    # MujocoSceneBackend, GraspModelBuilder (N cubes), ServoEffects, Perturbed, RealisticBackend
│   └── real/                   # LeRobotJointBus, SimJointBus, LeRobotSo101Backend, Clock
├── tasks/                      # Layer 3 — Hardware-portable skills/tasks (protocols only) + Gym envs (optional DI + Layer 2 sim defaults)
│   ├── skills/                 # ObserveSkill, PickSkill, PlaceSkill, ParkSkill, SkillContext (core/ PROTOCOLS ONLY)
│   ├── pick_place/             # PickPlaceTask (core/ only), SO101PickPlaceRealEnv (Gym env), TrialArtifactRepository
│   └── stacking/               # StackingTask (core/ only), SO101StackRealEnv (Gym env)
├── rl/                         # Layer 3 — Task-agnostic SAC training, eval gate & SB3 policy adapter (core/ PROTOCOLS ONLY)
│   ├── config.py               # RL/train/gate configs
│   ├── policy_repo.py          # PolicyRepository, SB3ResidualPolicy (implements core.ResidualPolicy)
│   └── train.py                # Generic SAC trainer + paired nominal/DR acceptance gate (injects picklable env_factory)
├── app/                        # Layer 4 — Composition Root (wires concrete adapters for runs & Gym factories)
│   ├── registry.py             # TaskRegistry mapping task name ("pick_place", "stacking") -> TaskPlugin
│   ├── wiring.py               # build_task_runner(task, mode="sim"|"live", ...) — wires physics-backed SIL in --sim and LeRobot in --live
│   └── envs.py                 # Picklable SubprocVecEnv-safe env factories: make_pick_place_env(...), make_stacking_env(...)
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
    "core":          frozenset(),
    # Layer 1: Robot geometry & static mechanics
    "kinematics":    frozenset({"core"}),
    # Layer 2: Independent adapters/subsystems (ZERO sibling imports!)
    "calibration":   frozenset({"core", "kinematics"}),
    "safety":        frozenset({"core", "kinematics"}),
    "perception":    frozenset({"core"}),
    "planning":      frozenset({"core", "kinematics"}),
    "control":       frozenset({"core", "kinematics"}),
    "backends":      frozenset({"core", "kinematics"}),
    # Layer 3: Hardware-portable skills/tasks & RL are protocol-only;
    #          simulation-only Gym env modules (tasks/*/env.py) may use downward Layer 2 sim defaults.
    "tasks.skills":  frozenset({"core"}),
    "tasks.runner":  frozenset({"core", "tasks.skills"}),  # PickPlaceTask, StackingTask
    "tasks.envs":    frozenset({"core", "kinematics", "safety", "planning", "control", "backends"}),
    "rl":            frozenset({"core"}),
    # Layer 4: Composition Root — wires concrete adapters via constructor DI
    "app":           frozenset({"core", "kinematics", "calibration", "safety", "perception", "planning", "control", "backends", "tasks", "rl"}),
}
```

Additionally enforce that `core/` never imports third-party heavy frameworks (`mujoco`, `cv2`, `torch`, `stable_baselines3`, `lerobot`), and that `core/geometry.py` tags poses with an explicit `FrameId` (`WORLD`, `ROBOT_MOUNT`, `CAMERA`) via `FramePose` / `FrameConverter` so `base` vs. `world` frame mixups are caught at the boundary.

#### Constructor Dependency Injection in Action (`app/wiring.py` & `app/envs.py`)
Because every Layer 2 adapter, every skill, and every task runner accepts its collaborators as
`core/` protocols via `__init__`, swapping between physics-backed `--sim` SIL vs. `--live`,
classical vs. RL, AprilTag vs. multi-color CV, or pick-and-place vs. stacking happens in
**one** wiring file without modifying any task, planner, or control code:

```python
# Conceptual Composition Root wiring (app/wiring.py)
bundle = CalibrationBundleRepository(paths).load(require_live_vision=live, require_gripper=True)
abort = build_live_abort_token() if live else NoOpAbortToken()
safety = SafetyMonitor(nominal_model, ids, sim_cfg, safety_cfg)  # owns live CollisionScene
shield = ResidualSafetyShield(safety)
planner = PhysicalTrajectoryPlanner(nominal_model, ids, safety=safety, kp=bundle.actuator.kp, ...)
tracker = ResidualSegmentTracker(fk=planner, gravity=gravity, shield=shield, obs_builder=obs_builder)

if live:
    backend = build_real_backend(bundle, safety, abort=abort)
    observer = build_usb_observer(bundle, mode)
else:
    # Physics-backed SIL (PR 5–6): multi-cube MuJoCo + calibrated servo effects + live SimSceneObserver
    sim_world = build_realistic_scene_backend(bundle, task_spec.objects)
    backend = build_sim_bus_backend(sim_world, bundle, safety, abort=abort)
    observer = SimSceneObserver(sim_world, bundle.setup)

skills = SkillKit(
    park=ParkSkill(backend, anomalies),
    observe=ObserveSkill(observer, park_skill),
    pick=PickSkill(backend, planner, tracker, grasp_guard, policy),
    place=PlaceSkill(backend, planner, tracker, lowering_ctrl, policy),
)
task = StackingTask(skills, planner, safety, cfg) if task_name == "stacking" else PickPlaceTask(skills, planner, safety, cfg)
```

For RL training, `app/envs.py` exposes **top-level picklable factory callables** (safe for SB3
`SubprocVecEnv`, which instantiates MuJoCo `MjModel`/`MjData` *inside* each worker process
rather than closing over non-picklable C objects) and passes them into the task-agnostic
`rl/train.py`. Each Gym env accepts optional injected adapters for unit tests while defaulting
to concrete Layer 2 MuJoCo adapters—always giving its `SafetyMonitor` / `ResidualSafetyShield`
a **separate nominal (unjittered) `MjModel`** (never `backend.model`) so sim training never
receives privileged knowledge of randomized table-Z jitter.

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
- Surveyed desk anchors (`0`, `6`), optional destination tag (`7`), and tag black-square sizes.

#### Export Joint Mapping to JSON, Migrate Actuator Schema & Introduce `RobotCalibrationBundle`
Move `joint_map`, `real_half_range_deg`, `rest_deg`, and `position_p_gain` out of hardcoded
`HardwareConfig` defaults into `data/calibration/joint_mapping.json` (versioned schema `v1`).
Update `data/calibration/actuator_calibration.json` (and `scripts/calibration/sag.py`) cleanly
to schema `v1` with an explicit `position_p_gain` field—cutting active code directly over to the
unified schema without maintaining legacy loaders. All four calibration artifacts are loaded
together by `CalibrationBundleRepository`:

```python
@dataclass(frozen=True)
class CalibrationProvenance:
    """Reproducibility metadata stamped into every trial.json and run_config.json."""
    git_commit: str
    file_sha256: Mapping[str, str]     # setup, joint_mapping, actuator, gripper, camera hashes


@dataclass(frozen=True)
class RobotCalibrationBundle:
    """Validated snapshot of all physical calibrations required before training or hardware motion."""
    setup: PhysicalSetupConfig
    joint_mapping: JointMappingCalibration
    actuator: ActuatorCalibration
    gripper: GripperCalibration | None  # Required for live manipulation; optional for reach/sim-only
    camera: CameraIntrinsics | None     # Required for live vision
    provenance: CalibrationProvenance

    def validate_consistency(self, *, require_live_vision: bool, require_gripper: bool) -> None:
        """Fail fast on cross-file mismatches before torque is enabled or training starts."""
        ...
```

**Startup cross-checks enforced by `validate_consistency()`:**
1. `actuator.position_p_gain == joint_mapping.position_p_gain` (prevents training or running with a
   stiffness calibration measured at a different servo `P_Coefficient`).
2. `abs(gripper.cube_width_mm - setup.cube_side_m * 1000.0) <= 0.5` (prevents using grasp
   thresholds calibrated for a different cube size).
3. `camera.width, camera.height == setup.resolution_width_height`.
4. All required calibration schemas match supported `SCHEMA_VERSION`s (`v1`).

---

### 4.3 Unified Residual Control Loop, Cooperative E-Stop & Backend Parity (PR 4)

#### Encapsulation, Cooperative E-Stop & Protocol Cleanup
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
   - `SimWorldBackend` (sim training & SIL): `place_objects(...)`, `sync_to_pose(...)`,
     `object_poses()`, `grasp_state(object_id)`.
4. **Cooperative E-Stop (`AbortToken`):**
   - Define `AbortToken.check() -> None` (raising `SafetyAbort`) in `core/protocols.py`.
   - In `--live`, wire a token backed by non-blocking keyboard abort (`q` via `operator.py`)
     plus a `SIGINT`/`SIGTERM` signal handler so operator aborts trigger controlled shutdown
     instead of interrupting mid-USB serial writes with torque active.
   - Check `abort.check()` inside `LeRobotSo101Backend.step()` and `ramp_to()` (protecting all
     motion automatically) AND carry `abort` on `SkillContext` (protecting stationary captures
     and waits).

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
`ResidualSafetyShield` projection as hardware, backed by a **separate nominal (unjittered)
`MjModel`** so the shield never leaks randomized `table_z_offset_m` into training (and can apply
a smooth penalty proportional to `1.0 - shield_alpha` so the policy learns to stay inside safe
margins without relying on clipping). A dedicated unit test verifies bit-for-bit identical
`delta_arm_rad` outputs given the same state, waypoint, and policy.

---

### 4.4 Multi-Object World Model, Live `CollisionScene`, Multi-Cube Sim & Obstacle-Aware Planning (PR 5)

#### Stateless `SceneObservation` vs. Stateful `WorldModel` (Core + Perception)
Separate **stateless single-capture perception** (`SceneObservation`) from **stateful task
tracking** (`WorldModel`). Replace the single-cube `SceneEstimate` cleanly with:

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
    """One localized 3D object with explicit coordinate frame provenance."""
    object_id: str
    pose: FramePose                    # 3D object center (frame=FrameId.ROBOT_MOUNT)
    side_m: float
    source: str                        # "apriltag_planar" | "cv_3d_silhouette" | "sim_ground_truth"
    confidence: float
    yaw_mod90: bool = False
    stack_level: int = 0               # 0 = table, 1 = on top of 1 cube, etc.


@dataclass(frozen=True)
class SceneObservation:
    """Stateless output of one stationary capture (camera or SimSceneObserver)."""
    objects: tuple[DetectedObject, ...]
    zones: Mapping[str, FramePose]     # Optional named zones, e.g., {"destination": FramePose(...)}
    base_from_camera: FramePose
    anchor_ids: tuple[int, ...]
    timestamp_s: float

    def object(self, object_id: str) -> DetectedObject: ...


class ObjectStatus(StrEnum):
    ON_TABLE = "on_table"
    IN_HAND = "in_hand"
    STACKED = "stacked"
    OCCLUDED = "occluded"


@dataclass(frozen=True)
class WorldModel:
    """Stateful task-level belief over all objects (updated on Observe, Pick, and Place)."""
    objects: Mapping[str, TrackedObject]
    held_object_id: str | None = None

    def with_observation(self, obs: SceneObservation) -> WorldModel: ...
    def mark_picked(self, object_id: str) -> WorldModel: ...
    def mark_placed(self, object_id: str, pose: FramePose, *, support_id: str | None) -> WorldModel: ...
    def to_collision_scene(self, *, exempt_object_ids: frozenset[str] = frozenset()) -> CollisionScene: ...
```

**Elevated-layer perception (guided by `WorldModel` prior):**
- `SceneObserver.capture(prior: WorldModel | None = None) -> StationarySceneResult` accepts an
  optional world-model prior so elevated-layer localization (`stack_level >= 1`) can leverage
  known base-cube support footprints rather than relying solely on unconstrained monocular
  scale disambiguation.
- Make desk destination Tag 7 optional in `PlanarLocalizer` (required by `PickPlaceTask`, not
  by `StackingTask`).
- Extend `AprilTagCubeLocalizer` and `MultiColorCubeLocalizer` to support multiple `ObjectSpec`
  entries at candidate support heights `table_z + k * side_m` (up to `max_stack_height`).

#### Dynamic Multi-Cube MuJoCo Scene Builder & `SimSceneObserver` (`backends/sim/` + `perception/`)
Refactor `build_grasp_model()` so instead of mutating a single hardcoded `"cube"` body from
`so101.xml`, it builds a scene via `mujoco.MjSpec` with `N` named free-joint cube bodies
(`cube_0`, `cube_1`, ..., `cube_{N-1}`), each with configurable `side_m`, `mass_kg`, and RGBA
color. `MujocoSceneBackend` tracks per-object free-joint addresses and exposes:
- `place_objects(placements: Mapping[str, tuple[np.ndarray, float, float]])` (`xyz`, `yaw`, `mass_kg`),
- `object_state(object_id: str) -> ObjectState`,
- `grasp_state(object_id: str) -> GraspState`,
- `is_stacked_stable(top_id: str, bottom_id: str, xy_tol_m: float, speed_tol: float) -> bool`.

Pair `MujocoSceneBackend` with `SimSceneObserver` (implementing `SceneObserver` by reading
live object poses from `SimWorldBackend` with optional Gaussian observation noise), so `--sim`
mode in `app/wiring.py` runs true closed-loop physics software-in-the-loop (SIL) for Rung A/B/C
pick-and-place and multi-cube stacking.

#### Live `CollisionScene` on `SafetyMonitor` & Joint-Transfer `MotionPlanner`
1. **Live `CollisionScene` Owned by `SafetyMonitor`:**
   Instead of passing `obstacles` only at planning time, `SafetyMonitor` holds an updatable
   `CollisionScene(static_obstacles: tuple[ObstacleBox, ...], held_object: HeldObjectSpec | None,
   exempt_ids: frozenset[str])` updated via `safety.set_collision_scene(world.to_collision_scene(...))`
   on every `Observe`, `Pick`, and `Place` transition.
   - Because `LeRobotSo101Backend._send()`, `ramp_to()`, and `_shutdown()` all call
     `self._safety.check_command(q)`, **every physical and simulated motion is automatically
     checked against standing towers and the held cube** without bloating `RobotBackend`.
   - `SafetyMonitor` checks arm/finger geoms vs. `table_top_geom` (`>= table_clearance_m`), AND
     arm/finger geoms + attached held-cube geometry against every active `ObstacleBox`
     (exempting the designated support cube during the final vertical `lower`/`relax`/`release`/`retreat`
     window directly above it).
2. **Primitive + Joint-Transfer `MotionPlanner` (replaces hardcoded `PlannedPickPlace`):**
   Replace the tabletop-only `plan_full()` with arbitrary-3D-pose primitives **and** a joint
   transfer planner:
   - `plan_hover(target_world_m, yaw_rad, q_start, open_rad, *, hover_clearance_m) -> PlannedSegment`
   - `plan_pick(cube_world_m, cube_yaw_rad, q_start, *, open_rad, grasp_rad, lift_height_m, placement_hint=None) -> PickPlan`
   - `plan_place(start_world_m, start_axis, target_world_m, q_start, *, grasp_rad, open_rad, carry_z_world_m, retreat_clearance_m, target_yaw_rad=None) -> PlacePlan`
   - `plan_transfer(cube_pose, target_pose, q_start, *, open_rad, grasp_rad, carry_z_world_m, target_yaw_rad=None) -> TransferPlan`
     — jointly evaluates all 4 symmetric `wrist_roll` branches across `pick + carry + place`
     (with optional `target_yaw_rad` mod 90° for cube-on-cube face alignment) so feasibility and
     `wrist_roll` joint-limit margin are verified **before** the arm ever grasps a cube.

   Notice `carry_z_world_m`: for stacking cube #2 onto cube #1 (or cube #3 onto cube #2),
   `carry_z_world_m = max(pick_z, target_z) + carry_clearance_m` automatically clears the
   growing tower!

---

### 4.5 Composable Skills & Task Orchestrators (PRs 6–7)

Break the 660-line `PhysicalPickPlaceRunner` into four focused skills implementing a single
`Skill` protocol (`run(ctx: SkillContext) -> SkillOutcome`). `SkillContext` carries shared
mutable trial state: `world: WorldModel`, `collision_scene: CollisionScenePort`, `abort: AbortToken`,
and trial telemetry buffers.

| Skill | Inputs | Responsibility | Outputs / Failure Mode |
| :--- | :--- | :--- | :--- |
| **`ParkSkill`** | `pose_deg`, `open_rad` | Smoothly move to unobstructed observation pose (checking `abort` and `CollisionScene`); reset anomaly continuity baseline. | `RobotState` |
| **`ObserveSkill`** | `required_objects: tuple[str, ...]` | Ensure parked, check `abort`, run `SceneObserver.capture(prior=ctx.world)`, update `ctx.world` & `ctx.collision_scene`, validate spread & required objects. | `StationarySceneResult` (`SceneObservation`) or `LocalizationError` |
| **`PickSkill`** | `target: DetectedObject`, `policy`, optional `plan: PickPlan` or `placement_hint` | Execute pre-validated `PickPlan` from `TransferPlan` (or plan standalone for Rung B with optional `placement_hint`): hover → settle → descend (classical or RL) → close → `PhysicalGraspGuard` confirm → update `ctx.world.mark_picked()` & `CollisionScene` → lift. | `PickOutcome(held_object, lift_state, jaw_axis)` or `RecoverablePickFailure` |
| **`PlaceSkill`** | `target_pose`, `support_z_world_m`, `held_object`, `policy`, optional `plan: PlacePlan` | Execute pre-validated `PlacePlan` (or plan from `lift_state`): cylindrical carry above `max(current_z, target_z) + clearance` → exempt support cube in `CollisionScene` → lower (guarded move or RL `lower_full`) → zero-stress relax → open jaw → vertical retreat → update `ctx.world.mark_placed()` & `CollisionScene`. | `PlaceOutcome(retreat_state)` or `RecoverableSlipFailure` |

#### How Pick-and-Place and Stacking Share the Same Skills
- **`PickPlaceTask` (PR 6):**
  - Rung A: `Park → Observe → Hover → Park`
  - Rung B: `Park → Observe → Pick(standalone) → Hold → Reverse-Lower → Release → Retreat → Park`
  - Rung C: `Park → Observe → plan_transfer(cube, dest) → Pick(plan.pick) → Place(plan.place) → Park → Observe(verify ≤10 mm)`
- **`StackingTask` (PR 7):**
  - Given ordered `cube_ids = ("cube_0", "cube_1", "cube_2")` (where `cube_0` is the base):
  - **Rung A (Tower Hover):** `Park → Observe → Hover above base cube + N * cube_side_m → Park`.
  - **Rung B (2-Cube Stack):**
    1. `Park → Observe` (locate `cube_0` and `cube_1`; sync `WorldModel` & `CollisionScene`).
    2. `plan = planner.plan_transfer(cube_1, target=cube_0.xy + [0, 0, table_z + 1.5 * side_m], target_yaw_rad=cube_0.yaw, ...)`.
    3. `Pick(cube_1, plan=plan.pick)` → `Place(plan=plan.place, support_z=table_z + side_m, support_id="cube_0")`.
    4. `Park → Observe(prior=ctx.world)` (verify `cube_1` sits within `xy_tol` of `cube_0` at `stack_level=1`).
  - **Rung C (3-Cube Stack):** Loop `level = 1, 2`, **re-observing after every placement** so
    `level 2` plans against the *actual* measured XY/yaw of `cube_1` (keeping the combined tower
    center of mass inside `cube_0`'s support polygon) and aborts cleanly if the tower shifted or
    toppled.

#### Stacking RL Environment (`SO101StackReal-v0`) & Training Considerations
- **Shared 139D observation contract (canonical default):** `SO101StackReal-v0` keeps the exact
  **139D hardware-observable observation contract** from `RealPickPlaceObservationBuilder` as its
  default (`obs_schema="real_pick_place_v1"`), because `qpos`, `q_ref - qpos`, `p_ref - p_act`,
  and `phase_progress` already encode height and descent progress. This enables true zero-shot
  transfer and direct SAC fine-tuning from `pick_place` checkpoints. An extended **141D** variant
  (`obs_schema="stack_v1"`, adding `target_stack_level` and `z_above_support_m`) is supported as
  an explicit opt-in training-from-scratch ablation.
- **Nominal shield isolation:** Just like `SO101PickPlaceReal-v0`, `SO101StackReal-v0` constructs
  its `SafetyMonitor` / `ResidualSafetyShield` on a **separate nominal (unjittered) `MjModel`**,
  never on `backend.model`.
- **Reward shaping for stacking:**
  - Dense joint + 3D pinch tracking & smoothness penalties (identical to `SO101PickPlaceReal-v0`),
  - Strict **base-cube disturbance penalty** (penalize any lateral shift `> 2 mm` of the
    supporting cube during `lower`, `relax`, and `retreat`),
  - Terminal success requires: top cube released, `xy_error <= 6 mm` relative to base cube
    center, `z` resting at `table_z + (level + 0.5) * side_m ± 3 mm`, linear/angular velocity
    near zero after settling, and base cube upright/undisturbed.
- **Curriculum / Policy Reuse:** Start by validating zero-shot transfer of the 139D pick-and-place
  residual policy on `SO101StackReal-v0`, then fine-tune (or train dedicated 139D / opt-in 141D
  policies) with randomized base-cube positions, perception noise, and cube-on-cube contact
  friction before running the paired nominal + DR Sim Acceptance Gate.

---

### 4.6 Multi-Task Plugin Architecture (`TaskRegistry`, Unified CLIs & Provenance) (PRs 6–7)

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
    build_env_factory: Callable[..., Callable[[], gym.Env]] # Returns SubprocVecEnv-picklable factory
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
│   ├── sag.py                  # Phase 0 sag collection + offline stiffness/stiction fit (schema v1 + position_p_gain)
│   └── generate_tags.py        # Printable AprilTag / ChArUco tag sheet generator
├── runs/                       # All training, evaluation, and sim/live inference runs (PR 6–7)
│   ├── train.py                # Unified SAC training + paired acceptance gate (--task pick_place|stacking)
│   └── run_task.py             # Unified physics-SIL (--sim) / live (--live) task runner (--task pick_place|stacking --rung a|b|c)
├── tools/                      # Operational utilities & offline diagnostics
│   ├── jog.py                  # Manual keyboard jogging
│   ├── replay_trials.py        # Open-loop sim2real dynamics replay against recorded trials
│   └── inspect_camera.py       # Live USB camera preview & stationary localization check
└── studies/                    # Quarantined legacy course/ablation scripts (PR 1)
```

#### Unified Multi-Task Run Commands
```bash
# Train any registered task with the same SAC + paired nominal/DR acceptance gate:
python3 scripts/runs/train.py --task pick_place --timesteps 100000 --run-dir models/pick_place/run1
python3 scripts/runs/train.py --task stacking   --timesteps 150000 --run-dir models/stacking/run1

# Run any registered task in physics-backed SIL (--sim) or supervised live hardware (--live):
python3 scripts/runs/run_task.py --task pick_place --rung c --sim  --policy models/pick_place/run1
python3 scripts/runs/run_task.py --task stacking   --rung b --live --policy models/stacking/run1
```

Active pick-and-place is migrated cleanly onto `scripts/runs/` (updating `HOWTO.txt` and removing
duplicate legacy entrypoints once PR 6 lands).

#### Multi-Task Safety & Artifact Provenance Contracts
1. **Task-tagged checkpoints (`run_config.json`):** Record `"task"`, `"obs_schema"`, `"obs_dim"`,
   `"schema"`, and `calibration_provenance` (git commit SHA + SHA-256 hashes of every calibration
   file) in `run_config.json`. `PolicyRepository.load_policy(..., expected_task=..., allow_transfer=False)`
   fails fast on mismatched `obs_dim` / `obs_schema` or unintended cross-task loading, while
   explicitly allowing compatible 139D zero-shot transfer (`allow_transfer=True`).
2. **Task-partitioned trial logs:** `PhysicalTrialResult` records `task: str` and
   `calibration_provenance` and writes to `data/trials/<task>/<timestamp>_<rung>/trial.json` so
   paper benchmarks for pick-and-place and stacking are strictly reproducible and never collide.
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
