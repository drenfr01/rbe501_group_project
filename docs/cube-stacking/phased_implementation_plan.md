# Cube Stacking & "Moving Up the Stack": High-Level Phased Implementation Plan

> **Purpose:** Define the high-level phased roadmap for upgrading the SO-101 manipulation stack to perform reliable, tagless **3-cube stacking** while methodically moving up the modern robotics stack — from learned visual perception (**YOLO-seg**) and 3-cube **Residual SAC** (System 1) to **Vertex AI Gemini Robotics-ER 2** agentic orchestration (System 2) with optional **GCP** cloud-ready adapters.
>
> **Document status:** High-level alignment plan. Once aligned, each phase below will receive its own detailed technical specification in `docs/cube-stacking/`.

---

## 1. Objectives & Settled Design Decisions

### Primary Goals
1. **Reliable Tagless 3-Cube Stacking:** Upgrade live manipulation from single-cube pick-and-place to end-to-end physical 3-cube stacking using **3 identical blue 25.4 mm tagless cubes** (retaining only the two 70 mm desk anchor AprilTags `0` & `6` for calibrated camera extrinsics).
2. **Methodical Progression Up the Robotics Stack:** Replace fragile classical heuristics one clean protocol boundary at a time — learned instance perception (**YOLO-seg**), 3-cube **Residual SAC**, and embodied cognitive reasoning (**Gemini Robotics-ER 2**).
3. **Controlled, Quantifiable "Lift" Benchmarking:** Make **Perception**, **System 2 (Planner/Verifier)**, and **System 1 (Low-Level Controller)** independently selectable via Layer-0 protocols and the Layer-4 composition root so every upgrade is measured cleanly against its baseline.
4. **Google / GCP Robotics Portfolio Showcase (Local-First, Cloud-Ready):** Master local training and execution on the workstation **RTX 5070 Ti** first to control cloud spend, call **Gemini Robotics-ER 2** via **Vertex AI on GCP** from day 1, and ship drop-in **GCS** + **Vertex AI Custom Training** adapters for seamless cloud scale-out.
5. **Architectural Integrity & Paper Continuity:** Evolve this repository directly while preserving all existing RBE 501 pick-and-place artifacts, strict AST layer-boundary enforcement (`tests/test_architecture_boundaries.py`), TDD workflow, static type checks (`pyright`), complexity gates (`ruff`/`complexipy <= 10`), and `reports/` documentation.

### Settled Hardware & Design Constraints
| Dimension | Decision |
| :--- | :--- |
| **Robot & Sensors** | Follower SO-101 + single fixed **oblique (~40°)** Logitech C920s (`[0.340, -0.415, 0.345] m`, 1920×1080 @ 30 fps, **locked manual focus 50, manual exposure & white balance**). No wrist camera or leader arm in Stages 1–2 (optional wrist-cam upgrade deferred to future Stage 3 SmolVLA). |
| **Objects & Fiducials** | 3 identical tagless blue 25.4 mm cubes; keep 70 mm desk anchor tags `0` & `6` for calibrated `world_from_camera` (converted once at anchor registration). |
| **Perception Lifting** | **Calibrated workspace ROI crop** → class-agnostic `'cube'` **YOLO-seg** (`yolo11s-seg`/`yolo11m-seg`, `imgsz=640–960`) → **occlusion-aware 3D visible-face silhouette IoU fitter** (`cube_cv.py`, `include_top_face=True` with z-buffer occluder masking) + **scene-level physical support solver** (`WorldModel` soft prior) + **composite merged-stack fallback** + **3D Hungarian ID tracking**. |
| **Perception Dataset** | Hybrid dataset: ~50–150 real oblique C920s photos (tabletop + offset & **flush-aligned** 2-/3-cube stacks, session-split to prevent leakage, semi-auto labeled + **zero-touch rear Phone Witness Camera ground-truth set** reading hidden back-face AprilTags) + distortion-matched domain-randomized MuJoCo synthetic renders with exact instance masks, trained locally on the RTX 5070 Ti. |
| **System 1 (Control)** | Benchmark **Classical IK + Guarded Lowering** (both static FF & downward-FF compensated, with `z_eff_cmd_m`, asymmetric jaw offset calibration, and shared zero-stress relax) against dedicated 3-cube **Residual SAC** policies (`139D` & `141D stack_v1`, trained on 5070 Ti with calibrated dynamics + perception-noise DR). |
| **System 2 (Reasoning)** | **Vertex AI Gemini Robotics-ER 2** (`gemini-robotics-er-2-preview`, `location="global"`, `google-genai` via ADC) using **Set-of-Mark (SoM) ID overlays** and driving a **Strict Bounded Tool Sandbox** (symbolic `WorldModel` preconditions + `[y, x]` image-point `place_on_table` ray-casting + record/replay audit logging) over `SkillKit`, compared against `StackingTask` FSM. |
| **Benchmarks** | (1) Offline perception ablation on tagless GT C920s frames, (2) Classical (static & downward-FF) vs. 139D/141D Residual SAC 3-cube stacking, (3) Axis 1 natural-language spatial/structural stacking, unstacking & **mid-trial disturbance recovery** (`FSM` vs. `Gemini-ER 2`), all with structured failure-mode attribution. |
| **Future Stage 3 Hook** | **SmolVLA** end-to-end policy (trained on auto-collected trajectories from Stages 1–2, optionally adding a $15–30 32×32 UVC SO-101 wrist camera) explicitly deferred until Stages 1–2 succeed on hardware. |

---

## 2. Target Layered Architecture & Modular 3-Axis Matrix

### Layered Package Extensions (Strict Downward-Only DAG)

![Target Layered Architecture](diagrams/layered_architecture.png)

<details>
<summary>Mermaid source (<code>diagrams/layered_architecture.mmd</code>)</summary>

```mermaid
flowchart TB
    L4["Layer 4: Composition Root & Entrypoints\napp/wiring.py · app/registry.py · scripts/runs/ · scripts/perception/"]

    subgraph L3["Layer 3: Orchestration & Learning (Protocol-Pure)"]
        direction LR
        TASKS["tasks/\nskills/ · pick_place/ · stacking/"]
        RL["rl/\nSAC training · eval gate · policy repo"]
    end

    subgraph L2["Layer 2: Independent Adapters & Subsystems (ZERO Sibling Imports)"]
        direction LR
        PER["perception/\nAprilTag · HSV · YOLO-seg\nGemini-ER · UsbObservationSource"]
        AGT["agents/ (NEW)\nGeminiRoboticsErPlanner (Vertex AI)\nFsmPlanner · BoundedToolSandbox"]
        CLD["cloud/ (NEW)\nLocalArtifactStore · GcsArtifactStore\nVertex AI Training Job Spec"]
        CORE_L2["Existing Layer-2 Subsystems\ncalibration/ · safety/ · planning/\ncontrol/ · backends/ · envs/ · hardware/"]
    end

    L1["Layer 1: Robot Kinematics & Static Mechanics\nkinematics/"]
    L0["Layer 0: Pure Domain Types & Port Protocols (Python + NumPy Only)\ncore/ (SceneImage, WorldModel, CollisionScene, ObjectMaskDetector, EmbodiedPlanner, ArtifactStore)"]

    L4 --> L3
    L4 --> L2
    L3 ~~~ L2
    TASKS --> L0
    RL --> L0
    PER --> L0
    AGT --> L0
    CLD --> L0
    CORE_L2 --> L1
    CORE_L2 --> L0
    L1 --> L0
```

</details>

### Runtime Control & Safety Flow (System 2 → Bounded Tool Sandbox → System 1)

![Runtime Control and Safety Flow](diagrams/runtime_control_flow.png)

<details>
<summary>Mermaid source (<code>diagrams/runtime_control_flow.mmd</code>)</summary>

```mermaid
flowchart LR
    Goal["Natural-Language Goal\nor Fixed Task Spec"] --> Sys2["System 2 Planner\nFSM or Vertex AI Gemini-ER 2"]
    Img["Overhead C920s Frame\n+ WorldModel Summary"] --> Sys2
    Sys2 -->|"Symbolic Tool Call Only\nobserve, pick, place_on,\nplace_on_table, park, finish, abort"| Sandbox["Bounded Tool Sandbox\nStep & API Budget\nOptional confirm-each-tool"]
    Sandbox --> Skills["SkillKit\nPark · Observe · Pick · Place"]
    Skills --> Per["Perception Stage\nAprilTag / HSV / YOLO-seg / Gemini-ER"]
    Skills --> Sys1["System 1 Execution (30 Hz)\nClassical IK+Guards OR Residual SAC"]
    Sys1 --> Safety["Deterministic Safety Layer\nSafetyMonitor (CollisionScene)\nResidualSafetyShield · AbortToken"]
    Safety --> Bus["SimJointBus (sim)\nor LeRobotJointBus (live)"]
```

</details>

### Selectable 3-Axis CLI Matrix (`scripts/runs/run_task.py`)
- **`--perception`:** `apriltag` | `cv` | `yolo_seg` | `gemini_er` | `hybrid`
- **`--planner`:** `fsm` | `gemini_er`
- **`--controller`:** `classical` | `residual_sac`
- **`--goal`:** optional natural-language instruction (consumed by `--planner gemini_er`, e.g., `"stack the leftmost cube onto the rightmost cube"`)
- **`--mode`:** `--sim` (closed-loop MuJoCo physics SIL) | `--live` (supervised physical SO-101 with optional `--confirm-each-tool`)

---

## 3. High-Level Phased Implementation Roadmap

Each phase is scoped to be independently spec'd, implemented via TDD, verified against clear quantitative gates, and merged without breaking existing `--task pick_place` functionality.

| Phase | Stage | Name | What You Get (Plain English) | Primary Deliverable | Key Verification Gate |
| :---: | :---: | :--- | :--- | :--- | :--- |
| **Phase 0A** | Guardrails | **MJCF Single Source of Truth & Physics Invariant Safety Net** | Before refactoring skills or wiring, all robot-intrinsic CAD geometry lives once in `so101.xml` (cleanly separated from desk calibration), duplicated Python constants are deleted, MuJoCo physics-invariant tests catch sign/axis/frame bugs automatically, and a 3D debug overlay lets you visually inspect axes and obstacles. | `fixed_jaw_pad_site` in `so101.xml`, `kinematics/geometry.py` (`RobotGeometry` CAD queried from `MjModel`), MuJoCo physical-invariant test suite (jaw direction, 4-branch symmetry, frame invariance), 1-frame 3D visual sanity renderer. | Zero duplicated robot geometry constants; all physical-invariant tests and existing `pytest`/`pyright`/`ruff`/`complexipy` gates green with zero behavior regressions. |
| **Phase 0B** | Foundation | **Core Contracts, `WORLD`-Everywhere Perception, Single-Owner State & 3-Axis Wiring** | Built on Phase 0A's safety net: perception, `WorldModel`, and planning all speak one `WORLD` frame with single-writer state (`commit_world`, `RecoveryManager`, pure-detector lowering, atomic clock reset), pre-flight hardware/camera-drift checks + `--dry-run` shadow mode protect live runs, and clean DI registries swap detectors, planners, and controllers. | Layer-0 contracts (`ObservationBuilder`, `LoweringStrategy`, `ObjectAssociator`, `RoiTransform`, `FailureCategory`), `WORLD`-everywhere `PlanarLocalizer`/`SimSceneObserver` + height-aware ROI, single-owner `PlaceSkill`/`RecoveryManager` & fail-closed `VecNormalize`, pre-flight health & drift watchdog, fault-injection SIL tests, 3-axis registries & CLI. | Full `pytest` (including 0A invariants, fault-injection & AST boundaries), `pyright`, `ruff`, `complexipy <= 10` green; `--task stacking --sim --rung c` passes on 3 identical blue cubes; live `--dry-run` & `--rung a` pass pre-flight health, V4L2/drift checks & save replay artifacts. |
| **Phase 1** | Stage 1 (Data & Model) | **ROI-Cropped Hybrid Dataset, Tagless GT Protocol & Local YOLO-seg Training (5070 Ti)** | You have a custom `yolo11s/m-seg` model trained locally on workspace-cropped frames that sharply outlines each identical blue cube—even flush-aligned stacks—plus a physical ground-truth test set to score millimeter accuracy. | Workspace-ROI MuJoCo distortion-matched synthetic generator (1–3 blue cubes, offset & flush stacks), locked-exposure C920s capture + rear Phone Witness Camera GT protocol (hidden back-face tags), session-split dataset & local 5070 Ti trainer. | Validation mask mAP & instance-separation gate met on held-out real session splits including tabletop + offset & flush-aligned 2-/3-cube stacked blue cubes. |
| **Phase 2** | Stage 1 (Perception + Live) | **Occlusion-Aware 3D Localizer, Offline Ablation & Live Classical 3-Cube Stacking** | Your real SO-101 arm stacks 3 tagless blue cubes into a tower end-to-end using ROI-cropped YOLO-seg + occlusion-aware 3D fitting + classical control, backed by hard millimeter numbers against AprilTags and HSV. | `YoloCubeSegmenter` + `YoloMultiObjectLocalizer` (z-buffer occlusion-aware IoU, scene-level support solver w/ `WorldModel` soft prior, merged-stack fallback), offline perception ablation on tagless GT set, supervised live classical 3-cube stacking. | Offline ablation achieves `<2.0 mm` XY / `<2.0°` yaw & high recall on tagless tabletop + stacked GT frames; live `--task stacking --perception yolo_seg --controller classical --rung c` completes 3-cube stack; logged to `reports/`. |
| **Phase 3** | Stage 1 (System-1 RL) | **3-Cube Sim2Real RL Environment & Classical-vs-Residual-SAC Benchmark** | You have a 3-cube Residual SAC policy trained on realistic stiction, contact friction, and perception noise on your 5070 Ti, and side-by-side results proving whether RL (`139D` / `141D`) beats classical control on Level 1 & Level 2. | 3-cube `SO101StackRealEnv` (Level 1+2 curriculum, calibrated dynamics + perception-noise DR, `cube_0`+`cube_1` shift/tilt penalties, nominal shield), 5070 Ti SAC training (`139D` & `141D`), paired sim & live Classical vs. Residual SAC benchmark. | Paired nominal + DR sim acceptance gate passes for Level 1 & Level 2; live Classical (static & downward-FF) vs. Residual SAC comparison & failure-mode attribution recorded in `reports/`. |
| **Phase 4** | Stage 2 (System-2 Brain) | **Vertex AI Gemini Robotics-ER 2 Agent, SoM Grounding & Bounded Tool Sandbox** | You can type plain-English goals (like *"stack the leftmost cube on the rightmost cube"*) and watch Gemini Robotics-ER 2 on Vertex AI safely plan, self-correct, and verify moves in visual `--sim`, plus benchmark ER 2 pointing vs. YOLO. | Layer-2 `agents/` (`GeminiRoboticsErPlanner` w/ SoM ID overlays, `FsmTaskPlanner`, PDDL-guarded `BoundedToolSandbox` w/ `[y, x]` `place_on_table` & record/replay logs), `SimSceneObserver` RGB renderer, `GeminiErObjectLocalizer` (top-face pointing), expanded offline ablation. | Deterministic mocked & replay tests verify symbolic preconditions, safety gating, timer isolation & layer purity; offline ablation adds `Gemini-ER` & `Gemini-ER + YOLO-seg`; visual `--sim --planner gemini_er --goal "..."` executes end-to-end. |
| **Phase 5** | Stage 2 (GCP + Portfolio) | **Axis 1 Live Benchmarks (incl. Disturbance Recovery), Optional GCP Adapters & Portfolio Release** | Your real SO-101 executes open-ended natural-language stacking, unstacking, and mid-trial topple recovery via Vertex AI, with optional GCS/Vertex AI training adapters and a finished portfolio & paper write-up. | Layer-2 `cloud/` (`GcsArtifactStore` + Vertex AI Custom Training job spec), live Axis 1 benchmarks (5 prompt families incl. disturbance recovery, `FSM` vs. `Gemini-ER 2`), consolidated failure-attribution tables & portfolio docs. | Live Axis 1 trials & full 3-axis benchmark + failure-taxonomy tables published in `reports/`; optional GCS sync & Vertex AI training spec validated; full CI/test suite green. |

---

## 4. Phase-by-Phase Scope Breakdown

### Phase 0A: MJCF Single Source of Truth & Physics Invariant Safety Net
- **What you get:** A verified geometric foundation and physics safety net *before* refactoring skills, `WorldModel`, or wiring—eliminating duplicated Python geometry constants and ensuring any future sign, axis, or frame mistake fails immediately in MuJoCo tests and jumps out visually in 3D overlays.
- **Why before Phase 0B:** Refactoring `PlaceSkill`, `PhysicalTrajectoryPlanner`, `SafetyMonitor`, and `core/config.py` before unifying robot geometry in `so101.xml` means touching those files twice and refactoring without physical-invariant tests watching your back.
- **Scope:**
  - **MJCF Single Source of Truth:** Add `fixed_jaw_pad_site` (explicitly defining the fixed-jaw inner pad surface and jaw-opening axis) to `models/so101/so101.xml`, and introduce a single `RobotGeometry` helper in `kinematics/` queried from `MjModel` at load time strictly for robot-intrinsic CAD geometry (`robot_mount`, `pan_axis_xy`, jaw pad frame — keeping desk `table_z_world_m` in `PhysicalEnvironmentConfig` / calibration JSON). Remove duplicated hardcoded constants (`SIM_PAN_AXIS_XY`, `robot_mount_pos_m[0] + 0.039`, duplicated `pinch_offset_x` in `SafetyMonitor`).
  - **MuJoCo Physics & Geometry Invariant Test Suite:** Add automated physics-grounded tests against the real MJCF/STL meshes: (a) jaw-opening direction moves the actual fixed-jaw mesh away from the cube, (b) all 4 `wrist_roll` branches (`0°, ±90°, 180°`) land symmetrically in closed-loop MuJoCo pick-and-place, (c) `WorldModel` / `CollisionScene` behavior is invariant to `robot_mount` frame shifts, and (d) baseline `--sim` `pick_place` and `stacking` regressions stay green.
  - **1-Frame 3D Visual Sanity Overlay:** Lightweight debug renderer drawing TCP axes (`+X` jaw-closing, `+Z` approach), pick/held pinch points, and `CollisionScene` obstacle boxes on `--sim` renders and debug captures.
- **Risks & Mitigations:** Keep Phase 0A strictly behavior-preserving (`default=0.0` / zero functional changes to pick-and-place) so it merges quickly as a pure safety-net PR.

### Phase 0B: Core Contracts, `WORLD`-Everywhere Perception, Single-Owner State & 3-Axis Wiring
- **What you get:** Protected by Phase 0A's guardrails, perception, `WorldModel`, and planning all speak one canonical `WORLD` frame without ID swaps, ghost frames, or hidden-cube collision blind spots; `PlaceSkill`, recovery, and RL obey single-owner state & train–deploy parity by construction; live runs gain pre-flight hardware/camera-drift checks and `--dry-run` shadow mode; and clean DI registries (`--perception`, `--planner`, `--controller`) are ready to swap in YOLO, RL, RBE 502 controllers, and Gemini-ER without breaking pick-and-place.
- **Why next:** Closes critical existing codebase gaps before adding ML or cloud dependencies — `app/wiring.py::_build_live_observer()` still hardcodes single-cube `UsbEstimateSource`, `PlaceSkill` omits `z_eff_cmd_m`, RL zero-stress relax, and safe failure/timeout handling, per-task `_safe_park()` can drop held cubes mid-air, and `WorldModel.to_collision_scene()` drops `OCCLUDED` objects while mixing `ROBOT_MOUNT` and `WORLD` frames.
- **Scope:**
  - **Layer-0 Contracts, Typed Failure Taxonomy, Clean DI & Boundaries:** Add pure Python/NumPy DTOs & protocols in `core/`: `SceneImage`, `RoiTransform`, `ObjectMask`, `ObjectMaskDetector`, `EmbodiedPlanner`, `ToolSpec` / `SymbolicToolCall`, `ArtifactStore`, `FailureCategory(StrEnum)`, shared `ObservationBuilder`, injectable `LoweringStrategy` & `ObjectAssociator`, `extents_m` on object DTOs, `SafetyChecker.reset_timing()`, and `HardwareCapabilities.reset_control_clock()`. Register `agents` and `cloud` in `tests/test_architecture_boundaries.py` as Layer-2 siblings (`frozenset({"core", "config"})`) and extend `app` allow-list.
  - **Cluster 1 (`PlaceSkill`, Single-Owner Lowering/Recovery, Continuous `X_site` Geometry & RL Parity):**
    - Make `GuardedLoweringController` a pure touchdown detector (removing its duplicate internal relax countdown) and pass tick-accurate `z_eff_cmd_m` into `step()` inside `GuardedLoweringStrategy`; make `PlaceSkill._zero_stress_relax()` the **single** owner of zero-stress relax across all lowering strategies.
    - Fix `PlaceSkill` & recovery safety semantics: commit `mark_placed()` **only after `_open_jaw()` verifies the jaw encoder reached `open_rad`**; gate `TIMEOUT` release on a safe height band; replace copy-pasted `_safe_park()` with one shared **`RecoveryManager`** checking gripper encoder truth (`grasp_guard`) and `ctx.world.held_object_id` (parking jaws **closed** if still holding, never opening mid-air).
    - Parameterize `pinch_forward(q, *, held: bool = False)` and `solve_cartesian_q(..., held: bool = False)` along `X_site` (`held=False` for `hover`/`descend`/`retreat`, `held=True` for `lift`/`carry`/`lower` and `SafetyMonitor._held_object_obb()`, with continuous `descend → close → lift → carry` handoff).
    - Share small step helpers (`blend_ff_scale`, relax step) and one `ObservationBuilder` across Gym envs and live runners, parameterized from an immutable `PolicyMetadata` contract that **fails closed** whenever `vecnormalize*.pkl` is present and unloadable; move `tracker.reset()` in `PickSkill` to post-`_settle()`.
  - **Cluster 2 (`WORLD`-Everywhere Perception, Single-Writer `WorldModel`, Pre-Flight Health & Drift Watchdog):**
    - Convert `mount_from_camera → world_from_camera` once right after `anchor_camera()` in `PlanarLocalizer.observe_frame()` (keeping legacy single-cube `estimate_frame()` untouched), and make `SimSceneObserver` emit `FrameId.WORLD` directly using real calibrated extrinsics from `physical_setup.json`. All multi-object localizers, `SceneObservation`, `WorldModel`, planners, and `SafetyMonitor` speak `FrameId.WORLD` exclusively.
    - Route all `WorldModel` mutations through `ctx.commit_world(...)` (automatically syncing `CollisionScene`, keeping `OCCLUDED` / `is_visible=False` stationary cubes with single `SafetyMonitor.obstacle_clearance_m` padding); replace cached `ctx.is_parked: bool` with a derived encoder check; call `ctx.resume_control_clock()` (`backend.reset_control_clock()` + `anomaly.reset_continuity()`) after stationary captures.
    - Make `project_workspace_mask()` height-aware (`max_stack_height`, avoiding Level-2 ROI clipping) paired with `RoiTransform`; separate `is_visible` / `last_observed_s` on `TrackedObject`; update **both** `StackingTask._stack_one_level()` and `_verify_level_stability()` to read `ctx.world`.
    - Implement `UsbObservationSource` (with fail-closed V4L2 lock enforcement, automated 2-second live pre-flight hardware health check, per-`Observe` camera extrinsics-drift watchdog `>2 mm / >0.5°`, and per-observation RGB/`WorldModel` replay artifact saving) + burst-only `StationaryObservationCapturer` (pure-source filter, quorum `>= ceil(N/2)`, pure-NumPy 3D matching) + injectable across-time `ObjectAssociator`.
  - **3-Axis Registries, Fault-Injection SIL, Shadow Mode & 3-Blue Sim:** Add open-ended `PerceptionRegistry`, `PlannerRegistry`, and `ControllerRegistry` in `app/`, inject `ResidualPolicy` inside `ResidualSegmentTracker` at construction time, switch `--sim` stacking to **3 identical blue cubes**, add a `--sim` **fault-injection test suite**, and expose `--perception`, `--planner`, `--controller`, `--lowering`, `--goal`, `--downward-ff-scale`, `--dry-run` (shadow mode), and `--skip-preflight` on `scripts/runs/run_task.py`.
- **Risks & Mitigations:** Keep `core/` strictly free of `cv2`, `torch`, `ultralytics`, `scipy`, `google-genai`, `PIL`, and `google-cloud-storage` (enforced automatically by `test_core_layer_is_pure_python_and_numpy_only`); scope Phase 0B live Rung A validation to desk anchors + distinct tags (or single-color multi-blob tabletop verification) until Phase 2's YOLO-seg localizer handles touching/stacked identical blue cubes.

### Phase 1: ROI-Cropped Hybrid Dataset, Tagless GT Protocol & Local YOLO-seg Training (5070 Ti)
- **What you get:** A locally trained `yolo11s-seg` / `yolo11m-seg` model running on workspace-cropped C920s frames that sharply outlines each identical blue cube on your desk—even in flush-aligned 2- and 3-cube stacks—plus a real tagless ground-truth test set for millimeter-accurate offline scoring.
- **Why separate from live integration:** Decoupling ROI-cropped data generation, physical GT collection, labeling, and model validation lets us verify mask sharpness and instance separation on **flush-aligned identical blue stacked cubes** offline before closing the loop on hardware.
- **Scope:**
  - **Height-Aware Calibrated Workspace ROI Cropping:** Crop raw `1920×1080` frames to the tight bounding box of height-aware `project_workspace_mask(max_stack_height=3)` (wrapped in Phase 0B's typed `RoiTransform`, sweeping `table_z` to `table_z + 3.5 * cube_side_m` + top margin so Level-2 cubes are never clipped) consistently across synthetic rendering, real capture, training, and inference—eliminating the `~5×5` stride-4 prototype-mask resolution collapse that occurs when shrinking full 1080p frames to `imgsz=640`.
  - **Distortion-Matched MuJoCo Synthetic Generator (`scripts/perception/`):** Render oblique views from the exact calibrated C920s intrinsics/extrinsics (`[0.340, -0.415, 0.345] m`), apply consistent lens distortion (`cv2.remap` or uniform undistortion), composite over real empty-desk backgrounds with domain randomization (lighting, shadows, JPEG compression, camera pose jitter, 1–3 identical blue cubes on table and in **offset & flush-aligned** 2-/3-cube stacks), and export exact YOLO-seg polygons from MuJoCo segmentation IDs.
  - **Real Oblique Capture, Locked Exposure & Tagless Ground-Truth Protocol:**
    - Lock manual C920s focus (`50`), **manual exposure, and white balance** (recording exact V4L2 parameters in dataset provenance) and capture ~50–150 real frames across single cubes, scattered 3 cubes, touching pairs, and **both offset and flush-aligned** 2-/3-cube stacks.
    - Establish a reproducible, zero-print **tagless real ground-truth capture protocol** using a **ChArUco-calibrated rear Phone Witness Camera** reading hidden back-face 20 mm AprilTags (`1`, `2`, `3`, invisible to the front C920s) registered to shared desk anchors `0` & `6` with an upright 3-DOF constrained solver and cross-camera wireframe verification, so Phase 2 can measure true `<2.0 mm / <2.0°` accuracy on pure tagless C920s photos.
    - Bootstrap instance masks locally on the 5070 Ti using **SAM 3.1** (`facebook/sam3.1`, promptable concept segmentation via text prompt `"blue cube"` + point refinement on stacked seams; falling back to SAM 2.1 point prompts if needed) with human visual review, enforcing **session- and lighting-level train/val/test splits** to prevent near-duplicate leakage.
  - **Local 5070 Ti Training Pipeline & Sidecar Manifest Contract:** Train a class-agnostic `'cube'` **`yolo11s-seg` / `yolo11m-seg`** model at `imgsz=640–960` on ROI-cropped frames, storing versioned weights alongside a strict **`manifest.json`** contract (`roi_xyxy`, `max_stack_height`, `undistorted: bool`, `imgsz`, `class_names`, dataset SHA-256) under `models/perception/` validated fail-closed at inference load time.
- **Risks & Mitigations:** Flush-aligned (`0°` yaw offset) identical blue cubes share only a 1–2 px seam shadow; explicitly oversample and gate validation on flush-aligned 2- and 3-cube stacks in both synthetic and real splits, and never allow frames from the same physical setup into both train and validation.

### Phase 2: Occlusion-Aware 3D Localizer, Offline Ablation & Live Classical 3-Cube Stacking
- **What you get:** Your physical SO-101 arm reliably picks up and stacks 3 tagless blue cubes into a tower end-to-end using ROI-cropped YOLO-seg, occlusion-aware 3D fitting, and classical control—backed by an automated benchmark chart proving quantitative lift over AprilTags and HSV on real tagless ground-truth photos.
- **Why this milestone matters:** Delivers the first complete physical milestone — **tagless 3-cube stacking on the real SO-101** — while solving the real geometric challenges of a single ~40° oblique camera (self-occlusion, height-vs-depth ambiguity, and flush-stack merging).
- **Scope:**
  - Implement `YoloCubeSegmenter` (`ObjectMaskDetector`) and `YoloMultiObjectLocalizer` (`MultiObjectStage`) in `perception/`:
    - Crops the stationary frame to the calibrated workspace ROI, runs `yolo11s/m-seg`, maps masks back to full-frame pixel coordinates, and passes instances to `fit_cube_pose_iou(include_top_face=True)`.
    - **Occlusion-Aware Z-Buffer Silhouette Fitting:** Fits unblocked upper cubes first and subtracts their projected 3D silhouettes from the candidate mask before scoring lower cubes—preventing `include_top_face=True` from dragging partially occluded base cubes toward the camera.
    - **Scene-Level Physical Support Solver + `WorldModel` Soft Prior:** Replaces greedy first-level acceptance by jointly scoring physically legal 3-cube topologies (`[0,0,0]`, `[0,1,0]`, `[0,1,2]`) enforcing gravity support (`level > 0` requires a `level - 1` support underneath), 3D non-overlap, and occlusion-aware joint IoU, with a small soft tie-breaker bonus (e.g., `+0.02` IoU) for `WorldModel`'s expected state—catching real topples while enabling cold-start unstacking.
    - **Composite Merged-Stack Fallback:** Detects under-segmented tall masks (`mask_area > 1.45×` expected single-cube area) and fits a composite 2-/3-cube stacked silhouette instead of hard-failing.
    - **Visibility-Aware Ordering, OOD Tilted-Cube Rejection & Perception Uncertainty:** Supports far-to-near pickup / back-of-workspace tower placement to minimize tabletop occlusion, computes a combined uncertainty signal (YOLO mask confidence + silhouette IoU + 5-frame spread), and **fails closed (`FailureCategory.OOD_SILHOUETTE`)** when a tilted/cocked cube violates flat-plane silhouette IoU instead of commanding a blind grasp.
  - **Offline Perception Ablation & Golden-Bag Replay CI:** Build `scripts/perception/ablate_detectors.py` (comparing `AprilTag`, `HSV-CV`, zero-shot `SAM 3.1 + 3D Silhouette`, and fine-tuned `YOLO-seg + 3D Silhouette` on the frozen tagless GT test split) and promote real hardware edge-case captures (glare, occlusion, flush stacks, topples) into frozen **`tests/replays/`** regression fixtures run automatically in `pytest`.
  - **Shadow-Mode Graduation & Progressive Live Validation:** Validate `--dry-run` shadow mode on live desk setups first (inspecting 3D sanity overlays without energizing motors), then progress **Rung A** (tower hover) → **Rung B** (2-cube stack) → **Rung C** (3-cube stack) using `--perception yolo_seg --controller classical`.
- **Risks & Mitigations:** Uncompensated static upward gravity-FF caused `+12.4 mm` release drops on single-cube trials; use Phase 0's `z_eff_cmd_m` + downward-FF toggle and asymmetric jaw-offset calibration so classical Level-1/Level-2 releases stay gentle, and fail closed with saved debug overlays whenever perception uncertainty exceeds threshold.

### Phase 3: 3-Cube Sim2Real RL Environment & Classical-vs-Residual-SAC Benchmark
- **What you get:** A dedicated 3-cube stacking RL policy trained locally on your 5070 Ti under realistic servo stiction, cube-on-cube friction, and perception noise—plus side-by-side sim and live results showing whether `139D` or `141D` Residual SAC beats classical control on Level-1 and Level-2 placements.
- **Why here:** With live classical 3-cube stacking working, we know the real physical error floor (directional stiction, payload sag, asymmetric release drift on Level 1 & Level 2) and can rigorously measure whether learned residuals improve stacking accuracy and stability.
- **Scope:**
  - Extend `SO101StackRealEnv` (`src/rbe_501_so101/tasks/stacking/env.py`) to spawn all 3 identical blue cubes (`cube_0`, `cube_1`, `cube_2`) and support a **Level 1 + Level 2 curriculum** (`target_level ∈ {1, 2}`, placing `cube_2` onto a pre-seated 2-cube tower with both `cube_0` and `cube_1` in the isolated nominal `MjModel` safety shield's `CollisionScene`).
  - **Realistic Sim2Real Contact, Dynamics & Perception-Noise DR:** Enable `use_actuator_calibration=True`, directional stiction randomization, payload mass randomization (`6.8–16 g`), **cube-on-cube `condim=4/6` sliding + torsional friction randomization** (preventing unrealistic zero-spin ice-puck contacts), table-Z jitter, shared `blend_ff_scale` / relax / open step helpers matching `PickSkill`/`PlaceSkill` bit-for-bit, and **±1.5–2.0 mm perception pose noise** injected into the episode's planned trajectory (while true physics cubes rest at ground truth).
  - **Full-Tower Level-2 Stability Penalties:** Penalize displacement **and tilt (roll/pitch)** of **both `cube_0` and `cube_1`** during lowering and release, ensuring parity with Phase 0's shared zero-stress relax in `PlaceSkill`.
  - **Observation Schema & Controller Ablation:** Train and benchmark both canonical **`139D`** (`real_pick_place_v1`, supporting warm-start from `pick_place` SAC) and **`141D`** (`stack_v1`, adding `target_level` and `z_above_support`) locally on the 5070 Ti via `scripts/runs/train.py --task stacking` (plus optional ablation of RL transport + guarded lowering). Pass the paired nominal + DR sim acceptance gate across Level 1 & Level 2, then run paired live benchmarks comparing **Classical (static FF & downward-FF) vs. Residual SAC**.
- **Risks & Mitigations:** Level-2 tower disturbance is far more sensitive than Level-1; verify bit-for-bit step & relax parity between `SO101StackRealEnv` and `PlaceSkill` before hardware trials, and monitor shield clip rates (`mean_shield_alpha`) alongside full-tower disturbance metrics.

### Phase 4: Vertex AI Gemini Robotics-ER 2 Agent, SoM Grounding & Bounded Tool Sandbox
- **What you get:** You can type plain-English instructions (like *"stack the leftmost cube on the rightmost cube"* or *"unstack the tower"*) and watch Gemini Robotics-ER 2 on Vertex AI visually identify cubes via Set-of-Mark overlays, invoke your robot skills inside a PDDL-guarded safety sandbox, self-correct invalid calls, and verify each step in visual `--sim`—plus benchmark ER 2's built-in pointing against YOLO.
- **Why this is the System-2 inflection point:** Replaces hardcoded task logic with an embodied cognitive reasoner running on **Vertex AI**, while keeping deterministic millimeter execution, symbolic preconditions, and hard physical safety guarantees completely intact.
- **Scope:**
  - Create Layer-2 `agents/` package (`core` + `config` imports only):
    - `VertexGeminiErClient` using `google-genai` targeting **Vertex AI** (`location="global"`, ADC credentials) with model `gemini-robotics-er-2-preview` (configurable via env/config), executed via a worker thread with **hard per-call timeout, bounded retries, and 100 ms `AbortToken` polling** (so E-stop / `Ctrl-C` never hangs on an HTTP socket), plus **full audit logging** (prompt, raw & SoM image hashes, raw response, tokens, latency, cost) and an **offline deterministic record/replay wrapper** for reproducible tests.
    - `GeminiRoboticsErPlanner` implementing Layer-0 `EmbodiedPlanner`: receives the natural-language `--goal`, a **Set-of-Mark (SoM) annotated image** (projecting `cube_0/1/2` ID labels onto the oblique frame), and structured `WorldModel` state with each cube's normalized `[y, x]` image coordinates (`0–1000`) and explicit frame convention (*left/right = image left/right*), emitting typed symbolic tool calls and visual verification assessments.
    - `BoundedToolSandbox`: strictly validates `{observe, pick, place_on, place_on_table, park, finish, abort}` with **symbolic PDDL-style preconditions** on `WorldModel` (`is_clear`, `is_holding`, `max_stack_height`, reachability), returns **structured error observations** back to Gemini so it can self-correct instead of crashing, accepts **normalized `[y, x]` (`0–1000`) image coordinates for `place_on_table`** (explicitly un-cropped via `RoiTransform` back to full `1920×1080` before undistorting and ray-casting to `table_z_world_m` with footprint reachability & clearance checks), enforces step/API budgets and a **park-before-think thermal rule** (parking whenever empty-handed before calling Gemini and capping continuous held-cube wait time), delegates abort recovery to Phase 0B's shared `RecoveryManager`, calls `ctx.resume_control_clock()` after every Vertex AI call, routes all motion through `SkillKit` + `SafetyMonitor` + `ResidualSafetyShield` + `AbortToken`, supports `--dry-run` shadow mode and `--confirm-each-tool` on live hardware, and includes **VLM fault-injection SIL tests** (malformed JSON, illegal buried pick, out-of-workspace `[y, x]`, API timeout while holding).
    - `FsmTaskPlanner` adapter wrapping deterministic task execution behind the same `EmbodiedPlanner` protocol for clean A/B comparison.
  - **Visual `--sim` Digital Twin (`SimSceneObserver`):** Add offscreen MuJoCo RGB rendering using the real calibrated `world_from_camera` extrinsics from `physical_setup.json` (on Phase 0B's 3-identical-blue-cubes scene) so `--sim --planner gemini_er` receives realistic `SceneImage` frames end-to-end.
  - Add `GeminiErObjectLocalizer` in `perception/`: prompts `gemini-robotics-er-2-preview` explicitly for the **center of each cube's top face** (`[y, x]` on `[0, 1000]`, matching `z = (level + 1) * side_m`, documenting default yaw for point-only mode) to support (a) **Gemini-ER Pointing → Ray-Plane** baseline and (b) **Gemini-ER Semantic Selection → YOLO-seg/3D Silhouette** refinement.
  - Expand the **Offline Perception Ablation Script** to compare all detectors (`AprilTag` vs. `HSV-CV` vs. `SAM 3.1` vs. `YOLO-seg` vs. `Gemini-ER Pointing` vs. `Gemini-ER + YOLO-seg`) including API latency, cost per call, and failure modes.
- **Risks & Mitigations:** VLM hallucinations, swapped IDs, or invalid coordinates cannot cause unsafe motion because SoM overlays anchor IDs visually, symbolic preconditions + structured errors catch illegal picks/places before planning, and `SafetyMonitor`/`CollisionScene` (including occluded cubes) enforces hard geometric clearances independently of the VLM.

### Phase 5: Axis 1 Live Benchmarks (incl. Disturbance Recovery), Optional GCP Adapters (`cloud/`) & Portfolio Release
- **What you get:** Your real physical SO-101 executes open-ended natural-language stacking, unstacking, and live mid-trial topple recovery driven by Vertex AI, you have optional drop-in GCP tooling (GCS artifact sync + a ready-to-run Vertex AI training job spec), and your repo and `reports/` paper contain the complete benchmark and failure-attribution tables.
- **Why finish here:** Closes the loop with reproducible quantitative proof across all three stack layers, clean cloud-readiness on GCP, and a polished public portfolio & academic write-up.
- **Scope:**
  - Create Layer-2 `cloud/` package (`core` + `config` imports only):
    - `LocalArtifactStore` (default) and optional `GcsArtifactStore` implementing Layer-0 `ArtifactStore` for syncing YOLO datasets, trained checkpoints, and trial telemetry JSONs to/from Google Cloud Storage.
    - Reproducible **Vertex AI Custom Training** job config/launcher (`configs/cloud/` + thin CLI) mirroring local 5070 Ti YOLO-seg and Residual SAC training jobs so cloud GPU scale-out requires zero code changes.
  - Execute the **Axis 1 Natural-Language Spatial/Structural & Recovery Benchmark** (`--planner fsm` vs. `--planner gemini_er`) in `--sim` SIL and live hardware across 5 standardized prompt families over 3 identical blue cubes:
    1. Standard 3-cube stack (*"stack all three cubes into a tower at the center"*) — baseline parity + latency/cost comparison.
    2. Spatial selection (*"stack the leftmost cube onto the rightmost cube, leave the middle cube alone"*).
    3. Partial stack (*"build a 2-cube tower using the two closest cubes"*).
    4. Cold-start unstack & arrange (*"unstack the tower and place all three cubes in a row on the table"*).
    5. **Mid-trial disturbance / topple recovery** (operator nudges a cube or knocks `cube_1` off `cube_0` mid-stack; Gemini-ER visually detects the disturbance via `observe` and autonomously re-plans to complete the 3-cube tower).
  - Update `reports/` with full quantitative results (perception ablation, System-1 Classical [static & downward-FF] vs. Residual SAC [139D & 141D], System-2 Axis 1 FSM vs. Gemini-ER 2, structured failure-mode attribution, and sim2real dynamics & perception findings) and polish the repository README/demo artifacts.

---

## 5. Evaluation & Benchmark Matrix

| Benchmark Suite | What Varies | Controlled Constants | Key Metrics Logged (`reports/`) |
| :--- | :--- | :--- | :--- |
| **1. Offline Perception Ablation** | `AprilTag` vs. `HSV-CV` vs. `SAM 3.1 + 3D` vs. `YOLO-seg + 3D` vs. `Gemini-ER Pointing` vs. `Gemini-ER + YOLO-seg` | Identical saved tagless GT C920s frames (session-split: tabletop, shadows, rotated, offset & flush 2-/3-cube stacks) | Detection/recall rate (%), XY error (mm), yaw error (deg), latency (ms), VRAM, API cost ($), failure attribution (`perception_miss`, `height_misclass`, `id_swap`) |
| **2. System-1 3-Cube Stacking** | `Classical (Static FF)` vs. `Classical (Downward-FF)` vs. `3-Cube Residual SAC (139D & 141D)` | Same `YOLO-seg` perception, `FSM` planner, SO-101 arm & 3 identical blue cubes (`--sim` & `--live`) | Level-1 & Level-2 success rate (%), final XY alignment (mm), `cube_0` & `cube_1` shift/tilt (mm/deg), retries, shield clip rate, failure attribution (`ik_fail`, `grasp_miss`, `carry_slip`, `level1_topple`, `level2_topple`, `safety_abort`) |
| **3. System-2 Axis 1 Generalization & Recovery** | `Deterministic FSM` vs. `Vertex AI Gemini Robotics-ER 2` | Same `YOLO-seg` perception, best System-1 controller, identical `SkillKit` & `SafetyMonitor` | Goal completion rate (%) across 5 prompt families (incl. mid-trial disturbance recovery), tool calls/trial, self-corrected tool rejections, end-to-end duration (s), API cost/trial ($), failure attribution (`vlm_invalid_tool`, `safety_abort`, perception/control tags) |

---

## 6. Deferred Future Extensions (Out of Current Scope)

Phases 0–5 intentionally keep their Layer-0 protocols open-ended so two major follow-on directions plug into `app/wiring.py` without architectural rework:

### 6.1 Stage 3: End-to-End VLA Benchmark (`SmolVLA`)
Once Phases 0–5 are validated on physical hardware, the modular stack directly supports an end-to-end Vision-Language-Action comparison:
- Optional ~$15–30 32×32 UVC **SO-101 wrist camera** upgrade (re-calibrating sag + adding camera link mass to `so101.xml`).
- Auto-collecting LeRobot-format demonstration episodes from the working Stage 1/2 stacker (in sim and/or live runs) without requiring a leader arm.
- Fine-tuning **SmolVLA** locally on the 5070 Ti (or via Phase 5's Vertex AI Custom Training adapter) behind a new System-1 `VlaPolicy` adapter for a 3-way paradigm comparison (*Modular YOLO+IK/RL* vs. *Gemini-ER System 2 + Skills* vs. *End-to-End SmolVLA*).

### 6.2 RBE 502: Model-Based & Compliant Control Extensions
Because System-1 motion tracking (`SegmentTracker`), placement interaction (`LoweringController`), and safety filtering (`ResidualSafetyShield`) sit behind Layer-0 protocols and an open-ended `--controller` selector, upcoming **WPI RBE 502 (Robot Control)** controllers can be benchmarked directly alongside `classical` and `residual_sac`:
- **Compliant / Admittance & Variable-Stiffness Lowering (Sim + Live SO-101):** Dynamically modulate STS3215 servo stiffness (`P_Coefficient` / torque limit) or position targets from servo load feedback during Level-2 placement to absorb 2–3 mm tower height/tilt errors without toppling.
- **Adaptive / Disturbance-Observer Control (Sim + Live SO-101):** Online estimation of payload mass and servo stiction hysteresis, enabling a controlled 3-way System-1 benchmark (*Classical PD+Gravity FF* vs. *Model-Based Adaptive/Admittance* vs. *Residual SAC*).
- **Torque-Level Computed Torque / Impedance Control (MuJoCo Sim):** Full nonlinear inverse-dynamics / torque-level controllers in `backends/sim/` (where raw joint torques are exposed, bypassing the position-commanded STS3215 bus constraint).
- **Control Barrier Function (CBF) Safety Filtering:** Formalizing `ResidualSafetyShield` as a stability/barrier-guaranteed safety filter wrapping learned System-1 and System-2 policies.

---

## 7. Production Robotics Guardrails (Preventing Geometry Drift, Shadow State & Multi-Module Failure Modes)

Deterministic geometry, coordinate frames, shadow state machines, and unverified transitions are the #1 source of subtle bugs and non-reproducible hardware failures in robotics. Across **Phases 0A–5**, all code and specs follow ten production robotics guardrails designed to catch bugs structurally rather than relying on mental 3D math or band-aid stacking:

1. **Single Source of Truth for Geometry (MJCF CAD vs. Calibration JSON vs. Object Geometry):**
   - **Robot-intrinsic CAD geometry** (link frames, `shoulder_pan` axis, `fixed_jaw_pad_site`, jaw-opening axis, nominal `robot_mount`) lives **once** in `models/so101/so101.xml` and is queried from `MjModel` via `RobotGeometry`—never duplicated as magic numbers across Python modules and never mixed with desk calibration.
   - **Measured physical calibration** (surveyed `table_z_world_m`, camera intrinsics/extrinsics, servo `kp`/stiction, V4L2 camera locks) lives in versioned `data/calibration/*.json` files and is injected into MuJoCo via `MjSpec` at startup.
   - **Object-dependent geometry** (`held=False` open-jaw `pick_pinch_point_b` vs. `held=True` closed-jaw `held_pinch_point_b`) is computed dynamically from the MJCF pad site + object `extents_m` in one shared helper used identically by planning (`hover`/`descend`/`retreat` vs. `lift`/`carry`/`lower`) and `SafetyMonitor`.
2. **True `WORLD`-Everywhere Coordinate & Typed Pixel Hygiene:**
   - Convert `mount_from_camera → world_from_camera` **once** immediately after raw desk-anchor registration (`anchor_camera()`); all multi-object perception, `SceneObservation`, `WorldModel`, planners, and collision checkers operate strictly in **`FrameId.WORLD`** and **fail fast** (`ValueError`) on mismatched frames.
   - Wrap ROI pixel crops in a typed `RoiTransform` (`to_roi` / `to_full_frame` / `from_norm_1000`) shared across synthetic rendering, YOLO-seg, and Gemini-ER `[y, x]` ray-casting so cropped and full-frame coordinates can never silently disagree.
3. **Single State Ownership, Derived Views & Encoder-Verified Recovery (No Shadow State Machines):**
   - Every physical fact has **one writer**: `LeRobotSo101Backend` owns robot pose/clock (`is_parked()` is derived from encoder `qpos`, never cached as a boolean), `SkillContext.commit_world()` is the sole mutator of `WorldModel` (automatically syncing `CollisionScene`), and `PlaceSkill._zero_stress_relax()` is the sole owner of zero-stress relax (`GuardedLoweringController` is a pure touchdown detector).
   - Commit `WorldModel` transitions (`mark_picked`, `mark_placed`) only **after** encoder confirmation—never inside `finally:`.
   - Route every exception/abort through one shared **`RecoveryManager`** using the **gripper encoder as ground truth** (never opening jaws mid-air during an arm sweep when a cube is physically held).
4. **Physics & Geometry Invariant Tests (Test Physical Truth, Not Hardcoded Numbers):**
   - Unit tests that only assert a hardcoded offset value still pass when an axis is flipped (`+Y` vs. `+X`). Every geometric or kinematic contract must have a **MuJoCo physical-invariant test** against the actual meshes/physics (e.g., asserting a jaw-release motion strictly increases fixed-jaw-mesh-to-cube clearance, asserting 4-branch `wrist_roll` closed-loop placement symmetry, and asserting frame-shift invariance).
5. **Anti-Band-Aid Policy (No Speculative Tweaks & No Double-Counted Margins):**
   - **No tweak without a measured failure:** Never add a heuristic knob (extra margins, lateral nudges, ad-hoc trims) "just in case." Every non-zero adjustment must trace to a recorded hardware failure and demonstrate measurable lift in an A/B ablation—otherwise delete it.
   - **Physical parameters only:** Prefer ruler/encoder-measurable physical quantities (`cube_side_m`, `pinch_clearance_m`, `kp`) over arbitrary fudge factors. Let closed-loop feedback (guarded lowering + relax, vision re-observation, Residual SAC, or compliant control) absorb remaining 1–2 mm mechanical slop.
   - **One margin in one place:** Never stack safety padding across packages (e.g., `SafetyMonitor.obstacle_clearance_m` already pads all static obstacles—do not add a second hidden inflation inside `WorldModel`).
   - **Frozen baseline + typed failure taxonomy:** Keep one minimal default config in Git and log explicit override diffs alongside a Layer-0 `FailureCategory(StrEnum)` in `trial.json`.
6. **Pre-Flight Hardware Health, Extrinsics-Drift & OOD Fail-Closed Watchdogs:**
   - Run an automated 2-second **pre-flight gate** at `--live` startup (verifying all 6 STS3215 motors respond, voltage is in band, PID/torque registers match calibration, and V4L2 focus/exposure locks actually stuck—failing closed rather than warning passively).
   - Check anchor-solved `world_from_camera` against calibrated baseline on every `Observe` (aborting with `CALIBRATION_DRIFT` on `> 2 mm` or `> 0.5°` camera bump), and fail closed (`OOD_SILHOUETTE`) when a tilted/cocked cube violates planar silhouette IoU.
7. **Train–Deploy Execution Parity & Versioned Artifact Manifests:**
   - Never duplicate observation math or release/FF ramp helpers between Gym training environments and live runners; both share `ObservationBuilder` and `control/step_helpers.py`.
   - Pair every learned artifact with a strict sidecar manifest (`manifest.json` for YOLO weights recording `roi_xyxy`, `max_stack_height`, `undistorted`, `imgsz`, dataset SHA; `PolicyMetadata` in `run_config.json` for SAC recording `obs_schema`, `downward_ff_scale`, `held_jaw_offset_m`, `vecnormalize_sha256`). Loaders **fail closed** on any mismatch (never silently skipping `VecNormalize`).
8. **Real-Time Control vs. Async VLM Isolation & Thermal Protection:**
   - Explicitly reset the control clock (`ctx.resume_control_clock()` → `backend.reset_control_clock()` + `anomaly.reset_continuity()`) after every stationary `Observe` burst or Vertex AI call so loop deadlines and `qvel` stay clean.
   - Run cloud VLM calls in a worker thread with hard timeouts, bounded retries, and 100 ms `AbortToken` polling (keeping E-stop live), and enforce a **park-before-think** rule so STS3215 servos do not overheat while waiting on API calls.
9. **Visual Verification, Shadow Mode (`--dry-run`) & Golden-Bag Replay CI:**
   - Render TCP axes, pick/held pinch points, detected wireframes, and `CollisionScene` boxes directly onto debug snapshots and `--sim` renders, and graduate every new YOLO, RL, or Gemini-ER module through live **`--dry-run` shadow mode** (camera + inference + planning + safety checks with motors unpowered) before enabling physical motion.
   - Save per-observation RGB frames, extrinsics, `WorldModel` snapshots, V4L2/servo readbacks, and VLM logs per live trial, and promote real hardware edge cases into frozen **`tests/replays/`** golden-bag regression tests run in `pytest`.
10. **Fault-Injection SIL ("Break Every Boundary on Purpose"):**
    - Maintain a fast `--sim` fault-injection suite verifying safe fail-closed behavior under 1-frame glare ghosts, ID permutations, occluded base cubes, grasp misses, carry slips, high lowering timeouts (verifying zero mid-air drop and synced `WorldModel`), and invalid/timed-out VLM responses.

---

## 8. Engineering Standards & Next Detailed Specs

All phases adhere strictly to `AGENTS.md` and repository CI gates:
- **TDD:** Write failing unit/integration tests first → implement → verify green.
- **Modularity & Typing:** Functions `<25` lines where practical, `ruff` McCabe complexity `<= 10`, `complexipy <= 10`, `pyright` standard mode, frozen dataclasses / `StrEnum`s, config-driven constants (no magic numbers).
- **Architecture Enforcement:** `pytest tests/test_architecture_boundaries.py` must stay green on every PR.
- **Academic Reporting:** Log sim-to-real visual, dynamics, and reasoning findings under `reports/findings/` at the end of Phases 2, 3, and 5.

### Planned Per-Phase Detailed Specs (in `docs/cube-stacking/`)
Once this high-level plan is approved, we will author focused, implementation-ready specs sequentially:
1. `docs/cube-stacking/phase_0a_geometry_and_guardrails_spec.md`
2. `docs/cube-stacking/phase_0_core_and_wiring_spec.md` *(Phase 0B)*
3. `docs/cube-stacking/phase_1_yolo_dataset_and_training_spec.md`
4. `docs/cube-stacking/phase_2_yolo_3d_perception_and_live_stacking_spec.md`
5. `docs/cube-stacking/phase_3_three_cube_rl_env_and_benchmark_spec.md`
6. `docs/cube-stacking/phase_4_gemini_er_agent_and_grounding_spec.md`
7. `docs/cube-stacking/phase_5_gcp_adapters_and_axis1_benchmarks_spec.md`
