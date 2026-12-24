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
| **Robot & Sensors** | Follower SO-101 + single fixed overhead Logitech C920s (1920×1080 @ 30 fps). No wrist camera or leader arm in Stages 1–2 (optional wrist-cam upgrade deferred to future Stage 3 SmolVLA). |
| **Objects & Fiducials** | 3 identical tagless blue 25.4 mm cubes; keep 70 mm desk anchor tags `0` & `6` for calibrated `base_from_camera`. |
| **Perception Lifting** | Class-agnostic `'cube'` **YOLO-seg** instance masks → existing 3D visible-face silhouette IoU fitter (`cube_cv.py` with `include_top_face=True`) + `WorldModel` spatial ID tracking & occlusion carry-forward. |
| **Perception Dataset** | Hybrid dataset: ~50–150 real overhead C920s photos (tabletop + 2-/3-cube stacks, semi-auto labeled) + domain-randomized MuJoCo synthetic renders with exact instance masks, trained locally on the RTX 5070 Ti. |
| **System 1 (Control)** | Benchmark both **Classical IK + Guarded Lowering** and a dedicated 3-cube **Residual SAC** policy (`SO101StackRealEnv` extended to 3 cubes, trained locally on the 5070 Ti). |
| **System 2 (Reasoning)** | **Vertex AI Gemini Robotics-ER 2** (`gemini-robotics-er-2-preview`, `location="global"`, `google-genai` via ADC) driving a **Strict Bounded Tool Sandbox** over `SkillKit`, compared against the deterministic `StackingTask` FSM. |
| **Benchmarks** | (1) Offline perception ablation on saved C920s frames, (2) Classical vs. Residual SAC 3-cube stacking, (3) Axis 1 natural-language spatial/structural stacking & unstacking (`FSM` vs. `Gemini-ER 2`). |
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
| **Phase 0** | Foundation | **Core Contracts, 3-Axis Wiring & Live Multi-Object Observer** | Your live camera and CLI can now track 3 cubes at once (instead of just 1), with plug-and-play switches ready to swap detectors, planners, and controllers. | Layer-0 protocols/DTOs, `agents/` & `cloud/` boundary allow-list, `UsbObservationSource` with spatial ID tracking & occlusion carry-forward, 3-axis CLI wiring. | Full `pytest` (including AST boundaries, `pyright`, `ruff`, `complexipy <= 10`) green; `--task stacking --sim --rung c` passes; live `--task stacking --live --rung a` captures multi-object observations cleanly. |
| **Phase 1** | Stage 1 (Data & Model) | **Hybrid Dataset Pipeline & Local YOLO-seg Training (5070 Ti)** | You have a custom YOLO-seg model trained locally on your 5070 Ti that accurately outlines each identical blue cube on your desk — even when stacked and touching. | MuJoCo domain-randomized synthetic mask generator (1–3 identical blue cubes, tabletop & stacked), real C920s capture/semi-auto labeling workflow, local 5070 Ti YOLO-seg trainer & checkpoint repo. | Validation mask mAP & instance-separation gate met on held-out real tabletop + 2-/3-cube stacked blue-cube photos. |
| **Phase 2** | Stage 1 (Perception + Live) | **YOLO-seg 3D Localizer, Offline Perception Ablation & Live Classical 3-Cube Stacking** | Your real SO-101 arm stacks 3 tagless blue cubes into a tower end-to-end using YOLO + classical control, backed by hard numbers comparing YOLO vs. AprilTags and HSV. | `YoloCubeSegmenter` + `YoloMultiObjectLocalizer` (`MultiObjectStage` → `fit_cube_pose_iou(include_top_face=True)`), offline perception ablation script, supervised live classical 3-cube stacking. | Offline ablation achieves `<2.0 mm` XY / `<2.0°` yaw & high recall on tagless tabletop + stacked cubes; live `--task stacking --perception yolo_seg --controller classical --rung c` completes 3-cube stack; logged to `reports/`. |
| **Phase 3** | Stage 1 (System-1 RL) | **3-Cube Stacking RL Environment & Classical-vs-Residual-SAC Benchmark** | You have a 3-cube Residual SAC policy trained on your 5070 Ti and real-world evidence showing whether RL improves stacking accuracy over classical control alone. | 3-cube `SO101StackRealEnv` (`target_level ∈ {1, 2}` curriculum + 3-cube `CollisionScene` + nominal shield), 5070 Ti SAC training, paired sim & live Classical vs. Residual SAC benchmark. | Paired nominal + DR sim acceptance gate passes for Level 1 & Level 2; live Classical vs. Residual SAC comparison recorded in `reports/`. |
| **Phase 4** | Stage 2 (System-2 Brain) | **Vertex AI Gemini Robotics-ER 2 Agent, Bounded Tool Sandbox & Grounding** | You can type plain-English goals (like *"stack the leftmost cube on the rightmost cube"*) and watch Gemini Robotics-ER 2 on Vertex AI safely plan and verify the moves in sim, plus benchmark ER 2's visual pointing vs. YOLO. | Layer-2 `agents/` (`GeminiRoboticsErPlanner` on Vertex AI `location="global"`, `FsmTaskPlanner`, strict bounded tool sandbox), `GeminiErObjectLocalizer` pointing adapter, expanded offline perception ablation. | Deterministic mocked tests verify tool validation, safety gating & layer purity; offline ablation adds `Gemini-ER` & `Gemini-ER + YOLO-seg`; `--sim --planner gemini_er --goal "..."` executes end-to-end. |
| **Phase 5** | Stage 2 (GCP + Portfolio) | **Axis 1 Live Benchmarks, Optional GCP Adapters (`cloud/`) & Portfolio Release** | Your real SO-101 executes open-ended natural-language stacking/unstacking commands via Vertex AI, with optional GCS/Vertex AI training adapters and a finished portfolio & paper write-up. | Layer-2 `cloud/` (`GcsArtifactStore` + Vertex AI Custom Training job spec), live Axis 1 natural-language spatial/structural benchmarks (`FSM` vs. `Gemini-ER 2`), consolidated paper & portfolio docs. | Live Axis 1 trials & full 3-axis benchmark tables published in `reports/`; optional GCS sync & Vertex AI training spec validated; full CI/test suite green. |

---

## 4. Phase-by-Phase Scope Breakdown

### Phase 0: Core Contracts, 3-Axis Wiring & Live Multi-Object Observer
- **What you get:** Your live overhead camera and CLI can now see and track 3 cubes at once (instead of being locked to 1 cube + a destination tag), and you have clean plug-and-play switches (`--perception`, `--planner`, `--controller`) ready to swap in YOLO, RL, and Gemini-ER without breaking pick-and-place.
- **Why first:** Closes the critical gap identified in the current codebase — `app/wiring.py::_build_live_observer()` still hardcodes single-cube `UsbEstimateSource` (`object_id="cube_0"`, destination tag required) — and locks in the Layer-0 interfaces before adding ML or cloud dependencies.
- **Scope:**
  - Add pure Python/NumPy Layer-0 DTOs & protocols in `core/`: `SceneImage` (optional raw RGB attachment for VLM/CV inspection), `LocalizationSource.YOLO_SEG` and `LocalizationSource.GEMINI_ER`, `ObjectMaskDetector`, `EmbodiedPlanner`, `SymbolicToolCall`, `ArtifactStore`.
  - Register `agents` and `cloud` in `tests/test_architecture_boundaries.py` as Layer-2 siblings (`frozenset({"core", "config"})`) and extend `app` allow-list.
  - Implement `UsbObservationSource` wired to `PlanarLocalizer.observe_frame(require_destination=False)` + `MultiObjectLocalizer` + `StationaryObservationCapturer`.
  - Add **pure-source burst filtering**, **spatial nearest-neighbor ID association** (for identical blue cubes across `Observe` calls), and **`WorldModel` geometric occlusion carry-forward** when a base cube is partially occluded beneath a stacked cube.
  - Extend `app/wiring.py` and `scripts/runs/run_task.py` with the 3-axis flags (`--perception`, `--planner`, `--controller`, `--goal`) using existing implementations as defaults so zero existing workflows regress, keeping `--controller` backed by an open-ended System-1 controller registry (`SegmentTracker` / `LoweringController` protocols) for future RBE 502 and VLA controllers.
- **Risks & Mitigations:** Keep `core/` strictly free of `cv2`, `torch`, `ultralytics`, `google-genai`, and `google-cloud-storage` (enforced automatically by `test_core_layer_is_pure_python_and_numpy_only`).

### Phase 1: Hybrid Dataset Pipeline & Local YOLO-seg Training (5070 Ti)
- **What you get:** A working, locally trained YOLO-seg model (built on your 5070 Ti from ~50–150 real desk photos + simulated MuJoCo images) that cleanly outlines each identical blue cube on your desk — even when two or three are stacked and touching.
- **Why separate from live integration:** Decoupling data generation, labeling, and model validation lets us verify instance separation on **touching identical blue stacked cubes** offline before putting the model in a closed-loop hardware run.
- **Scope:**
  - **MuJoCo Synthetic Generator (`scripts/perception/`):** Render overhead views from the calibrated C920s camera extrinsics/intrinsics with domain randomization (lighting, shadows, wood/desk texture, camera pose jitter, 1–3 blue cubes on table and in 2-/3-cube stacks) exporting exact YOLO-seg polygon labels automatically from MuJoCo segmentation IDs.
  - **Real Overhead Capture & Semi-Auto Labeling:** Capture ~50–150 real C920s frames across the workspace (single cubes, scattered 3 cubes, touching neighbors, 2-cube & 3-cube stacks, varied room lighting/shadows) and bootstrap instance masks locally on the 5070 Ti using **SAM 3.1** (`facebook/sam3.1`, promptable concept segmentation via text prompt `"blue cube"` + point refinement on stacked seams) with human visual review.
  - **Local 5070 Ti Training Pipeline:** Train a lightweight class-agnostic `'cube'` YOLO-seg model (e.g., `yolo11n-seg` / `yolo11s-seg`) locally on the RTX 5070 Ti, storing versioned weights and dataset provenance JSON under `models/perception/`.
- **Risks & Mitigations:** Identical blue cubes stacked directly on top of each other can cause under-segmentation if training data is mostly isolated tabletop cubes; explicitly oversample 2-cube and 3-cube stacked configurations and touching pairs in both synthetic and real splits.

### Phase 2: YOLO-seg 3D Localizer, Offline Perception Ablation & Live Classical 3-Cube Stacking
- **What you get:** Your physical SO-101 arm reliably picks up and stacks 3 tagless blue cubes into a tower end-to-end using YOLO + classical control — plus an automated benchmark chart proving quantitatively how much better YOLO-seg is than AprilTags and color thresholding on your real desk photos.
- **Why this milestone matters:** Delivers the first complete physical milestone — **tagless 3-cube stacking on the real SO-101** — plus hard numbers proving YOLO-seg's lift over AprilTags and HSV-CV.
- **Scope:**
  - Implement `YoloCubeSegmenter` (`ObjectMaskDetector`) and `YoloMultiObjectLocalizer` (`MultiObjectStage`) in `perception/`:
    - Runs YOLO-seg on the stationary overhead frame, filters detections to the calibrated workspace, and passes each instance mask to `fit_cube_pose_iou()` with `include_top_face=True` (since cubes are tagless blue on all faces).
    - Evaluates candidate stack heights (`0, 1, 2`) guided by `WorldModel` support priors, resolving instance-to-ID mapping via spatial proximity and preserving occluded lower cubes via `WorldModel` carry-forward.
  - Build the **Offline Perception Ablation Script** (`scripts/perception/ablate_detectors.py`): runs `AprilTag`, `HSV-CV`, **zero-shot `SAM 3.1 + 3D Silhouette`** (foundation segmenter baseline), and fine-tuned **`YOLO-seg + 3D Silhouette`** on a frozen set of real annotated C920s frames and reports recall %, XY/yaw error (mm/deg), VRAM, and per-frame latency (ms).
  - Validate live physical 3-cube stacking progressively: **Rung A** (tower hover) → **Rung B** (2-cube stack) → **Rung C** (3-cube stack) using `--perception yolo_seg --controller classical`.
- **Risks & Mitigations:** Monocular height ambiguity on un-prioritized first frames is minimized by starting with cubes on tabletop (`level=0`) or matching against known support footprints; any pose failing minimum silhouette IoU fails closed cleanly with saved debug overlays.

### Phase 3: 3-Cube Stacking RL Environment & Classical-vs-Residual-SAC Benchmark
- **What you get:** A dedicated 3-cube stacking RL policy trained locally on your 5070 Ti, and side-by-side sim + real-world results answering whether learned residual corrections actually beat pure classical control on Level-1 and Level-2 placements.
- **Why here:** With live classical 3-cube stacking working, we know the real physical error floor (sag, stiction, contact bounce on Level 1 & Level 2) and can rigorously measure whether a 3-cube **Residual SAC** policy improves success rate and placement precision.
- **Scope:**
  - Extend `SO101StackRealEnv` (`src/rbe_501_so101/tasks/stacking/env.py`) to spawn all 3 cubes (`cube_0`, `cube_1`, `cube_2`) and support a **Level 1 + Level 2 curriculum** (`target_level ∈ {1, 2}`, placing `cube_2` onto a pre-seated 2-cube tower with both `cube_0` and `cube_1` in the nominal shield's `CollisionScene`).
  - Keep the canonical **139D** hardware-observable observation contract (enabling warm-start/fine-tuning from existing `pick_place` SAC checkpoints as well as from-scratch training) and isolated nominal `MjModel` safety shield.
  - Train locally on the RTX 5070 Ti via `scripts/runs/train.py --task stacking`, pass the paired nominal + domain-randomized sim acceptance gate across Level 1 & Level 2, and benchmark **Classical vs. Residual SAC** on both `--sim` SIL and supervised `--live` 3-cube stacking.
- **Risks & Mitigations:** Level-2 tower disturbance is far more sensitive than Level-1; include multi-cube tower-shift penalties and realistic contact friction/table-jitter domain randomization during training.

### Phase 4: Vertex AI Gemini Robotics-ER 2 Agent, Bounded Tool Sandbox & Grounding
- **What you get:** You can type plain-English instructions (like *"stack the leftmost cube on the rightmost cube"* or *"unstack the tower"*) and watch Gemini Robotics-ER 2 on Vertex AI reason about the desk, invoke your robot skills inside a hard safety sandbox, and verify each step in simulation — plus benchmark Gemini-ER's built-in visual pointing directly against YOLO.
- **Why this is the System-2 inflection point:** Replaces hardcoded task logic with an embodied cognitive reasoner running on **Vertex AI**, while keeping deterministic millimeter execution and hard physical safety guarantees completely intact.
- **Scope:**
  - Create Layer-2 `agents/` package (`core` + `config` imports only):
    - `VertexGeminiErClient` using `google-genai` targeting **Vertex AI** (`location="global"`, ADC credentials) with model `gemini-robotics-er-2-preview` (configurable via env/config).
    - `GeminiRoboticsErPlanner` implementing Layer-0 `EmbodiedPlanner`: ingests the natural-language `--goal`, latest overhead image, and structured `WorldModel` state, and emits typed symbolic tool calls + visual verification assessments.
    - `BoundedToolSandbox`: strictly validates and executes only `{observe, pick, place_on, place_on_table, park, finish, abort}`, enforces max-step and max-API-call budgets, routes every motion through `SkillKit` + `SafetyMonitor` + `ResidualSafetyShield` + `AbortToken`, and supports `--confirm-each-tool` on live hardware.
    - `FsmTaskPlanner` adapter wrapping deterministic task execution behind the same `EmbodiedPlanner` protocol for clean A/B comparison.
  - Add `GeminiErObjectLocalizer` in `perception/`: calls `gemini-robotics-er-2-preview` spatial pointing (`[y, x]` on `[0, 1000]` grid) to support (a) **Gemini-ER Pointing → Ray-Plane** baseline and (b) **Gemini-ER Semantic Selection → YOLO-seg/3D Silhouette** refinement for disambiguating spatial references over identical blue cubes.
  - Expand the **Offline Perception Ablation Script** to compare all detectors (`AprilTag` vs. `HSV-CV` vs. `SAM 3.1` vs. `YOLO-seg` vs. `Gemini-ER Pointing` vs. `Gemini-ER + YOLO-seg`) including API latency and cost per call.
- **Risks & Mitigations:** VLM hallucinations or invalid coordinates cannot cause unsafe motion because the sandbox rejects unknown object IDs/out-of-workspace targets before planning, and `SafetyMonitor`/`CollisionScene` enforces hard geometric clearances independently of the VLM.

### Phase 5: Axis 1 Live Benchmarks, Optional GCP Adapters (`cloud/`) & Portfolio Release
- **What you get:** Your real physical SO-101 executes open-ended natural-language stacking and unstacking tasks driven by Vertex AI, you have optional drop-in GCP tooling (GCS artifact sync + a ready-to-run Vertex AI training job spec), and your repo and `reports/` paper contain the complete benchmark tables and demo-ready portfolio story.
- **Why finish here:** Closes the loop with reproducible quantitative proof across all three stack layers, clean cloud-readiness on GCP, and a polished public portfolio & academic write-up.
- **Scope:**
  - Create Layer-2 `cloud/` package (`core` + `config` imports only):
    - `LocalArtifactStore` (default) and optional `GcsArtifactStore` implementing Layer-0 `ArtifactStore` for syncing YOLO datasets, trained checkpoints, and trial telemetry JSONs to/from Google Cloud Storage.
    - Reproducible **Vertex AI Custom Training** job config/launcher (`configs/cloud/` + thin CLI) mirroring local 5070 Ti YOLO-seg and Residual SAC training jobs so cloud GPU scale-out requires zero code changes.
  - Execute the **Axis 1 Natural-Language Spatial/Structural Benchmark** (`--planner fsm` vs. `--planner gemini_er`) in `--sim` SIL and live hardware across standardized spatial prompts over 3 identical blue cubes:
    1. Standard 3-cube stack (*"stack all three cubes into a tower at the center"*) — baseline parity + latency/cost comparison.
    2. Spatial selection (*"stack the leftmost cube onto the rightmost cube, leave the middle cube alone"*).
    3. Partial stack (*"build a 2-cube tower using the two closest cubes"*).
    4. Unstack & arrange (*"unstack the tower and place all three cubes in a row on the table"*).
  - Update `reports/` with full quantitative results (perception ablation, System-1 Classical vs. Residual SAC, System-2 Axis 1 FSM vs. Gemini-ER 2, sim2real dynamics & perception findings) and polish the repository README/demo artifacts.

---

## 5. Evaluation & Benchmark Matrix

| Benchmark Suite | What Varies | Controlled Constants | Key Metrics Logged (`reports/`) |
| :--- | :--- | :--- | :--- |
| **1. Offline Perception Ablation** | `AprilTag` vs. `HSV-CV` vs. `SAM 3.1 + 3D` vs. `YOLO-seg + 3D` vs. `Gemini-ER Pointing` vs. `Gemini-ER + YOLO-seg` | Identical saved C920s frames (tabletop, shadows, rotated, 2- & 3-cube stacks) | Detection/recall rate (%), XY error (mm), yaw error (deg), latency (ms), VRAM, API cost ($) |
| **2. System-1 3-Cube Stacking** | `Classical IK + Guarded Lowering` vs. `3-Cube Residual SAC` | Same `YOLO-seg` perception, `FSM` planner, SO-101 arm & 3 blue cubes (`--sim` & `--live`) | Level-1 & Level-2 success rate (%), final XY alignment (mm), base shift (mm), retries, shield clip rate |
| **3. System-2 Axis 1 Generalization** | `Deterministic FSM` vs. `Vertex AI Gemini Robotics-ER 2` | Same `YOLO-seg` perception, best System-1 controller, identical `SkillKit` & `SafetyMonitor` | Goal completion rate (%) across 4 prompt families, tool calls/trial, end-to-end duration (s), API cost/trial ($), safety aborts |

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

## 7. Engineering Standards & Next Detailed Specs

All phases adhere strictly to `AGENTS.md` and repository CI gates:
- **TDD:** Write failing unit/integration tests first → implement → verify green.
- **Modularity & Typing:** Functions `<25` lines where practical, `ruff` McCabe complexity `<= 10`, `complexipy <= 10`, `pyright` standard mode, frozen dataclasses / `StrEnum`s, config-driven constants (no magic numbers).
- **Architecture Enforcement:** `pytest tests/test_architecture_boundaries.py` must stay green on every PR.
- **Academic Reporting:** Log sim-to-real visual, dynamics, and reasoning findings under `reports/findings/` at the end of Phases 2, 3, and 5.

### Planned Per-Phase Detailed Specs (in `docs/cube-stacking/`)
Once this high-level plan is approved, we will author focused, implementation-ready specs sequentially:
1. `docs/cube-stacking/phase_0_core_and_wiring_spec.md`
2. `docs/cube-stacking/phase_1_yolo_dataset_and_training_spec.md`
3. `docs/cube-stacking/phase_2_yolo_3d_perception_and_live_stacking_spec.md`
4. `docs/cube-stacking/phase_3_three_cube_rl_env_and_benchmark_spec.md`
5. `docs/cube-stacking/phase_4_gemini_er_agent_and_grounding_spec.md`
6. `docs/cube-stacking/phase_5_gcp_adapters_and_axis1_benchmarks_spec.md`
