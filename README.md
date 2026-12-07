# RBE 501 — SO-101 Sim2Real Manipulation Stack

This repository implements a vision-guided, sim-to-real manipulation stack for the 5-DOF (+ 1-DOF gripper) **SO-101** robot arm. It pairs a hardware-calibrated MuJoCo simulator with classical inverse kinematics, pre-planned trajectories, geometric safety shielding, and residual reinforcement learning (SAC) so policies trained in simulation transfer directly to the physical robot with identical control and observation pipelines. The codebase also supports an academic study examining sim-to-real dynamics gaps (actuator sag, static friction, command latency, and contact dynamics), with findings logged under `reports/`.

> **Current status:** Only the **pick-and-place** task (`pick_place`) currently works end-to-end. The codebase has been refactored into a multi-task architecture with a multi-cube `stacking` plugin in progress, but stacking is not yet validated as a working physical task.

---

## High-Level Architecture

The active package (`src/rbe_501_so101/`) is organized as a strict downward-only layered architecture enforced by AST boundary tests (`tests/test_architecture_boundaries.py`):

```mermaid
flowchart TB
    L4["Entrypoints & Composition Root<br/>scripts/ · app/"]
    subgraph L3 ["Orchestration & Learning"]
        direction LR
        TASKS["tasks/<br/>skills · pick_place · stacking"]
        RL["rl/<br/>SAC training · eval · policy repo"]
    end
    subgraph L2 ["Domain Subsystems & Adapters"]
        direction LR
        CAL["calibration/"]
        SAF["safety/"]
        PER["perception/"]
        PLN["planning/"]
        CTL["control/"]
        BCK["backends/ · envs/ · hardware/"]
    end
    L1["Robot Kinematics & Static Mechanics<br/>kinematics/"]
    L0["Pure Domain Types & Port Protocols<br/>core/ (Python + NumPy only)"]

    L4 --> L3
    L4 --> L2
    TASKS --> L0
    RL --> L0
    L2 --> L1
    L2 --> L0
    L1 --> L0
```

- **Protocol-driven boundaries:** Shared domain types, coordinate frames, world state, and interfaces (`Protocol`s) live in `core/`. Hardware-portable task orchestration (`tasks/skills/`, task state machines) and the core RL trainer/repository depend only on those protocols.
- **Sim/real parity:** Training, physics software-in-the-loop (`--sim`), and live hardware execution (`--live`) share the same trajectory planner, residual segment tracker, 139D hardware-observable state representation, and geometric safety shield.
- **Legacy isolation:** Earlier course milestones (reach-only studies, pick-lift prototypes, heavy-cube mass study, and `v1` environments) are quarantined under `src/rbe_501_so101/legacy/` and `pick_place/`.

---

## Key System Flows

### 1. Inverse Kinematics & Static Mechanics (`kinematics/`)

All inverse kinematics and static gravity modeling live in **`kinematics/`**, operating on MuJoCo's SO-101 kinematic model (`models/so101/so101.xml`) using isolated scratch states (`MjData`) so kinematic queries never disturb the active physics simulation:

- **Position & Pinch-Point IK:** Damped least-squares solvers compute arm joint angles (`shoulder_pan` through `wrist_roll`) within joint limits for either the gripper TCP site or the physical jaw pinch point (accounting for the offset between the stationary gripper body and where the fingers grip a cube), with optional top-down approach constraints.
- **Jaw-Axis-Aligned IK:** Extends pinch-point IK with a cube-face alignment objective so the gripper jaws open square to the nearest face of a rotated cube while prioritizing Cartesian accuracy and staying within approach-tilt bounds.
- **Static Gravity Torque Model:** Computes zero-velocity joint holding torques (`qfrc_bias`) at any configuration. Both the trajectory/tracking stack (for bounded gravity feedforward compensation) and the servo friction model (for load-dependent stiction) consume this model.

### 2. Dynamical Model of the System (`models/so101/`, `calibration/`, `backends/sim/`, `envs/`)

Rather than relying on idealized rigid-body actuators, the simulator models the real SO-101's mechanics in two layers calibrated directly from physical hardware experiments:

```text
Commanded Δq ─▶ Delay & Encoder Quantization ─▶ Servo Effects (LeRobot Clip + STS3215 Stiction) ─▶ MuJoCo Rigid-Body Physics (1 ms)
```

1. **Rigid-Body & Contact Physics (`models/so101/`, `backends/sim/`, `envs/`):**
   - MuJoCo simulates the arm, shifted physical tabletop, and free-body cube(s) at 1 ms substeps with gravity enabled (`gravcomp="0"`) and actuator stall-torque caps so the arm sags under weight like the real robot.
   - `backends/sim/` dynamically compiles multi-cube scenes via `MjSpec` with configured cube dimensions, masses, and dual gripper-pad contact geoms.
2. **Hardware-Identified Servo & Sensing Effects (`backends/sim/`, `envs/`, `calibration/`):**
   - **Calibrated stiffness & sag:** Per-joint proportional actuator stiffness (`kp`) is fit from real-arm sag measurements (`calibration/` → `data/calibration/actuator_calibration.json`).
   - **STS3215 stiction hysteresis:** Modeled as load-dependent play/hysteresis on the effective servo goal (widening with gravity holding torque), capturing how real servos stop short on whichever side they approached from.
   - **LeRobot relative goal clipping & joint windows:** Replicates the real bus's per-step relative target clip and tightened hardware joint limits.
   - **Latency & sensing:** Models whole-step USB command delay and encoder quantization, recomputing joint velocities and TCP pose from quantized angles just as the real backend does.
   - **Domain randomization:** During RL training, episodes randomize joint stiffness, stiction strength, command delay, cube mass, and tabletop height jitter around the calibrated nominal model.
3. **Unified Calibration Bundle (`calibration/`):**
   - Startup loads, cross-validates, and SHA-256 hashes all four physical calibration artifacts (camera/desk setup, joint-angle mapping, actuator dynamics, and gripper thresholds) so simulation, training, and hardware stay consistent.

### 3. Trajectory Planning (`planning/`, `kinematics/`, `safety/`)

Before the robot executes a manipulation motion, **`planning/`** builds a complete, smooth, safety-verified joint trajectory from the observed start and target poses:

1. **Workspace Validation:** Checks target positions against radial and azimuth bounds around the `shoulder_pan` axis.
2. **Geometric Path Construction:** Generates cylindrical arcs (interpolating in `(r, θ, z)` around the base pan axis) for wide horizontal travel so the arm never dips into inner singularities, and linear Cartesian paths for vertical approach, descent, lift, lower, and retreat phases.
3. **Multi-Branch IK Selection:** Queries `kinematics/` across the four symmetric 90° `wrist_roll` branches to pick a continuous joint-space solution that respects joint limits across the whole transfer (including optional target yaw alignment).
4. **Time Scaling:** Resamples joint waypoints using smooth velocity profiles (minimum-jerk, trapezoidal, or linear) onto the 30 Hz control grid.
5. **Pre-Motion Clearance Check:** Verifies every planned waypoint through `safety/` against both the tabletop and any static obstacles in the current `CollisionScene`.

### 4. RL Training (`envs/`, `tasks/`, `rl/`, `app/`, `scripts/runs/train.py`)

RL does **not** control the robot from scratch. Instead, a **Soft Actor-Critic (SAC)** policy learns bounded 5D arm-joint **residual corrections** on top of the pre-planned trajectory plus gravity feedforward during active manipulation phases (`descend`, `lift`, `carry`, `lower`):

```text
app/ (Env Factory) ─▶ Gymnasium Env (envs/ or tasks/)
                          ├── Realistic MuJoCo Backend (DR: stiffness, stiction, delay, mass, table Z)
                          ├── PhysicalTrajectoryPlanner (pre-planned nominal segments)
                          ├── ResidualSegmentTracker (shared 139D hardware-observable obs + gravity FF)
                          └── ResidualSafetyShield (isolated nominal unjittered MuJoCo model)
                                   ▲
                                   │ 5D residual action ∈ [-1, 1]
                           rl/ (SB3 SAC + Eval Gate)
```

- **Shared control & observation contract:** Training environments delegate every 30 Hz step to the same `control/` residual tracker and 139D frame-stacked observation builder used on hardware. Observations contain only hardware-measurable signals (encoder positions/velocities, command-vs-measured lag, previous residuals, reference/Cartesian errors, phase indicators, and grasp state)—no privileged simulation state.
- **Isolated nominal safety shield:** The `safety/` shield inside the training environment runs on a separate **nominal (unjittered)** MuJoCo model so randomized tabletop height jitter cannot leak privileged desk-height information into the shield.
- **Training & Acceptance Gate (`rl/`):** `rl/` trains SAC over vectorized environments, saves task-tagged checkpoints (`run_config.json`, SAC weights, frozen `VecNormalize` statistics), and runs paired nominal and domain-randomized evaluations comparing the learned policy against the classical zero-residual baseline.

### 5. Inference & Execution (`app/`, `tasks/`, `perception/`, `planning/`, `control/`, `safety/`, `hardware/`, `backends/sim/`)

Inference uses one unified execution pipeline that runs identically in **closed-loop physics software-in-the-loop (`--sim`)** and **supervised live hardware (`--live`)**:

```text
app/wiring.py (loads calibration bundle + optional RL policy, injects sim or live adapters)
       │
       ▼
tasks/ (PickPlaceTask: Park ─▶ Observe ─▶ Pick ─▶ Place ─▶ Park)
       ├── Observe: perception/ localizes cube & target ─▶ updates WorldModel & CollisionScene
       ├── Plan:    planning/ computes safe joint trajectory
       └── Execute (30 Hz loop):
              control/ (139D obs ─▶ frozen rl/ policy ─▶ + gravity FF)
                 ─▶ safety/ (binary-search residual shield + table/obstacle check + abort check)
                 ─▶ hardware/ (LeRobotSo101Backend ─▶ USB Servo Bus OR MuJoCo SimJointBus)
```

1. **Composition Root (`app/`):** Validates the calibration bundle, loads an optional task-compatible RL checkpoint from `rl/` (or runs with zero residual for the classical baseline), and wires either:
   - **`--live`:** Real USB camera (`perception/`), physical LeRobot servo bus (`hardware/`), and cooperative keyboard/OS-signal e-stop (`safety/`).
   - **`--sim`:** Multi-cube realistic MuJoCo scene (`backends/sim/`), simulated joint bus (`hardware/`), and simulated scene observer (`perception/`).
2. **Skill Orchestration (`tasks/`):** Executes a progressive safety ladder — **Rung A** (hover), **Rung B** (pick & lift), **Rung C** (full pick-and-place) — by composing reusable `Park`, `Observe`, `Pick`, and `Place` skills with bounded retries and safe-park recovery.
3. **Stationary Perception (`perception/`):** With the arm parked out of the camera's view, captures calibrated frames and localizes the cube and workspace anchors (hybrid AprilTag + OpenCV silhouette pipeline on hardware; live simulator poses in `--sim`), updating the `WorldModel` and `CollisionScene`.
4. **30 Hz Tracking, Guards & Safety (`control/`, `safety/`, `hardware/`):**
   - Tracks planned segments through `ResidualSegmentTracker`, applying frozen RL residuals (if provided) and gravity feedforward, then projecting commands through `ResidualSafetyShield` (binary-search scaling if a residual approaches joint, table, or obstacle limits).
   - Uses calibrated gripper encoder feedback for grasp confirmation and slip detection, and runs proprioceptive guarded lowering during placement.
   - `LeRobotSo101Backend` enforces rate/joint limits, safety checks before every bus write, periodic motor telemetry checks, and safe ramp-to-rest on any abort. Every trial saves structured telemetry JSON for inspection and replay.

---

## High-Level Module Reference

### Core Package (`src/rbe_501_so101/`)

| Module | Layer | Responsibility |
| :--- | :---: | :--- |
| `core/` | 0 | Framework-free (Python + NumPy only) domain types, coordinate frames/transforms (`WORLD`, `ROBOT_MOUNT`, `CAMERA`), `WorldModel`, `CollisionScene`, calibration data models, and all port `Protocol` interfaces. |
| `kinematics/` | 1 | MuJoCo index caching, position/pinch-point/jaw-axis damped least-squares IK solvers, and the static gravity-torque feedforward model. |
| `calibration/` | 2 | Repositories and procedures for camera intrinsics, desk/physical setup, joint-angle mapping, actuator stiffness/stiction fitting, gripper thresholds, and the unified `RobotCalibrationBundle` with SHA-256 provenance. |
| `safety/` | 2 | Geometric table and OBB obstacle clearance monitoring (`SafetyMonitor`), binary-search `ResidualSafetyShield`, cooperative abort tokens (keyboard + OS signals), and runtime anomaly detection. |
| `perception/` | 2 | USB camera capture, AprilTag detection, planar ray-plane localization, OpenCV cube localization, hybrid multi-object stationary capture, overlay rendering, and the physics-SIL `SimSceneObserver`. |
| `planning/` | 2 | Workspace validation, cylindrical/linear Cartesian path generation, 4-branch `wrist_roll` IK trajectory planning, smooth time-scaling profiles, and pre-motion clearance verification. |
| `control/` | 2 | Shared 30 Hz `ResidualSegmentTracker`, 139D hardware-observable frame-stacked observation builder, encoder-based grasp/slip guard, and proprioceptive guarded lowering controller. |
| `backends/` | 2 | Multi-object MuJoCo `MjSpec` scene builder and realistic physics backend (stiction, delay, encoder quantization, and domain randomization) backing both RL environments and `--sim` SIL. |
| `envs/` | 2 | Gymnasium environments and simulation wrappers, including the active `SO101PickPlaceReal-v0` environment, actuator calibration loading, servo effects, perturbation wrappers, and open-loop sim-to-real replay utilities. |
| `hardware/` | 2 | Physical LeRobot USB servo bus (`LeRobotJointBus`), physics-backed `SimJointBus`, `LeRobotSo101Backend` (guarded ramping, rate/limit clipping, telemetry), sag data collection/analysis, and operator tools. |
| `tasks/` | 3 | Composable, protocol-only manipulation skills (`Park`, `Observe`, `Pick`, `Place`), the working `pick_place` task & trial repository, and the in-progress `stacking` task & environment. |
| `rl/` | 3 | Task-agnostic SAC training, paired nominal/domain-randomized evaluation gates, task-tagged checkpoint repository (`TaskPolicyRepository`), frozen `VecNormalize` policy wrapper, and training plots. |
| `app/` | 4 | Composition root: `TaskRegistry`, `build_task_runner()` (wiring `--sim` physics SIL vs. `--live` hardware), calibration bundle loader, and picklable Gymnasium environment factories for vectorized RL training. |
| `legacy/` | — | Quarantined historical prototypes and earlier course milestone code kept isolated from the active stack. |

### Supporting Directories

| Directory | Purpose |
| :--- | :--- |
| `scripts/` | Thin CLI entrypoints: unified `scripts/runs/` (`train.py`, `run_task.py`), `scripts/calibration/`, `scripts/tools/` (`jog.py`, `inspect_camera.py`, `replay_trials.py`), `scripts/train_real_pick_place.py`, and `scripts/sim2real/` collection & analysis utilities. |
| `configs/` | Hardware workspace & camera setup configuration (`configs/vision/physical_setup.json` and template). |
| `models/` | SO-101 MJCF robot/scene definition (`models/so101/so101.xml`), meshes, and saved pick-and-place RL policy runs. |
| `data/` | Calibration JSON artifacts (`data/calibration/`), target sets, and recorded trial logs (`data/pick_place_trials/`). |
| `docs/` | Design specs and handoff guides (including the [architecture refactor spec](docs/architecture_refactor_and_stacking_spec.md), [physical pick-and-place transfer spec](docs/physical_pick_place_transfer_spec.md), and [hybrid cube perception spec](docs/hybrid_cube_perception_spec.md)). |
| `reports/` | Sim-to-real dynamics findings, assumptions, and experimental notes supporting the academic paper (see [`reports/README.md`](reports/README.md)). |
| `tests/` | Unit, integration, sim/real parity, and AST architecture-boundary tests (`pytest`). |
| `pick_place/` | Standalone historical heavy-cube mass study (archived separately from the active stack). |

---

## Quick Start

Activate the environment (devcontainer conda `lerobot` env or host `uv sync`), then run from the repository root. See [`HOWTO.txt`](HOWTO.txt) for full setup, calibration, and hardware safety instructions.

```bash
# Train a residual SAC pick-and-place policy
python3 scripts/runs/train.py --task pick_place --run-dir models/real_pick_place/my_run --timesteps 100000

# Closed-loop physics SIL dry-run (never connects to hardware)
python3 scripts/runs/run_task.py --task pick_place --rung c --sim --policy models/real_pick_place/sac_100k_v2_s0

# Supervised live hardware run (start with --rung a, then b, then c)
python3 scripts/runs/run_task.py --task pick_place --rung a --live

# Run the test suite (including architecture boundary checks)
pytest
```
