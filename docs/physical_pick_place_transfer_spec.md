# Physical Vision Pick-and-Place & Sim2Real Transfer Spec

> **Purpose:** This document captures where the SO-101 camera-guided pick-and-place
> pipeline stands after physical calibration and live-pose simulation, outlines the
> gated path onto the real robot (including when and how to retrain RL), and specifies
> the exact technical implementation details.

---

## 1. Where We Are Today & What We Learned Along the Way

### Where Everything Stands

Right now, we have two halves of the system working reliably — **the MuJoCo pick-and-place simulation** and **the real desk-mounted camera** — and we have just connected them together in a live digital twin. The physical SO-101 arm has **not** moved under camera control yet; so far we have only moved it gently by hand (with motors powered off) to measure where the desk tags sit in the robot's coordinate frame.

In simulation, our scripted pick-and-place controller already completes the full task (reach, grasp, lift, carry, place, release, and retreat) 100% of the time across 60 nominal trials and 320 small-push trials without touching the table. We also trained a short reinforcement-learning (RL) residual policy on top of it; that policy matched the script at 100%, which confirmed the training pipeline is stable, but didn't beat the script yet because the clean simulation wasn't hard enough to make the script fail.

On the real desk, our Logitech C920s webcam is mounted, calibrated, and locked to manual focus. We printed exact 70 mm anchor/destination AprilTags for the table and a 20 mm tag for our 1-inch (25.4 mm) blue cube, then registered the camera to the robot's base by touching the unpowered gripper tip to two tags and reading the robot's joint encoders. When we snap a live photo from the webcam today, the pipeline locates the cube and the drop zone in robot coordinates with less than 0.05 mm of frame-to-frame jitter and agrees with our physical robot touch-off to about 4.3 mm. Feeding that exact live photo straight into MuJoCo physics produces a clean, collision-free simulated pick-and-place that lands within 2–3 mm of the target.

### Interesting Sim2Real Findings & Challenges We Overcame (For the Paper)

Almost every interesting headache we hit recently **never showed up in pure simulation** — each one only appeared when real glass lenses, printed paper, USB motors, and a wooden desk met our simulator's assumptions:

- **More calibration parameters made the camera *worse*, not better.** By default, OpenCV tries to fit lens curvature ("distortion") alongside focal length when calibrating from our ChArUco board. Because the Logitech C920s already has a fairly flat glass lens, letting OpenCV fit free distortion caused it to overfit the center of the desk — trading focal length off against fake lens curvature. The training score looked slightly better, yet out near the edges of the table our two anchor tags suddenly disagreed by 27 mm! Locking distortion to zero (a simple "pure pinhole" straight-line lens model) immediately cut tag error in half (down to ~0.4 pixels) and brought the two anchors back within 5.1 mm of each other.
- **Estimating depth from a tiny cube tag is noisy — constraining it to a known height fixed it 10× over.** Because the tag on top of the 1-inch cube is only 20 mm wide (~55 pixels across in the image), asking standard 3D pose estimation to guess its distance straight from those four corners produced an 8.2 mm height error and nearly 0.4 mm of jitter. Since we already know the cube is resting flat on the table (25.4 mm tall), projecting its tag corners onto that known horizontal plane wiped out the depth error and cut XY jitter by 10×, down to 0.03–0.04 mm.
- **Bigger desk tags meant updating a hidden tolerance.** Upsizing the table tags from 50 mm to 70 mm made them much easier for the camera to see across the desk, but it tripped an old sanity check that expected every tag's projected corners to fit within 1.5 mm. A 3.8% perspective error on a 70 mm tag is larger in millimeters than on a 50 mm tag, so we had to make that threshold configurable (3 mm) instead of hardcoded.
- **The webcam focus motor takes a split second to wake up.** Even with manual focus locked to `50`, grabbing frames right after opening the USB camera caught the lens mid-focus. The big 70 mm table tags still decoded fine, so it wasn't obvious at first — only the small 20 mm cube tag quietly disappeared! Letting the camera warm up for 12 frames instead of 5 gave the focus motor time to settle, nearly tripled the sharpness on the cube, and gave us 100% detection on frame one.
- **The real desk is 7.4 mm higher than our simulation thinks (and slightly twisted).** Touching the real closed gripper tip to the desk tags showed that the physical tabletop sits about 4.9 mm above the robot's base origin, whereas our MuJoCo model assumes the table is 2.5 mm *below* it — a 7.4 mm vertical gap — plus a 1.36° twist between the robot clamp and our taped tag grid. If we had sent simulation heights straight to the physical arm without measuring this first, the gripper would have tried to drive 7 mm into the wood.
- **Side-angle camera views create sneaky self-occlusion.** When we slid the blue cube near the front edge of the destination tag (`ID 7`), it looked clear from above, but from our side-angled webcam the cube's 1-inch height clipped just a few pixels of the tag's black border. Fortunately, our safety check refused to guess or move until all four tags were cleanly visible.
- **Real desk distances exposed a servo-stiction deadlock that short sim tests missed.** Earlier simulation tests only moved the cube a short 10°–12° hop (~4 cm). On our real desk, carrying the cube from the right of `ID 7` to the drop zone on the left is a 55° swing (~18.5 cm). Across that longer sweep, simulated static friction in the shoulder pan joint stopped the arm 0.95° short of its target — leaving the cube hanging 4.36 mm away from the carry waypoint. Because the controller waited for 4.0 mm before starting the lowering phase (where fine error correction turns on), it froze 0.36 mm shy of finishing and timed out. Relaxing just that airborne handoff to 5.0 mm let the lowering loop take over and land the cube within 2–3 mm.

---

## 2. Next Steps (Plain, Concise English)

We follow a strict **"measure reality first, then let RL solve a real gap"** sequence:

1. **Make the Scripted Controller Hardware-Safe & Wide-Sweep Ready**
   - Update `TransferConfig` / carry handoff (with TDD tests) so `55°` wide-sweep desk transfers don't stall on stiction.
   - Build a clean physical execution wrapper that:
     - Converts every target height using the measured real table height (`table_z_base_m = +4.91 mm`, **not** `-2.5 mm`),
     - Replaces MuJoCo's simulator-only contact flags (`grasped`, `supported`, `cube_vel`) with real hardware checks (gripper stall angle + motor load + encoder velocity + post-retreat camera verification),
     - Respects existing hardware safety guards (`SafetyMonitor`, slow joint ramp, torque-off rest).
2. **Climb the Physical Hardware Safety Ladder (Scripted Baseline Only — Zero RL Yet)**
   - **Rung 0 — Physical Gripper Calibration (`scripts/sim2real/collect/calibrate_gripper.py`):** Before commanding any grasp, calibrate the real jaw in two short stages and save `data/calibration/gripper_calibration.json`:
     - *Stage 1 (Torque OFF, by hand):* Move the unpowered jaw to empty-closed (`0 mm`), light flush touch on the `25.4 mm` cube, mid-open (`~40 mm`), and full open to map physical width (mm) to LeRobot `gripper.pos` (`%`) with zero finger flex.
     - *Stage 2 (Torque ON, arm held fixed):* Hold all 5 arm joints stationary, place the cube between the open jaws, and step `gripper.pos` inward by `2%` while monitoring `Present_Load` (auto-stopping above `60%`) until the cube passes a gentle tug test; then verify an empty close at that same command so `[jaw_cube_min_pct, jaw_cube_max_pct]` has clean separation from empty air.
   - **Rung A — 3-Point Desk-Tilt Check & Quantitative High Hover Reach (`+6 cm` above cube):**
     - First perform a quick **3-point passive touch-off** (`ID 0`, `ID 7`, and the `+Y` drop zone) to measure real desk roll/pitch relative to the robot clamp (our first two points already differed by `1.04 mm`). If total tilt across the workspace exceeds `~1.5 mm`, fit a tilted plane `z(x, y) = ax + by + c`; if `< 1.5 mm`, keep the flat `table_z_base_m` and log the measured residual as part of the real sim2real gap.
     - Then localize `[0, 1, 6, 7]` live and slowly hover the real open gripper `6 cm` above the cube across **3–4 desk locations** (zero table-contact risk). Quantitatively measure physical XY/Z alignment error at each spot so any constant camera-to-robot bias (e.g., our `4.34 mm` offset, which could otherwise land the asymmetric **fixed** jaw on top of the cube) is separated from spatially varying error and calibrated out in `base_from_anchor` before Rung B.
   - **Rung B — Pick & Lift Only:** Descend to calibrated grasp height, close jaws to `grasp_cmd_pct`, verify `GripperCalibration.is_cube_grasped(measured_pct)` confirms a held cube (not empty air), lift `5 cm`, hold 2 s, set back down, open to `open_cmd_pct`, retreat.
   - **Rung C — Full Physical Pick-and-Place + Vision Verification:** Run 5–10 trials from live cube pose → live drop target (`3.35"` left of `ID 7`) → return to observation pose → capture a second camera frame to measure **true physical placement error (mm)** and record every failure mode (light cube vs. weighted cubes).
3. **Decide & Trigger Sim2Real RL Retraining (Only After Rung C Data Exists)**
   - **Why wait?** The current `SO101PickPlace-v1` RL policy reads privileged simulator state (exact cube quaternion/velocity/mass and MuJoCo contacts) that does not exist on hardware, and the scripted baseline already gets 100% on nominal sim.
   - **When to retrain:** Immediately after Rung C identifies concrete physical breakdown modes (e.g., heavier cubes causing sag/slip, `4–6 mm` camera pose error causing missed grasps or crooked releases, stick-slip during lowering, or wide-sweep stiction).
   - **What to train:** A **hardware-deployable residual RL policy** (`SO101PickPlaceReal-v0`) whose observation vector contains *only* real encoder + initial-camera signals, trained with domain randomization matched to our measured desk errors (`±5 mm` XY camera bias, `±2°` yaw noise, `±3 mm` table Z error, calibrated servo stiffness/stiction/payload randomization, and `55°` wide-sweep transfers).
4. **Head-to-Head Paper Evaluation on the Physical SO-101**
   - Run paired trials on the real desk (light vs. heavier cubes, varied positions/orientations) comparing:
     1. Pure open-loop IK + gravity feedforward,
     2. Scripted contact/encoder-tracked pick-and-place,
     3. Zero-shot Sim2Real Residual RL.
   - Measure final XY placement error via post-retreat AprilTag verification, grasp success rate, and sag/stiction failure boundaries for the academic paper.

---

## 3. How Pick-and-Place RL Should Work on the Real Robot

### How the Real-Robot Loop Should Run (2 Stationary Photos + `30 Hz` Encoder Control)

On the real desk, the policy does **not** stream continuous camera video (not 30 fps, not 1 fps). Continuous tracking breaks down here for two physical reasons: the gripper fingers cover the cube's top `20 mm` AprilTag during grasping, and lifting the cube off the known table plane degrades single-tag depth accuracy by ~10× (from `< 0.05 mm` back to `~8 mm`). Meanwhile, the dynamics gap our paper studies — heavy-cube droop, soft servo stiffness, sticky gears, and early desk touchdown — shows up directly in the **6 motor encoders at `30 Hz`**.

The clean real-robot execution loop is therefore:
1. **Photo 1 — Pre-Pick (arm parked out of the way):** Average a few stationary frames to locate the cube `(x, y, yaw)` and destination `(x, y)` on the desk plane, then run a fast pre-flight kinematic + clearance check.
2. **`30 Hz` Encoder-Driven Motion (Pick → Lift → Carry → Lower → Release):**
   - Maintain a small rolling buffer (`deque(maxlen=H)`, `H = 4–8` steps ≈ `0.15–0.25 s`) of fast-changing motor signals `(q, q_dot, q_cmd - q, prev_action)` — initialized with `H` copies of the starting pose so startup matches MuJoCo `reset()`.
   - Every `33 ms`, push the newest STS3215 encoder reading onto the buffer, glue it to one copy of the static scene context (`p_cube_init`, `yaw_cube_init`, `p_dest`, active phase, waypoint error), normalize with frozen `VecNormalize` stats, and run the deterministic SAC actor (`predict(..., deterministic=True)` — no critic, no replay buffer).
   - Add the policy's bounded, smooth residual onto the scripted controller, pass through the shifted-table FK clearance check and `SafetyMonitor`, and send to `/dev/so101_follower`.
   - Confirm grasp via `GripperCalibration.is_cube_grasped(measured_pct)` (not the camera).
3. **Photo 2 — Post-Retreat (arm parked back out of the way):** Snap a fresh frame to verify the cube stayed upright and measure true physical XY/yaw placement error (mm) for the paper.

*(Note: Observation history lives **inside `obs_t`** at both training and inference time; it is separate from SAC's **replay buffer**, which is only a training-time database of past transitions and does not exist on the real robot.)*

### Phase State Machine: Legal Actions, Verification & Failure Recovery

The phases (`ACQUIRE`, `CARRY`, `LOWER`, `RELEASE`, `RETREAT`, `SETTLE`) are **not** just conceptual labels — they are explicit states in `PickPlaceStepper` (`TransferPhase`). One single RL neural network runs across the whole episode and receives the current phase as a 6-element one-hot vector, while the state machine acts as a **safety and choreography scaffold** that strictly gates which actions are legal in each state:

| Phase | Scripted Motion | Legal RL Action (Today / Planned) | Transition Condition (Hardware) |
|---|---|---|---|
| **`ACQUIRE`** *(internal: `APPROACH → DESCEND → CLOSE → LIFT`)* | Move above cube, descend, close jaw to `grasp_cmd_pct`, lift `5 cm` | **Today:** Ignored (zeroed). **Planned:** Bounded arm residual during `LIFT` (and optionally `DESCEND` if sag matters); **jaw command locked to script** | `GripperCalibration.is_cube_grasped(measured_pct)` holds true after lift |
| **`CARRY`** | Sweep cube horizontally to above destination | **Today:** `<= 1 mm` 3D XYZ nudge (jaw locked). **Planned:** Bounded `5D Δq` arm residual (jaw locked, arm clearance enforced) | Horizontal FK error within tolerance & settled, while cube still held |
| **`LOWER`** | Guarded Move descent (no Z integral windup) + zero-stress relax before opening | **Today:** `<= 1 mm` XYZ nudge (`Δz` forced to `0` on table contact; jaw locked). **Planned:** Bounded `5D Δq` arm residual with compliant contact penalty (jaw locked) | Inside guard window (`<= z_rest + 8 mm`): early-touchdown Z stall **OR** hard calibrated floor reached + settled + relaxed (`q_cmd ← q_actual`) |
| **`RELEASE`** | Open jaw smoothly at `open_rate_rad` to `open_cmd_pct` | **Blocked** (script only — RL can never open the jaw mid-air) | Jaw reaches `open_cmd_pct` & settles |
| **`RETREAT`** | Lift straight up `>= 50 mm` clear of cube | **Blocked** (script only) | Vertical pinch clearance `>= 50 mm` |
| **`SETTLE`** | Park arm at unobstructed Photo 2 pose | **Blocked** (script only) | Photo 2 verifies cube upright & measures final XY error |

**Why keep a state machine (instead of pure end-to-end RL)?**
Letting RL freely control the gripper and phase timing from scratch is far harder to train and unsafe on hardware (exploration can drop cubes mid-air or drive closed fingers into the desk). Keeping the FSM guarantees discrete safety invariants (*never open the jaw before support; never descend before aligning*) so RL can focus 100% on the continuous dynamics gap (sag, stiction, stiffness drift, tilted-desk contact).

**How do we know the state transitions are right — and can we backtrack if something goes wrong?**
- **Today in simulation (`PickPlaceStepper`):** Transitions are strictly **forward-only** (any missed grasp or mid-air drop immediately ends the episode as a failure — which is intentional for clean RL reward grading).
- **On the physical robot, transitions are verified by physical sensors (not blind timers):**
  - *Did we actually grasp the cube?* Checked directly by the gripper encoder (`GripperCalibration.is_cube_grasped(measured_pct)`): if the jaws closed on empty air, `measured_pct` drops past `jaw_cube_min_pct` toward `empty_at_grasp_cmd_pct`.
  - *Did we drop it mid-carry?* The same gripper encoder snaps below `jaw_cube_min_pct` if the cube slips out under grip tension.
  - *Is it down on the desk?* Checked by calibrated Z height + encoder velocity settling (and Z-tracking stall on early touchdown).
- **Supporting recovery / backtracking on hardware:** On the real arm, the runner can cleanly branch backwards whenever a physical check fails:
  - **Missed grasp after `ACQUIRE` (or slip during `CARRY`):** Do *not* carry empty air → open jaw → retreat vertically `+50 mm` → park at Photo 1 pose → re-photograph the desk (in case the fingers nudged the cube to a new spot!) → re-enter `ACQUIRE` (capped at `max_retries`).
  - **Benchmarking vs. demo mode:** Use `max_retries = 0` (fail fast, single-attempt) for fair head-to-head academic paper metrics, and `max_retries = 1–2` for autonomous recovery demos.
  - **First-class debugging logs:** Every phase transition, retry, abort, and runtime anomaly (encoder jumps, command spikes, large tracking error, stiction stalls, voltage sag, dithering, or loop jitter) is printed live at transition time and saved to the per-trial JSON log (see Section 4.4).

### Gaps in How Pick-and-Place RL Works Today (`SO101PickPlace-v1`)

1. **Reads simulator-only "cheats":** `SO101PickPlace-v1` feeds the policy `70` floats including exact cube quaternion, linear/angular velocity, true cube mass, and MuJoCo fingertip/table contact booleans — none of which exist on the physical arm.
2. **Single freeze-frame input (no memory):** Looking at only one instant of `(q, q_dot, q_cmd - q)`, four very different situations look identical: a heavy cube, a softer motor, gears stuck against internal friction after reversing direction, or early touchdown on a slightly high spot of the desk. Without a short `0.15–0.25 s` history clip, the policy cannot tell *why* the arm is lagging or which way the gears are loaded.
3. **Authority is too small and too narrow:** Today's policy outputs a `<= 1 mm` 3D XYZ nudge *only* during `CARRY` and `LOWER`, and is completely ignored during `ACQUIRE` and `LIFT`. If a heavier physical cube causes `10–20 mm` of arm droop, a `1 mm` cap saturates immediately.
4. **Asking RL to guess unobservable camera offsets:** Once the camera stops looking after Photo 1, a constant `±4–5 mm` open-loop camera bias is completely invisible in the encoder stream. Fixed geometric offsets should be calibrated out in Rung A rather than handed to a blindfolded policy.

### Planned Improvements for Real Deployment (`SO101PickPlaceReal-v0`)

1. **Add Short-Term Observation Memory (Frame Stacking + SAC):** Stack the last **4–8 steps** of fast-changing encoder signals inside `obs_t` (standard in sim2real SAC because it stays a plain flat vector in the replay buffer and runs in `< 0.5 ms` on CPU). Consider `RecurrentPPO` only if Rung C shows `0.25 s` is too short to distinguish unknown cube mass from servo stiffness across the episode.
2. **Emit 5D Joint-Angle Residuals vs. 3D XYZ Residuals (Recommended Upgrade):**
   - *Current pick-and-place (`3D XYZ nudge`):* Intuitive in task space, but forces re-running `JawIKSolver` after every RL step (hurting our `30 Hz` loop budget) and can fail IK near workspace boundaries.
   - *Joint-angle residuals (`5D Δq` on the IK target, matching our proven real-arm `SO101ReachEnv` `residual_ik` policy):* **Recommended** — skips extra per-step IK solves, maps directly onto joint-level physics (`shoulder_lift`/`elbow_flex` droop and `shoulder_pan` stiction), and cleanly supports `SIM2REAL_SMOOTHNESS_PENALTY` (`mean |Δq_cmd| <= 0.25°/step`) to prevent servo dithering.
3. **Asymmetric Actor–Critic During Training:** Keep the deployed **actor** strictly on hardware-observable encoder history while giving MuJoCo's training-only **critic** full privileged truth (true cube pose, mass, desk tilt, contacts) for faster, cleaner value learning.
4. **Right-Sized Authority Across `LIFT` / `CARRY` / `LOWER` + Compliant Contact Penalty:** Size the residual cap to cover real Rung C sag, and penalize excessive `||q_cmd - q||` / table force during `LOWER` so the policy backs off gently when it feels early touchdown on a tilted desk.
5. **Optional "Look–Hover–Look" (3rd Photo, Only If Needed):** If Rung A/B shows residual XY hand-eye bias still causes missed grasps after calibrating `base_from_anchor`, place a small tag on the wrist, snap one extra frame at `+6 cm` hover to measure wrist-to-cube XY offset directly, apply one corrective nudge, and finish on `30 Hz` encoders.

---

## 4. Technical Implementation Details

### 4.1 Verified Configuration & Calibration Contracts

- **Camera Intrinsics:** `data/calibration/camera_calibration.json` (schema 1, loaded by `CalibrationRepository.load()`):
  - `width = 1920`, `height = 1080`, `focus = 50`, `fourcc = "MJPG"`
  - `K = [[1510.6521, 0, 948.9724], [0, 1502.9205, 579.5229], [0, 0, 1]]`
  - `dist_coeffs = [0.0, 0.0, 0.0, 0.0, 0.0]`
  - Enforced in `CharucoCalibrator.calibrate()` (`src/rbe_501_so101/perception/calibration.py`) via `cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST`.
- **Physical Desk Registration:** `configs/vision/physical_setup.json` (loaded by `PhysicalSetup.load(path, "joint")`):
  - `table_z_base_m = 0.00491` (`robot_mount` frame)
  - `base_from_anchor_a_4x4` (`ID 0`): `yaw = -88.64°`, `pos = [0.08437, -0.13888, 0.00491] m`
  - `base_from_anchor_b_4x4` (`ID 6`): `yaw = -88.64°`, `pos = [0.3379, 0.2117, 0.00491] m`
  - `black_square_sizes_m`: `0, 6, 7 → 0.070 m`; `1..5, 10 → 0.020 m`
  - `cube_dimensions_m = [0.0254, 0.0254, 0.0254]`
  - `planar_shape_residual_m = 0.003`
  - `destination_tag_from_cube_center_4x4`: translation `[-0.08509, 0.0, 0.0127] m` (`3.35"` robot-left of `ID 7`).
- **USB Camera Capture Rules:**
  - Always open `/dev/video0` with `cv2.CAP_V4L2`, `fourcc="MJPG"`, `focus=50` (`CAP_PROP_AUTOFOCUS=0`), and optional manual exposure lock (`CAP_PROP_AUTO_EXPOSURE=1`, `CAP_PROP_EXPOSURE=<tuned desk value>`) so brightness/shutter never shift when the arm moves out of view; discard **`12` warmup frames** before calling `capture()` so focus and exposure settle cleanly.
  - For stationary **Photo 1** (pre-pick) and **Photo 2** (post-retreat), capture and localize **`3–5` consecutive frames**, aggregate `(x, y)` via median/mean and `yaw` via circular mean, and flag/reject if frame-to-frame pose spread exceeds `1.5 mm` (camera bump, glare, or motion).
  - Require all four essential tags `{0, 1, 6, 7}` in `joint` anchor mode; abort immediately on `LocalizationError` (never fall back silently to single-anchor or 3D PnP).
- **Physical Gripper Calibration (Rung 0):** `data/calibration/gripper_calibration.json` (schema 1, loaded/saved by `GripperCalibrationRepository` in `src/rbe_501_so101/hardware/gripper_calibration.py`):
  - Run via `python3 -m scripts.sim2real.collect.calibrate_gripper` (or `--sim` for a MuJoCo dry run); parameters live in `GripperCalibrationConfig` (`src/rbe_501_so101/config.py`).
  - **Stage 1 (Passive, Torque OFF):** Uses raw bus passive read (`bus.connect()` → `bus.disable_torque()` → averaged `Present_Position` → `bus.disconnect(disable_torque=True)`) across `empty_closed` (`0 mm`), `cube_touch` (`25.4 mm`), `open_mid` (`~40 mm`), and `full_open`.
  - **Stage 2 (Powered, Arm Held Fixed):** Uses `PoweredSweepRunner` to freeze all 5 arm joints and step only `gripper.pos` inward by `step_pct = 2.0%` from `cube_contact_pct`, polling `Present_Load` for `3.0 s` per step and stopping immediately if load exceeds `max_safe_load_fraction = 0.60` (comfortably below `SafetyConfig.max_load_fraction = 0.80`).
  - **Empty-Close Verification & Derivation:** Selects the gentlest (highest `%`) firm step as `grasp_cmd_pct`, closes once on empty air at `grasp_cmd_pct` to measure `empty_at_grasp_cmd_pct`, requires `>= 2.0%` separation from `held_cube_measured_pct`, and outputs `open_cmd_pct`, `grasp_cmd_pct`, `[jaw_cube_min_pct, jaw_cube_max_pct]`, and piecewise-linear `gap_mm_from_pct()` / `pct_from_gap_mm()`.
- **Global Physical Environment Config:** `PhysicalEnvironmentConfig` (`src/rbe_501_so101/config.py`) + `PhysicalEnvironmentRepository` (`src/rbe_501_so101/hardware/environment_config.py`) provide the single source of truth for `table_z_base_m = 0.00491`, `table_z_world_m = 0.48241`, `cube_side_m = 0.0254`, `cube_rest_z_world_m = 0.49511`, reach/manipulation clearance thresholds, and camera capture defaults.

### 4.2 Frame & Height Alignment (Sim vs. Physical Robot)

- In `models/so101/so101.xml`:
  - `robot_mount` sits at MuJoCo world `[-0.200, 0.000, +0.4775] m`.
  - `shoulder_pan` axis sits at `robot_mount` `[+0.0388353, 0.000, ...] m` (MuJoCo world `[-0.1611647, 0.000]`).
  - Simulated table plane sits at `z_world = 0.475 m` → `z_base = -0.0025 m`.
- On the **physical desk**:
  - Measured tabletop plane sits at `z_base = +0.00491 m` (`+7.41 mm` higher than `so101.xml`), managed globally via `PhysicalEnvironmentConfig` / `PhysicalEnvironmentRepository`.
  - **Desk Tilt & Hand-Eye Bias Gate (Point 3):** Two touch-off points (`ID 0` at `+5.43 mm`, `ID 7` at `+4.39 mm`) cannot detect tilt orthogonal to the line between them. Before Rung B, verify a third non-collinear touch-off at the `+Y` drop zone: fit `z(x, y) = ax + by + c` if workspace Z spread exceeds `1.5 mm`, otherwise keep flat `table_z_base_m` and record the residual for the paper. Use Rung A's 3–4 point hover check to remove any constant XY registration offset so the asymmetric fixed finger never clips the cube edge during descent.
  - Therefore, any Cartesian command computed in `robot_mount` and passed to `JawIKSolver` (which solves in MuJoCo world coordinates) **must** use the physical `z_world_table = 0.4775 + table_z_base_m = 0.48241 m` (with physical resting cube center `z_world_rest = 0.48241 + 0.0127 = 0.49511 m`) rather than the hardcoded `0.475 / 0.4875 m` values!
  - Workspace validation bounds around `shoulder_pan`: `r ∈ [0.140, 0.220] m`, `|azimuth| ≤ 40°` (must be enforced on both live pickup and live destination before any arm motion).

### 4.3 Physical Hardware Safety & Bus Architecture

- **Reuse existing hardware stack in `src/rbe_501_so101/hardware/`:**
  - `JointBus` (`hardware/bus.py`) wrapping `SO101Follower` at `/dev/so101_follower` (`/dev/ttyACM0`).
  - `JointMap` (`hardware/joint_mapping.py`) converting between sim radians and LeRobot degrees / gripper `0–100%`.
  - `SafetyMonitor` (`hardware/safety.py`) + `LeRobotSo101Backend` (`hardware/real_backend.py`) enforcing `max_relative_target_deg`, joint limit margins, voltage/temperature/load aborts, geom-based manipulation table clearance (`SafetyConfig.for_manipulation(table_clearance_m=0.004)` against the shifted `0.48241 m` desk), and **two-tier safe abort** (`HARD` thermal/load faults hold position with torque ON; `SOFT` aborts/shutdowns near the table retreat vertically `+50 mm` before folding to `rest_deg` and cutting torque).
- **Passive Read Safety Rule:**
  - Never call `SO101Follower.connect()` for passive/torque-off reads because its internal `configure()` uses `with self.bus.torque_disabled():` which re-enables torque on context exit. For passive reads, use `bus.connect()` → `bus.disable_torque()` → `sync_read("Present_Position")` → `bus.disconnect(disable_torque=True)`.
- **Gripper Extension Needed on `LeRobotSo101Backend`:**
  - `LeRobotSo101Backend` currently exposes `apply_delta(delta_arm_rad)` for the 5 arm joints (reaching task). For Rungs B/C, add a clean `apply_gripper_delta(delta_rad)` / `set_gripper_rad(target_rad)` method (bounded by rate limit `open_rate_rad` and jaw range) behind a `GraspHardwareBackend` protocol, keeping `LeRobotSo101Backend` backwards-compatible with all existing reach tests.

### 4.4 Phase Logging & Runtime Anomaly Detection

To debug state-machine transitions and diagnose sim2real failure modes cleanly across Rungs A–C and RL trials, every physical pick-and-place run records three structured outputs alongside `SafetyMonitor`:

- **Live Transition Log (Console):** Print one concise line on every phase transition, retry, anomaly, or abort (not every `30 Hz` tick) with the deciding sensor metrics (e.g., `[t=4.12s step=124] ACQUIRE -> CARRY (jaw=39.4% in [35.0,44.0], load=31%, lift=+51.2mm)`).
- **Per-Episode JSON Artifact (`transitions[]`, `anomalies[]`, `steps[]` + Photo 1 / Photo 2 paths):**
  - `transitions[]`: `{step, t_s, from_phase, to_phase, reason, metrics}` for every FSM transition, backtrack, or timeout.
  - `steps[]` (`30 Hz` trace): `t_s`, `phase`, `phase_step`, `qpos`, `q_cmd`, `qvel`, `pinch_fk_m`, `goal_m`, `rl_action`, `rl_applied`, `jaw_pct`, `is_cube_grasped`, `clearance_m`, `loop_dt_ms`, plus periodic motor status (`temperature_c`, `load_fraction`, `voltage_v`).
  - `anomalies[]`: Structured warning/fault records `{step, t_s, phase, kind, severity, value, threshold, detail}` covering common-sense hardware and control anomalies:

| Anomaly Category | Condition (Configurable in `config.py`) | Action | Why It Matters |
|---|---|---|---|
| **Encoder jump** | `\|q_t - q_{t-1}\| > 10°` in one `33 ms` step | **SOFT abort** + log | Catches corrupt USB reads, wraparound glitches, or dropped packets before IK/RL kicks violently |
| **Command discontinuity** | `\|q_cmd_t - q_cmd_{t-1}\| > max_cmd_step_deg` | **Reject / SOFT abort** + log | Catches IK branch flips (e.g., `wrist_roll` `±180°` jump) or wild RL outputs before bus write |
| **Large tracking error** | `\|q_cmd - q\| > 8°` (arm) or `> 15%` (jaw) | **Warn** (abort if extreme/sustained) | Flags heavy-cube sag, unintended desk/obstacle collision, or servo brownout |
| **Sustained stall / stiction** | `\|q_cmd - q\| > 3°` with `\|q_dot\| < 0.02 rad/s` for `> 0.5 s` | **Warn** + log | Pinpoints exact stiction deadband stalls (e.g., `shoulder_pan`) or early desk touchdown |
| **Dithering / chatter** | High-rate `Δq_cmd` sign flips or `mean \|Δq_cmd\| > 0.25°/step` | **Warn** + log | Catches RL trying to vibrate past stiction or unstable integral windup |
| **RL saturation / rejections** | Policy pinned at `±1.0` for `> 10` steps or repeated safety rejections | **Warn** + log | Reveals under-sized residual caps or policy fighting the table-clearance shield |
| **Grasp slip / jaw jam** | `CARRY`/`LOWER` `jaw_pct < jaw_cube_min_pct`, or `load > 50%` on empty jaw | **Halt / Recover** + log | Prevents carrying empty air or jamming fingers into the desk |
| **Pre-abort load / thermal / brownout** | `load > 55%`, `temp > 50°C`, or `voltage < 10.5 V` (or `> 1 V` sudden drop) | **Warn** + log | Gives early warning before `SafetyMonitor`'s `80%` / `65°C` HARD abort; catches power-supply sag masquerading as servo weakness |
| **Loop jitter & phase near-timeout** | Any single `loop_dt_ms > 40 ms` or phase exceeding `80%` of step budget | **Warn** + log | Catches single-tick cadence glitches (which distort `q_dot`) and phases nearly timing out |
| **Vision sanity (Photo 1 / 2)** | Planar residual `> 2.5 mm`, frame-average jitter `> 1.5 mm`, or Photo 2 mismatch | **Warn / Reject** + log | Catches bumped camera, poor lighting/blur, or tipped cube after release |

### 4.5 Replacing Privileged Simulation Guards on Physical Hardware

| Guard in MuJoCo (`CarryPlace` / `SO101PickPlaceEnv`) | Real-Hardware Replacement (Rungs A–C) |
|---|---|
| `sensed.grasped` (two-pad `data.contact`) | Close jaw to calibrated `grasp_cmd_pct` (from `GripperCalibrationRepository`), wait `N` settling steps, verify `GripperCalibration.is_cube_grasped(measured_pct)` (`measured_pct ∈ [jaw_cube_min_pct, jaw_cube_max_pct]`, cleanly separated from `empty_at_grasp_cmd_pct`) and motor load stays below `max_safe_load_fraction` (`60%`) / `SafetyConfig.max_load_fraction` (`80%`). |
| `contacts()[0]` (cube-table `data.contact` during `LOWER`) | **Guarded Move** (no downward Z integral windup; disable `SupportedCarryPlace` underground probe `maximum_descent_m = 0`): (1) Keep XY stiff and Z non-integrating; (2) Only arm touchdown detection inside the **guard window** (`z_pinch <= z_world_rest + 8 mm`) so mid-air stiction can never trigger a false drop; (3) Descend slowly (`1–2 mm/step`) until **either** proprioceptive touchdown (`z_actual - z_cmd > 2.5 mm` sustained for `3–5` ticks with `|q_dot| < tol`) **or** the hard calibrated floor (`z_world_rest + safety_margin_m`, starting at `+2 mm` and tuning toward `0 mm`) is reached and settled; (4) **Zero-stress relax** (`q_cmd ← q_actual` for `2–3` ticks) before `RELEASE` so stored servo/link spring tension never flicks the cube sideways when the jaws open. |
| `contacts()[1]` (robot-table `data.contact`) | Pre-execution FK clearance check (`checker.predict(q)`) using a MuJoCo collision model whose table plane is shifted to `z_world_table = 0.48241 m` (`>= 4 mm` clearance required for every arm/finger geom). |
| `cube_vel < 0.01 m/s` & `true_final_xy_error <= 10 mm` | Open jaw slowly, retreat vertically `>= 50 mm`, return arm to unobstructed `ObservationConfig().joint_deg`, capture a fresh C920s frame (`12` warmup frames), and verify `||p_cube_final - p_dest||_xy <= 10 mm` via `PlanarLocalizer`. |

### 4.6 Pre-Planned Cylindrical Waypoint Trajectory & `30 Hz` Timing Budget (Points 5 & 6)

- **Pre-Planned Waypoint Trajectory (Solved Once After Photo 1, `< 50 ms`):**
  - Instead of running straight-line XYZ interpolation + per-step `JawIKSolver` on every `33 ms` tick, pre-compute and validate the full joint-space reference trajectory `q_ref[0..T]` while the arm is parked:
    1. **Cylindrical `CARRY` Arc (`(r, θ, z)` around `shoulder_pan`):** Straight Cartesian chords across wide `55°–80°` transfers dip inside the inner workspace boundary (`r_min = 140 mm`); interpolating smoothly in `(r, θ, z)` keeps every waypoint strictly inside `[140, 220] mm`. Vertical phases (`APPROACH`, `DESCEND`, `LIFT`, `LOWER`, `RETREAT`) stay straight in `(x, y, z)`.
    2. **Sequential IK Seeding & Symmetric `±180°` `wrist_roll` Branch Selection:** Seed each waypoint's `JawIKSolver` from `q_prev` to prevent branch flips, and evaluate both symmetric two-finger jaw orientations (`yaw` vs. `yaw + 180°`) across the full arc, choosing the branch that maximizes `wrist_roll` joint-limit margin.
    3. **Up-Front Safety Verification & Smooth Time-Scaling:** Check joint limits and shifted-table `SafetyMonitor` geom clearance on every waypoint before moving any motor (failing fast while parked rather than mid-air), apply a smooth trapezoidal / minimum-jerk velocity profile (`<= arm_rate_rad`), and use lag-gated time-scaling (pause advancing `k` if `||q_ref[k] - q_actual||` exceeds tolerance).
    4. **Wide-Sweep Pan-Stiction Handoff (TDD):** Keep `TransferConfig` / carry completion resilient to outer-radius `shoulder_pan` stiction (~`2°` ≈ `6–7 mm` at `r = 200 mm`) via bounded XY-only integral trim near the end of `CARRY` or widened `carry_tolerance_m`, backed by a `55°` / `185 mm` regression test in `tests/test_carry_place.py`.
- **`30 Hz` Real-Time Loop Budget (`33.3 ms` / tick, `max_consecutive_overruns = 3`):**
  - **Zero per-step IK during execution:** Pre-planned `q_ref[k]` removes iterative `JawIKSolver` calls from the `30 Hz` loop (and pairs directly with `5D Δq` joint residuals for future RL: `q_cmd = q_ref[k] + g_ff + Δq_RL`).
  - **Camera strictly outside the control loop:** Photo 1 runs before `ACQUIRE` and Photo 2 runs after `RETREAT`; never grab frames mid-tick.
  - **Staggered or block-read motor status (`read_status()`):** Today `LeRobotJointBus.read_status()` issues 3 separate synchronous USB round-trips (`Present_Temperature`, `Present_Voltage`, `Present_Load`) on a single tick (~10–18 ms spike). Stagger them round-robin (1 register per status tick, since temperature changes over seconds) or issue one contiguous block read, and log `loop_dt_ms` p50/p95/max during Rung A to confirm comfortable headroom under `33.3 ms`.

### 4.7 Future Hardware-Deployable Residual RL (`SO101PickPlaceReal-v0`, Post-Rung C)

#### How to Think About Calibration vs. RL Robustness

Whether an RL policy \(\pi(a_t \mid o_{0:t})\) can *cancel* a physical mismatch or only *hedge* against it depends on **observability in the sensor history**:

- **Observable dynamics & contact errors (RL can actively cancel):** Unknown cube weight, servo stiffness drift, direction-dependent stiction, and early touchdown on a slightly tilted desk all show up immediately in `q_cmd - q` and `q_dot` once the arm lifts or contacts the surface.
- **Unobservable open-loop geometry errors (RL can only hedge, not cancel):** A constant open-loop camera XY bias after frame 0 cannot be inferred without closed-loop vision or tactile feedback.
- **Design rule for this project:** Measure and remove cheap, fixed geometric bugs first (`7.4 mm` table offset, constant hand-eye offset, crooked mount) so we don't burn safety margins on avoidable setup error and so paper claims stay scientifically clean. Leave *residual* imperfections (e.g., `1–3 mm` unmodeled desk tilt/warp, unknown cube masses `5–60 g`, servo stiction/stiffness drift, `±4–5 mm` vision jitter) for RL to handle — and optionally test controlled `2–3 mm` drop-zone shims and weighted cubes in the paper evaluation to map where rigid scripted thresholds break while RL remains robust.

When Rung C hardware trials establish a concrete scripted failure/accuracy gap:

- **Observation Space (Hardware-Observable Only — Zero Privileged Truth, With Short-Term Memory):**
  - Core per-step signals (~38 floats):
    - `q` (6), `q_dot` (6), `q_cmd - q` (6) — rounded to STS3215 encoder ticks (`4096 counts/rev`)
    - `p_pinch` (3) — FK from measured encoders
    - `p_cube_init` (3), `yaw_cube_init` (1), `p_dest` (3) — frozen from initial AprilTag snapshot
    - `p_target_phase - p_pinch` (3) — active waypoint error
    - `phase_onehot` (6), `progress` (1), `prev_action` (3)
  - **Temporal History (Required for System ID & Touchdown Sensing):** Stack the last **4–8 steps** of `(q, q_dot, q_cmd - q, prev_action)` (or use `RecurrentPPO`) so the actor can distinguish soft stiffness (`0.7× kp`) from heavy cube mass (`60 g`), identify which side of the stiction hysteresis band each joint sits on, and feel early table touchdown from sudden Z-tracking stalls.
  - **Asymmetric Actor–Critic:** During MuJoCo training, give the **critic** privileged simulator state (exact cube pose, mass, desk tilt, contacts) for fast, low-variance value learning while restricting the deployed **actor** strictly to hardware-observable history.
- **Action Space, Authority & Compliant Contact Shaping:**
  - Match residual authority to the measured Rung C failure magnitude (covering `LIFT`, `CARRY`, and `LOWER` — and `APPROACH`/`DESCEND` if sag/bias breaks grasps — so heavy-cube sag of `10–20 mm` does not saturate a `1–2 mm` cap), gated by the table-height-corrected FK geom-clearance checker.
  - Penalize excessive `||q_cmd - q||` / downward contact force during `LOWER` so the policy backs off compliantly on early touchdown instead of driving into a high spot.
  - Carry over the reach **smoothness penalty** (`mean |Δq_cmd| <= 0.25°/step`) so RL cannot exploit servo dithering to break stiction.
  - Account for **asymmetric-jaw centering** along the closing axis in `InitialPoseFeedback` (and include `Present_Load` if Rung 0 shows clean signal) to reduce unobservable error where cheap.
- **Measured Domain Randomization Ranges (Anchored ~1.5–2× Real Residuals):**
  - Camera XY bias: `Uniform(-5 mm, +5 mm)` per episode (covers our measured `4.34 mm` registration residual)
  - Camera yaw noise: `Uniform(-2°, +2°)`
  - Table Z offset error: `Uniform(-3 mm, +3 mm)` **plus table roll/pitch tilt: `Uniform(-1.5°, +1.5°)`**
  - Cube mass: `Uniform(5 g, 60 g)` (validated against a heavy-payload MuJoCo `CalibratedSimGate` before training)
  - Servo stiffness (`0.7–1.4×`), friction/stiction band (`0.5–1.5×`), finger/table contact friction (`0.5–1.5×`), command delay (`0–1 step`), transfer sweep (`12°–60°`)
- **Ordered SAC / Residual-RL Ablation Ladder (Highest Impact & Easiest First — Test One by One):**
  *(Already in our codebase and retained: proper `terminated` vs. `truncated` bootstrapping, matching potential-shaping & SAC `gamma`, `use_sde` / `target_entropy` / `gradient_steps` hooks in `SacTuning`.)*

| Priority | Trick | Impact / Effort | What It Fixes |
|---|---|---|---|
| **1** | **Exclude inactive scripted phases from the replay buffer** (macro-step through `RELEASE`/`RETREAT`/`SETTLE` & unassisted parts of `ACQUIRE`) | **Very High / Easy** | Today ~55–65% of stored transitions come from phases where RL's action is ignored, injecting pure noise into `Q(s, a)` and wasting half the buffer |
| **2** | **Fixed physical obs scaling** (replace drifting `VecNormalize`, keep `norm_reward=False`) | **High / Easy** | Eliminates off-policy replay-buffer non-stationarity from drifting mean/std, keeps SAC entropy temperature `α` calibrated, and removes `vecnormalize.pkl` deployment coupling |
| **3** | **Action EMA low-pass filter (`α ≈ 0.4–0.6`) + `use_sde=True`** | **High / Easy** | Guarantees physically smooth `30 Hz` servo motion in sim and real instead of relying solely on smoothness penalties |
| **4** | **Tighter `target_entropy`** (e.g., `-1.5 × dim(A)` vs. default `-dim(A)`) | **Med-High / Trivial** | Lets SAC settle cleanly onto fine millimeter-scale corrections late in training instead of wandering |
| **5** | **Zero-init actor output layer + seed replay buffer with scripted rollouts** | **Very High / Low-Med** | Starts training *at* the working scripted baseline instead of trashing early episodes with random `[-1, 1]` actions |
| **6** | **`LayerNorm` in critic MLP (or drop-in `sb3-contrib` `TQC`)** | **High / Low-Med** | Prevents Q-value overestimation and critic instability under heavy domain randomization or higher `gradient_steps` |
| **7** | **DR curriculum (`0% → 100%` over first `20–30%`, retaining `~20%` nominal mix)** | **Med-High / Medium** | Prevents early replay-buffer starvation when full `60 g` / `±1.5°` tilt / `1.5×` stiction breaks initial placements |
| **8** | **Critic warmup** (train `Q` on seeded scripted buffer before unfreezing actor) | **Med-High / Medium** | Prevents an untrained critic's step-1 garbage gradients from kicking the zero-initialized actor away from the baseline |
| **9** | **Asymmetric Actor–Critic** (`Dict({"actor", "critic"})` obs + custom SB3 extractor) | **High / Med-High** | Gives the training-only critic privileged cube/mass/tilt truth for low-variance learning while keeping the deployed actor strictly hardware-observable |

- **Acceptance Gate Before Real Deployment:** Must pass the paired simulation stress suite (zero table contacts, zero warnings, `mean |Δq_cmd| <= 0.25°/step` without dithering, statistically meaningful improvement over the calibrated scripted baseline under the measured noise/tilt/payload perturbations) before running paired trials on `/dev/so101_follower`.

### 4.8 Connections to RBE 501 (Robot Dynamics) for the Academic Paper

Every major mechanism in this transfer pipeline maps directly to classical **RBE 501** fundamentals — framing clearly what analytical modeling solves vs. where learned residual control closes the remaining sim2real dynamics gap:

| RBE 501 Concept | Where It Appears in This System | Role in the Sim2Real Paper |
|---|---|---|
| **Coordinate Frames & Homogeneous Transforms (`SE(3)`)** | Hand-eye registration (`base_from_anchor_a/b`), planar AprilTag homography → `robot_mount` → MuJoCo world (`z_world_table = 0.48241 m`), and 3-point desk-tilt plane fitting | Separates removable geometric setup bias (`7.41 mm` height shift, `4.34 mm` XY registration offset) from true dynamics error |
| **Forward / Inverse Kinematics & Workspace Boundaries** | `JawIKSolver` with sequential seeding (`q_seed = q_prev`), `±180°` jaw-symmetry branch selection for `wrist_roll` margins, and cylindrical `(r, θ, z)` `CARRY` arcs staying inside `[140, 220] mm` | Prevents kinematic singularities, inner-radius chord violations, and mechanical stop hits during wide `55°+` transfers |
| **Trajectory Generation & Time-Scaling** | Pre-planned waypoint sequence `q_ref[0..T]` with trapezoidal / minimum-jerk velocity ramps and lag-gated time-scaling, verified before motion | Eliminates per-step IK jitter from the `30 Hz` loop and guarantees smooth, collision-free nominal motion |
| **Rigid-Body Dynamics & Gravity Compensation** | Analytical manipulator equation \(\tau = M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) + \tau_{\text{fric}}\) using MuJoCo `g(q)` gravity feedforward (`Δq_ff = g(q) / k_p`) | Cancels nominal static link droop analytically; defines the exact boundary where unmodeled payload mass, servo stiffness drift (`k_p`), and Coulomb stiction (`τ_fric`) begin |
| **Compliant / Guarded Contact Control** | `LOWER` **Guarded Move** exploiting the STS3215 PD loop (`τ = k_p(q_cmd - q)`) as a proprioceptive spring for touchdown detection inside an `8 mm` guard window, followed by zero-stress relaxation (`q_cmd ← q_actual`) | Demonstrates safe surface contact without a wrist F/T sensor and prevents stored elastic energy from flicking the cube at release |
| **System Identification & Residual Learning** | Measured actuator calibration (`P_Coefficient`, friction/stiction deadband, Rung 0 gripper load/width curve) + `4–8` step encoder history feeding `5D Δq` Residual RL | Shows how classical dynamics + physics-informed calibration shrinks the gap so lightweight Residual RL only has to learn unmodeled real-world dynamics (unknown payload, stiction hysteresis, tilted-desk contact) |
