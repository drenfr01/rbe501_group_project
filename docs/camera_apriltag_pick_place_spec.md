# Camera + AprilTag Pick-and-Place: Sim2Real Spec

## 0. Ultimate Research Goal (Why We're Doing This)

Our class paper is about **where traditional math-based robotics breaks down—and where sim2real RL actually beats it**.

Every robot controller sits on a spectrum:
1. **Traditional math / model-based control (IK + analytical dynamics):** You calculate joint angles from link geometry (inverse kinematics), add gravity compensation (`torque / kp`) from known masses, and use textbook contact/friction equations to predict grip and placement. It is clean, fast, and explainable—**until the real world stops obeying the textbook.**
2. **Calibrated simulation (MuJoCo):** Adds springs, damping, stiction, contact cones, and multi-body physics—closer to reality, but still built on assumptions.
3. **Sim2Real RL (trained in randomized sim, deployed on the real arm):** Learns a feedback policy that reacts to measured joint errors and camera observations without needing exact analytical equations for every ugly physical effect.

**What we are trying to prove (with measured numbers on the real SO-101):**
- When the task is easy (bare arm, light cube, ideal geometry), **traditional IK + scripted math works great**—just like we already saw in simulation.
- As physical reality gets messy (**heavier cubes, unmodeled payload sag, direction-dependent gear friction/backlash, servo torque limits, compliant 3D-printed fingers, finger-cube slip, and noisy camera poses**), hand-calculated IK and analytical dynamics accumulate errors or fail outright—and patching them with hand-tuned equations becomes brittle.
- Our goal is to **measure that exact breakdown curve** on the real robot across cube weights and poses, and test whether a **sim2real RL policy** (trained with dynamics + perception randomization on hardware-observable signals) maintains accuracy and grasp reliability **where traditional IK and calculated dynamics start failing**.

---

## 1. Current State (Plain English)

- **Simulation pick-and-place works end-to-end.** Under calibrated arm stiffness and nominal servo effects (`SO101PickPlace-v1`), our scripted controller completes reach → grasp → lift → carry → place → release → retreat at 100% on the final test batches with zero sampled table contacts.
- **RL currently matches the script, but doesn't beat it.** A 10k-step SAC residual pilot passed 60/60 nominal and 320/320 small-push trials, but showed no measurable advantage over the script.
- **Camera hardware is verified in the devcontainer.** The Partabot USB camera works inside Docker at `/dev/video0` (`1920×1080` MJPG, ~23–30 fps, fixed focus, manual exposure supported). At ~2 ft away angled ~35°–40° down, a 25 mm cube spans ~40–55 pixels (~1.9–2.6 px/mm)—sharp enough for `DICT_APRILTAG_36h11` tracking without buying a new webcam.
- **Reaching hardware infrastructure already exists.** Real Feetech bus control, safety guards, joint mapping, and arm stiffness/friction calibration live in `src/rbe_501_so101/hardware/` and `data/calibration/actuator_calibration.json`.

---

## 2. What "The Script" Actually Is—and How It "Cheats"

### What "the script" is

When we say **"the scripted controller"** (or "the script"), we mean a hand-coded, step-by-step classical controller—**zero neural networks**—built across `control/timed_oracle_acquisition.py` and `control/contact_tracked_place.py`. It walks through six fixed stages like a state machine:

1. **Raise & Align:** Lift the gripper up first, then use **damped least-squares IK** (`JawIKSolver`) + **model-based gravity feedforward** (`q_ideal + gravity_torque / kp`) to hover over the cube and line up the jaws with the cube's faces.
2. **Cartesian Descent:** Step straight down 2 mm at a time with a small tracking-error correction loop, checking a private copy of MuJoCo on every step to verify the arm stays ≥ 4 mm above the table.
3. **Close & Lift:** Once aligned, close the moving jaw to `0°`, wait for a steady grasp, and lift 7 cm.
4. **Carry:** Move horizontally in 2 mm increments to a point above the destination.
5. **Contact-Aware Lowering:** Lower toward the table while correcting XY/Z tracking lag; the instant the cube touches the table, stop pushing downward and finish nudging XY into place.
6. **Release, Retreat & Settle:** Slowly open the jaw, pull up ≥ 4 cm, and wait 2 seconds to verify the cube rests still within 10 mm of the target.

### How the script (and `SO101PickPlace-v1`) "cheats" having a camera and sensors

Right now, the script works at 100% in simulation partly because **it reads hidden ground truth directly out of MuJoCo's internal memory**—things a real SO-101 cannot see without a camera or extra sensors:

1. **Exact cube position (`cube XYZ`) every 33 ms:** Read straight from MuJoCo's physics state—zero pixel noise, zero latency, and never blocked by the gripper fingers even while holding the cube.
2. **Exact cube rotation (`cube_yaw` / quaternion):** Read directly from the cube's MuJoCo rotation matrix (`data.xmat`) so the IK solver knows the exact angle of the cube's faces.
3. **Exact cube velocity (`qvel`):** The release guard waits until the cube's true linear speed drops below `0.01 m/s` (and angular speed below `0.1 rad/s`) before opening the jaws and grading success.
4. **Exact fingertip contact flags ("is the cube grasped?"):** MuJoCo inspects its internal collision contact list (`data.contact`) to report whether *both* finger pads are touching the cube. The lift guard refuses to lift until it sees 5 consecutive steps of two-pad contact, and immediately aborts if contact breaks mid-carry. The real SO-101 has no fingertip touch sensors.
5. **Exact table-support flag ("is the cube touching the table?"):** MuJoCo checks `data.contact` for cube-vs-table contact. That single boolean tells the lowering controller when to stop pushing down and tells the release guard when it is safe to open the gripper. The real table has no force plate.
6. **Exact cube mass (in RL observations):** `SO101PickPlace-v1` hands the cube's true mass directly to the RL policy. A real robot has no scale.
7. **Exact future collision checks:** Before executing a move, the script runs MuJoCo forward kinematics on a scratch copy of the simulator to confirm ≥ 4 mm clearance above the exact modeled table plane.

---

## 3. Where Our Simulation Diverges from Reality (and Where Friction Will Hit)

Even after we replace the "cheat" signals with our AprilTag camera and servo encoders, the real SO-101 will behave differently from our current simulation in several ways that will cause immediate friction on hardware:

| Area | What simulation assumes today | What happens on the real SO-101 (expected friction) |
|---|---|---|
| **Gripper & contact physics** | Uncalibrated placeholder jaw dynamics; fixed pad/cube friction; `0°` jaw command safely grips 5–20 g cubes without bouncing or crushing. | Real STS3215 jaw compliance, 3D-printed finger flex, and actual tape/PLA friction will differ. A `0°` command could either drop heavier cubes or stall/overheat the gripper motor. |
| **Arm stiffness & gravity model** | Shoulder-lift, elbow, and wrist-flex stiffness (`kp`) were measured bare-arm; **pan and wrist-roll `kp` are still guesses**. Gravity feedforward uses exact URDF/MJCF link masses. | Real link weights, cable tension, and heavier cubes shift sag away from the model—especially at full reach—causing the gripper to arrive low or tilted. |
| **Backlash, gear slop & stiction** | Simple friction band fitted on an unloaded reaching arm; zero gear backlash or link flex. | Under load (holding a cube), gear slop and static friction grow. Small 1–2 mm Cartesian nudges during descent/lowering can stick and then suddenly jump (stick-slip), knocking the cube over. |
| **Kinematic & table-height mismatch** | Perfect link lengths, perfect joint zero offsets, and an exact flat table at `rest_z = 0.4875 m`. | Small servo zero-offset errors (1–2°) or 3D-print tolerances shift the real pinch point by several millimeters—enough to push the cube sideways or hit the table before the model expects contact. |
| **Perception noise & occlusion** | Perfect, instantaneous, unoccluded cube XYZ + yaw + velocity. | Our AprilTag camera will have ~1–2 mm position jitter, ~1–2° yaw noise, 1–2 frames of USB latency, and **occlusion** as soon as the arm/fingers move over the cube. |
| **Timing & USB bus jitter** | Fixed 1-step (33 ms) arm command delay; gripper delay not modeled. | Real USB serial + camera capture have variable latency; waiting for "5 stable frames" with noisy sensors can stall or trigger false aborts. |
| **No domain randomization in `v1`** | `SO101PickPlace-v1` trains on one fixed nominal arm model with a short 3–5 cm transfer. | Any policy trained without randomizing stiffness, friction, backlash, gripper grip, payload mass, and camera noise will overfit to MuJoCo and break on the real desk. |

**Bottom line:** These exact divergences are not a failure of the project—**they are the subject of the paper.** Every place where the scripted IK + gravity model struggles on the real arm (and why) is concrete evidence of the sim2real dynamics gap, and gives us a real, un-saturated problem for RL to solve.

---

## 4. Step-by-Step Plan

### Step 1 — Rigidly Mount & Lock the Camera

- **Mount:** Fix the Partabot camera rigidly to the same desk as the SO-101 (~45–60 cm away horizontally, ~35–45 cm above the tabletop, angled ~35°–40° down) with headroom above the lifted gripper.
- **Lighting & settings:** Add steady desk lighting (minimizing glare on the table), set `power_line_frequency=60 Hz`, and switch `auto_exposure` to manual (`1`) with a fixed `exposure_time_absolute` so brightness and blur don't drift when the arm moves.
- **Printable assets:** Generate a 1:1 scale printable sheet containing:
  - A ChArUco / checkerboard pattern for intrinsic calibration,
  - One **50 mm table anchor tag (`ID 0`)** taped flat beside the SO-101 base,
  - **20 mm cube tags (`IDs 1–5`)** sized for the top (and optionally sides) of the 25 mm cube, plus an optional small tag for gripper accuracy checks.

**Exit check:** Camera cannot wiggle when the arm moves; live `1920×1080` MJPG stream holds steady exposure and crisp tag edges.

---

### Step 2 — Calibrate the Camera & Measure Its Accuracy First

1. **Intrinsic calibration:** Capture 20–30 varied angles of the printed board, solve camera matrix `K` and distortion `dist`, and save to `data/calibration/camera_calibration.json` (with reprojection error recorded).
2. **Extrinsic calibration (`base_T_cam`):**
   - Measure the anchor tag (`ID 0`) pose relative to the SO-101 shoulder-pan base frame (`base_T_anchor`)—verified by touching/aligning known reference points with the arm or a measured jig on the desk.
   - At runtime, detecting `ID 0` computes `base_T_cam = base_T_anchor @ inv(cam_T_anchor)`. If the mount ever shifts slightly between sessions, re-detecting `ID 0` automatically recovers `base_T_cam`.
   - Verify a tag sitting flat on the desk reports the expected table height `rest_z`.
3. **Standalone accuracy gate (before touching robot control):**
   - Slide a 20 mm tag along a ruler/grid on the desk by known steps (e.g., 0, 50, 100 mm in X/Y) and rotate it (0°, ±30°, 45°).
   - Measure static jitter (std dev over 30 frames) and step-distance / yaw error.
   - **Target:** ≤ 2.0 mm position error, ≤ 2.0° yaw error, sub-millimeter static jitter. Log the numbers in `reports/findings/`—never claim robot accuracy finer than this floor.

---

### Step 3 — Build & Unit-Test the Perception Module

Follow the repository architecture (Protocols, frozen dataclasses, Repository pattern, TDD):

- **`src/rbe_501_so101/perception/`** (small, typed modules):
  - `types.py`: frozen dataclasses `CameraIntrinsics`, `CameraExtrinsics`, `TagDetection`, `CubePoseEstimate(position_m, yaw_rad, timestamp_s, reprojection_err_px, valid)`.
  - `protocols.py`: `FrameSource` (camera/mock) and `CubePoseEstimator` protocols.
  - `calibration.py`: `CameraCalibrationRepository` (load/save/validate `data/calibration/camera_calibration.json` with SHA-256/config checks).
  - `apriltag.py`: `AprilTagPoseEstimator` (`cv2.aruco`, `DICT_APRILTAG_36h11`, `SOLVEPNP_IPPE_SQUARE`, multi-frame median averaging while stationary, anchor-tag re-anchoring).
- **`scripts/sim2real/collect/`**:
  - `generate_tags.py`: generate exact 1:1 printable ChArUco + AprilTag sheets.
  - `calibrate_camera.py`: interactive intrinsic + extrinsic calibration and accuracy check.
  - `preview_tags.py`: live overlay showing detected cube XYZ (mm), yaw (deg), and frame rate.
- **Sim verification test:** Render a synthetic AprilTag cube in MuJoCo, pass the RGB frame through the exact same `AprilTagPoseEstimator`, and assert recovered pose matches MuJoCo truth within ±2 mm and ±2°.

---

### Step 4 — Replace Simulator "Cheat" Signals with Hardware-Observable Proxies

Every signal used by the pick-and-place stack must come from a real sensor:

| Sim signal (`SO101PickPlace-v1`) | Hardware replacement |
|---|---|
| Initial cube XYZ + yaw | **Camera (`AprilTagPoseEstimator`)**: average 5–10 frames while the arm is at home (zero occlusion). |
| Cube pose during carry/lower | **Kinematic handoff**: once grasped, estimate `p_cube(t) = p_pinch(t) + offset` from joint encoders (camera may be occluded by fingers). |
| Grasp contact (was 2-pad MuJoCo flag) | **Gripper servo feedback**: after closing, a held 25 mm cube holds the jaw open above a calibrated empty-closed threshold (measurable via `q_gripper` and `q_cmd - q_gripper`). |
| Table touchdown (was cube/table flag) | **Calibrated `rest_z` plane** (from camera extrinsics) + measured arm Z settling / command-vs-measured Z lag. |
| Final resting error (eval & paper) | **Camera (`AprilTagPoseEstimator`)**: snapshot after retreat to measure real XY error, yaw error, and confirm the cube stayed upright. |

Also run a short **real gripper calibration check** (`scripts/sim2real/collect/`): close the real jaw empty vs. on the 25 mm cube across a few closing targets so we know the real empty-stop angle, held-cube angle, and safe closing command (replacing the uncalibrated sim `0°` guess).

---

### Step 5 — Staged Hardware Execution & Sim-vs-Real Gap Audit

Run the **scripted controller first** (no RL yet) in increasing stages, using existing hardware speed/travel limits and e-stop:

1. **Stage A — Look & Hover (no contact):** Place cube anywhere in the 14–22 cm workspace at 0° / ±30° yaw. Read pose from camera, command arm to hover 5 cm above the cube, and verify alignment visually + with a gripper tag.
2. **Stage B — Grasp & Short Lift:** Test one repeatable spot and cube mass first; confirm clean closing, grasp detection via gripper encoder, and a 4–5 cm lift without table collision.
3. **Stage C — Full Pick-and-Place across Masses/Poses:** Add carry, touchdown, release, retreat, and post-retreat camera measurement. Vary cube mass (light → heavy) and yaw.
4. **Matched Sim-vs-Real Replay:** Replay the exact physical start poses, destinations, and masses in MuJoCo. Log **every success and failure** in `reports/findings/` (with commanded vs. measured joints, gripper traces, camera-measured errors, and failure stage).

**Outcome of Step 5:** A concrete, measured list of where the real robot diverges from simulation (e.g., heavier-cube sag, stiction/stick-slip during lowering, grasp slip, placement overshoot). This is also core data for the class paper.

---

### Step 6 — Build Hardware-Deployable `SO101PickPlace-v2` & Train RL on the Real Gap

Only after Steps 2–5 define the real sensing noise and physical gap:

1. **Clean observation space (zero cheat inputs):**
   - Keep only hardware-observable values: encoder `q`, `qvel`, `q_cmd - q`, FK `p_pinch`, camera-estimated initial/visible cube `(x, y, yaw)` with **injected camera noise + frame latency** matching Step 2, destination `(x, y)`, phase/progress, and previous action.
   - **Remove** simulator `contacts`, true `mass`, and noiseless `cube_velocity`.
2. **Dynamics & perception randomization:**
   - Randomize arm stiffness, damping, stiction, 0–1 step USB delay, gripper closing compliance/friction, cube mass (unobserved), and camera pose noise/bias—centered on the measured hardware calibration.
3. **Give RL meaningful authority over the real failure mode:**
   - Expand residual authority where Step 5 showed the scripted baseline struggling (e.g., wider/longer workspace transfers, heavier unknown payloads, sag/stiction compensation during descent/carry/lowering, or smoothness penalties like `residual_ik_sim2real_smooth` to prevent servo dithering).
   - Keep hard joint/clearance/rate safety shields beneath the policy.
4. **Train & evaluate properly:**
   - Start with **multi-seed SAC** (3 seeds, proper training budget once a short pilot proves signal above the scripted baseline). Consider **TD3** (or lower `target_entropy` in SAC) if holding jitter appears, or **RecurrentPPO** if inferring hidden payload/friction from history proves necessary.
   - Gate transfer on the same strict protocol used for reach: policy must beat scripted/classical baselines in randomized sim without dithering or table collisions before running on the real SO-101.
5. **Deploy & compare on hardware:**
   - Run matched real-world trials comparing **scripted baseline vs. trained RL policy** across cube masses using the camera for independent millimeter placement error, and record the final sim-vs-real comparison in `reports/findings/`.

---

## 5. Immediate Next Actions

1. **Print the calibration & tag sheet** (ChArUco board + 50 mm anchor tag + 20 mm cube tags) and mount the camera rigidly at the verified desk position.
2. **Implement Step 2–3 (TDD):** `perception/` modules + `generate_tags.py` + `calibrate_camera.py` + synthetic MuJoCo tag test.
3. **Run the camera accuracy check** on the desk and log the measured millimeter error floor in `reports/findings/`.
