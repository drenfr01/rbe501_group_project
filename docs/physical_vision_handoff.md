# SO-101 physical vision handoff

Review: [draft PR #12](https://github.com/drenfr01/rbe501_group_project/pull/12).
Physical deployment validation remains pending; this document does not authorize
robot motion.

## Read this first

Objective: use a fixed external RGB camera and AprilTags to find a stationary
cube and destination, then reach, grasp, lift, carry, place, release, retreat and
verify placement. This branch prepares the camera/calibration workflow and
contains a validated **simulated** stationary-vision pilot. **Physical camera,
physical localization and physical vision-controlled manipulation are pending.**

Branch: `feature/simulated-apriltag-perception`, PR targets `main`; do not assume
it is merged. Read `AGENTS.md` and inspect Git status before changing files.
All camera-only commands below are read-only with respect to the robot: they
never open its motor bus, enable torque or issue robot motion. They can save
camera images/calibration files when requested.

## Architecture and implementation map

```text
MujocoCamera or UsbCamera -> RGB CameraFrame + intrinsics/distortion + timestamp
 -> shared OpenCV 36h11 detection -> camera-frame tag poses
 -> surveyed table anchors -> camera-to-robot transform
 -> known-plane corner rays -> stationary cube/destination poses
 -> simulation-only initial-pose scripted controller adapter
 -> simulated grasp/support/velocity guards -> carry/place/retreat
 -> new stationary image for final placement verification
```

| Files | Responsibility |
|---|---|
| `perception/camera.py`, `usb_camera.py` | Shared calibrated RGB frames; offscreen MuJoCo and explicit USB sources |
| `perception/detection.py`, `geometry.py` | Exact 36h11 patterns, detected corners/IPPE poses, rigid transforms |
| `perception/localization.py`, `anchors.py` | Full 3D localization and surveyed-anchor camera estimation |
| `perception/planar.py` | Stationary flat-cube/table ray intersections and square fitting |
| `perception/scene.py`, `session.py` | Opt-in simulated camera/stickers; baseline MJCF remains unchanged |
| `perception/workspace.py`, `observation.py` | Temporary perception region and separate observation pose |
| `perception/vision_control.py` | Initial vision pose injection and sensed-hand propagation; simulated feedback remains |
| `perception/physical_setup.py`, `calibration.py` | Measured physical configuration loading and separate intrinsic calibration |
| `perception/visualization.py` | Display-only overlays, never fed back as camera measurements |
| `scripts/perception/usb_camera.py` | USB discovery, preview, raw image capture, real-tag detection and read-only planar localization |
| `scripts/perception/calibrate_camera.py` | Board preview/verification and offline physical ChArUco calibration |
| `scripts/perception/camera_demo.py` | Simulated camera window alongside the normal MuJoCo viewer |
| `scripts/perception/stationary_benchmark.py`, `vision_sequence.py` | Paired ablations, held-out gates, and simulation-only control tests |
| `hardware/real_backend.py`, `bus.py`, `joint_mapping.py` | Existing real joint-command/encoder backend and normalized motor status |
| `hardware/safety.py`, `path_safety.py`, `session.py` | Existing model-based command/path checks and hardware session wiring |

Paths without a prefix in this table are under `src/rbe_501_so101/`.
The real backend supports reaching/joint feedback; it is **not** a drop-in
physical grasp backend for the MuJoCo-specific pick/place state machine.

## Evidence: validated versus prepared

Historical reports and compact archived evidence are committed under
[`reports/evidence/2026-11-29_perception`](../reports/evidence/2026-11-29_perception).
Large raw experiments/checkpoints are not needed in the PR. Raw run directories
referenced by older reports may exist only on the development PC; reproduce them
with the commands below. Do not infer neural weights exist from a report.

| Experiment | Result | Meaning |
|---|---|---|
| Original multi-face/full-3D 108-case sweep | 43/108; 5.39 mm mean, 8.31 mm p95 XYZ error | Cross-face conflicts, small-tag depth bias and occlusion |
| Top-only on same 108-case suite | 77/108; 7.08 mm mean, 11.09 mm p95 XYZ | Better rejection coverage, not a cure for depth bias; conditional populations differ |
| Restricted top-only/full-3D development | 47/48; 3.07 mm mean XY with A | A smaller test population, not an algorithm improvement |
| Observation pose added | Same A-only cube result; B becomes visible | Clears the secondary anchor |
| Known-plane development | 48/48; 0.598 mm mean XY A-only, 0.327 mm joint A+B | Main algorithm improvement |
| Historical fresh planar test (40 scenes) | 40/40; 0.319 mm mean XY, 0.379 mm p95, 0.053-degree mean yaw | Initial stationary engineering targets met in ideal rendered images |
| Vision-based simulated reaching | 1 fixed + 8 randomized successes | 9/9 total, not physical validation |
| Vision-based simulated full task | 1 fixed + 16 randomized successes | 17/17; random placement 2.95 mm mean / 4.56 mm max XY |
| Historical regression | 497 passed, 1 optional LeRobot skip; later overlay checks 44 passed | Historical milestones |
| Final preparation regression | **522 passed, 1 optional LeRobot skip** | Latest result after incorporating main; [preparation report](../reports/findings/2026-11-29_physical_vision_preparation.md) |
| USB discovery/capture/configuration | Mock and recorded-image tests | Prepared, **no camera connected/tested** |
| Physical calibration, robot-frame localization, grasping | Pending | No fabricated camera matrix or surveyed anchor pose |

Detailed comparisons: [stationary findings](../reports/findings/2026-11-29_stationary_planar_localization.md),
[initial camera findings](../reports/findings/2026-11-29_camera_apriltag.md),
[viewer update](../reports/findings/2026-11-29_viewer_overlay_cleanup.md).
Repeated ideal images are not independent physical noise trials. Forty successes
do not certify a population failure rate or a hardware grasp tolerance.

### Why top-only and known-plane

The cube has one 20 mm top tag in the selected configuration. The earlier
multi-face mode is preserved, but independently estimated tiny side tags often
disagreed, including ambiguous poses. Simplifying avoids that conflict.

Before motion, the cube rests flat on a known table. Its top plane is table
height plus measured cube height; its center is half that height above the
table. Undistorted corner rays intersect that plane, and a 2D square fit gives
XY/yaw. The small tag's apparent size no longer has to determine depth.
Destination rays similarly intersect the tabletop, then apply a measured
marker-to-goal offset. **Z is imposed by the prior, not accurately sensed by a
depth camera.** This method must not be used for lifted/tilted tracking. Geometry
checks cannot detect every violation of the prior.

The only hardware compatibility change to these calculations is making measured
anchor/destination black-square sizes configurable instead of fixed at 50 mm.
Simulation defaults and equations are unchanged. A 712-record paired recheck
retained identical success outcomes and pose errors with the default sizes.

## Environment setup and reproducible simulation commands

Use Python **3.12+** and the existing `uv` workflow:

```powershell
git fetch origin
git switch --track origin/feature/simulated-apriltag-perception
uv sync --locked --extra vision --group dev
```

If the local branch already exists, switch to it and use `git pull --ff-only`
only after inspecting/preserving local changes. After the PR is merged, use main
instead. Vision is an optional extra pinned to `opencv-python==4.11.0.86`.
Do not install multiple OpenCV packages into the same environment.

This PR commits the portable optional-vision dependency/lock change. The original
Windows PC's existing CUDA-source overrides remain local and are not silently
published or overwritten. Its RTX 5070/CUDA build remains functional. A fresh
checkout may use the baseline PyPI Torch build; GPU setup is a separate platform
configuration task, unnecessary for camera-only commands. Do not run long RL
training or replace checkpoint files as part of this handoff.

```powershell
# Paired stationary A-F comparisons and fresh held-out/negative-image gates.
uv run --locked --extra vision python -m scripts.perception.stationary_benchmark --fresh-seed 629000 --out experiments/my_stationary_validation_1

# Independent original broad sweep, if needed for comparison.
uv run --locked --extra vision python -m scripts.perception.evaluate --out experiments/my_multiface_1
uv run --locked --extra vision python -m scripts.perception.evaluate --top-tag-only --out experiments/my_top_only_1

# Simulated camera viewer: no polygon unless explicitly requested.
uv run --locked --extra vision python -m scripts.perception.camera_demo --top-tag-only --restricted-workspace --observation-pose --localization planar --second-anchor --anchor-fit joint --out experiments/my_camera_view_1
```

Append `--show-workspace` for the labeled cyan region. Green outlines are detected
tags, yellow crosshair is estimated cube center, and high-contrast labels show
coordinates/reprojection error. The demo opens a stationary camera window and
normal MuJoCo viewer; Q/Escape exits. `--headless` saves an image. Use new output
directories; previous results are never intentionally overwritten.

```powershell
# Simulation only: run incrementally, inspect each result before the next stage.
uv run --locked --extra vision python -m scripts.perception.vision_sequence --validation experiments/my_stationary_validation_1 --mode reach --stage fixed --out experiments/my_vision_reach_1
uv run --locked --extra vision python -m scripts.perception.vision_sequence --validation experiments/my_stationary_validation_1 --mode reach --stage random_both --count 8 --out experiments/my_vision_reach_random_1
uv run --locked --extra vision python -m scripts.perception.vision_sequence --validation experiments/my_stationary_validation_1 --mode pick-place --stage fixed --out experiments/my_vision_place_1
uv run --locked --extra vision python -m scripts.perception.vision_sequence --validation experiments/my_stationary_validation_1 --mode pick-place --stage random_both --count 16 --seed 429000 --out experiments/my_vision_place_random_1
```

These are **not physical-robot commands**. The runner checks the successful gate,
camera/installation settings and exact estimator hashes. If source/settings
change, rerun independent validation rather than bypassing the gate. The saved
RL policy is not loaded: the simulation pilot uses scripted zero residuals.

## Camera and temporary workspace assumptions

Simulation camera: fixed, 1920x1080 RGB, 45-degree vertical FOV, nominal 30 FPS,
zero distortion. It is 0.55 m above table and 0.40 m horizontally from look-at
`(0.02,0,0.475)` world meters, about 53.97 degrees below horizontal. These are
placeholders; they do not describe the as-yet-unreceived camera. Processing does
not necessarily sustain 30 FPS. Camera orientation is derived from position and
look-at, not a separate inconsistent Euler angle.

Temporary region: radius 0.175-0.205 m, bearing -32 to -12 degrees around the
simulated pan axis `(-0.1611647,0)` world meters; nearby 3-5 cm transfers. The
model base frame is elsewhere: `robot_mount` is world `(-0.2,0,0.4775)`. The
separate simulated observation pose is `(-60,-45,60,20,0,45)` degrees, with about
18.7 mm static clearance. **Do not copy those positions/angles onto real hardware.**

The final objective is a substantially larger camera-facing reachable region,
with randomized pickup and destination positions. This temporary region is not
a permanent reduction of the baseline task. Map visibility, tag pixel coverage,
reachability, path clearance, sag and occlusion on the actual installation before
expanding. Reachable endpoints do not prove a safe transfer between them.

## Physical USB camera: first commands, no robot motion

Connect the camera to the PC, close competing camera applications and permit
camera access in the OS. Use a desktop display for OpenCV windows. Device indices
are not stable USB serial identities; rediscover after reconnect/reboot.

```powershell
uv run --locked --extra vision python -m scripts.perception.usb_camera --list-cameras
uv run --locked --extra vision python -m scripts.perception.usb_camera --device 0 --width 1920 --height 1080 --fps 30
```

Try `--backend dshow` or `--backend msmf` on Windows if auto fails; Linux can use
`--backend v4l2`. Probing is bounded to indices 0-5 by default; use
`--probe-limit N` up to 16 if needed. Each probe releases its device.
Before calibration, the viewer detects IDs/corners but **does not invent
intrinsics, metric distances or robot coordinates**. Q/Escape exits.

Check the displayed actual resolution and host frame delivery rate, focus on
20 mm tags at the operating distance, blur, glare and edge coverage. Host
timestamps are receipt times, not exposure times; driver-reported FPS is not a
latency measurement. Cameras can ignore requested settings. Calibrated mode
rejects resolution mismatch. Fix focus/zoom and resolution before calibration;
changing them later may require recalibration. Mount the camera rigidly and
check initial/post-retreat visibility with the actual arm in its verified pose.

For a bounded non-GUI capture check:

```powershell
uv run --locked --extra vision python -m scripts.perception.usb_camera --device 0 --headless --frames 30
```

No current physical capture is claimed: the commands are prepared and tested
with mocked devices/recorded simulated images. The camera-only module contains
no robot backend import or motor connection. Q in this viewer is not a robot
emergency stop.

## ChArUco intrinsic calibration

The stated existing board is 7x5 squares, nominal square 25 mm, marker 18 mm,
dictionary `DICT_APRILTAG_36h11`. **The actual PDF/board was not supplied to this
branch for verification.** Use its real print file at actual size/100%, without
fit-to-page scaling; measure multiple squares in both directions and black
marker sides. Mount flat on a rigid backing and avoid glossy reflections.

Generate an ID/layout preview for comparison, not a metrically scaled print:

```powershell
uv run --locked --extra vision python -m scripts.perception.calibrate_camera --preview data/board_preview.png
```

Create `data/` first if absent. Verify orientation, IDs and the OpenCV legacy
pattern convention against the actual board. The proposed default IDs are
0-16; use `--ids` with all 17 actual IDs and `--legacy` where appropriate. Do not
assume compatibility just because the dictionary name matches.

Capture about 20-30 diverse, sharp views at the final resolution/focus: near/far,
different tilts, rotations, image corners and center. Press S to save individual
raw PNGs, or use a time interval while repositioning the board:

```powershell
uv run --locked --extra vision python -m scripts.perception.usb_camera --device 0 --width 1920 --height 1080 --capture-dir data/camera_calibration/session_1 --capture-every 2 --max-captures 30
```

Capture saves **unannotated lossless pixels**, not the detection overlay. Delete
bad/blurred images manually after review; no automatic deletion is implemented.
Then run, replacing dimensions with actual measured values if different:

```powershell
uv run --locked --extra vision python -m scripts.perception.calibrate_camera --images data/camera_calibration/session_1 --camera-model YOUR_ACTUAL_CAMERA_MODEL --square-m 0.025 --marker-m 0.018 --confirm-board-match --out data/camera_intrinsics.json
```

At least 20 accepted views with eight or more board intersections are required.
The utility checks matching image dimensions and saves K, standard OpenCV
distortion, RMS error, board definition and accepted image names; it refuses
output overwrite. Inspect coverage/diversity and held-out reprojection. Investigate
RMS approaching/exceeding 1 pixel; a low RMS alone does not prove metric accuracy.
This path uses the standard pinhole/radial-tangential model, not a fisheye model.
No physical calibration file is generated by the simulation tests.

Remove the calibration board before operational localization: its marker IDs
overlap the cube/anchor IDs and could otherwise be mistaken for task markers.

## Task tags and exact physical measurements

| ID | Use | Nominal black square |
|---|---|---:|
| 0 | Primary table anchor A | 50 mm |
| 6 | Optional surveyed table anchor B | 50 mm |
| 1 | Cube top, centered and rigid | 20 mm |
| 7 | Destination marker beside landing area | 50 mm |

Use the exact OpenCV 36h11 dictionary. IDs 2-5 remain optional simulation
experiments, disabled in the selected top-only workflow. ID 10 gripper tracking
is disabled/unmeasured. ID 7 was not in the original stated print sheet and
needs a separate verified print. Measure the **outer black square**, not paper
or the white margin. Keep white margins; nominal 20 mm black plus its one-module
white border fits a 25 mm cube face. Check actual cube XYZ dimensions, label
centering/orientation and sticker thickness. Physical labels can affect contact
friction; the simulated visual-only stickers do not model that effect.

### Frame convention and survey procedure

`A_T_B` maps a point in B into A using column vectors. Translations are meters,
rotations are right-handed 3x3 matrices; the bottom row is `[0,0,0,1]`. The
physical robot base B must correspond to the model's **robot_mount root frame**,
not an arbitrary table origin or the shoulder-pan axis. Establish that frame
using known CAD mounting-hole/reference geometry and measured offsets, or a
separately validated robot-to-reference calibration. Do not guess its origin
from the camera image. Verify joint zero/sign calibration before using robot FK
as a survey instrument.

Define B +X nominal forward, +Y left, +Z up/normal to the flat table. Identify
the physical root origin and axis directions with a rigid reference. Measure:

1. Anchor A black-square center X/Y/Z in B, and yaw/orientation of its printed
   canonical axes. The center is the intersection of the black-square diagonals.
2. The same full transform for B if used, including its actual black size.
3. Table support surface Z in B; account for any mat, raised board or support
   surface. This initial planar implementation assumes table normal is B +Z.
4. Cube XYZ dimensions and top-tag center/orientation relative to cube center.
5. Destination marker center/orientation and the desired cube-center offset
   expressed in marker axes, including half cube height above the support plane.

Tag axes: x toward the right of the canonical printed tag, y toward its top,
z outward from its face. A flat upward-facing tag has z aligned with B +Z.
Yaw is counterclockwise from B +X viewed from above. For a flat anchor,
`B_T_A` contains `Rz(yaw)` and its surveyed center `(x,y,z)`. If table/base are
not level/parallel, stop: do not conceal tilt with a guessed height; a general
plane model/calibration is future work. Approximate camera height/angle helps
mounting and coverage but does not replace this survey.

The measured camera/tag relationships compose as:

```text
B_T_C = B_T_A @ inverse(C_T_A)
B_T_tag = B_T_C @ C_T_tag
B_T_cube = B_T_tag @ inverse(cube_T_tag)  # full-3D method
```

For the stationary method, B_T_C instead transforms undistorted image rays to
the known cube-top/table planes. OpenCV camera axes are +X right, +Y down,
+Z forward; MuJoCo rendering uses +X right, +Y up, -Z forward. The simulation
adapter handles that convention separately. Physical OpenCV poses already use
the detector's camera convention and must not get an extra MuJoCo flip.

## Fill and use the physical configuration

Copy `configs/vision/physical_setup.template.json` to a local file such as
`data/physical_setup.json`. It deliberately contains **null intrinsics/anchor
poses/table height**, nominal dimensions and status
`UNMEASURED_TEMPLATE_DO_NOT_USE_FOR_CONTROL`. No real survey values are invented.

Replace nominal tag/cube dimensions with measurements, set `calibration_file`
relative to the setup JSON (for example `camera_intrinsics.json`), match its
resolution, fill the anchor transforms/table height/destination offset, and
record the actual camera model/settings. The intrinsic file is the authoritative
K/distortion source; the template's optional inline fields are informational.
The destination field `destination_tag_from_cube_center_4x4` means the cube-goal
origin expressed in destination-tag coordinates. This implementation supports
its translation with identity rotation; arbitrary placement orientation control
is not implemented. The simulation's 100 mm marker offset is **not** a physical
measurement. Do not copy it without measuring your own intended landing point.

After checking the actual print and survey, set JSON booleans
`measurements_verified` and `printed_tag_sheet_verified_against_opencv` to `true`,
and status to `MEASURED_FOR_LOCALIZATION_VALIDATION`. This acknowledges inputs
for camera-only validation, not permission to move a robot. Record board
verification separately in the template. Null or malformed survey data is
rejected rather than defaulted to simulation coordinates.

```powershell
# Calibrated camera-frame tag axes/XYZ only; sizes below must be actual measured sizes.
uv run --locked --extra vision python -m scripts.perception.usb_camera --device 0 --calibration data/camera_intrinsics.json --anchor-size-m 0.050 --cube-tag-size-m 0.020 --destination-size-m 0.050

# Stationary robot-base localization, still NO robot connection or commands.
uv run --locked --extra vision python -m scripts.perception.usb_camera --device 0 --setup data/physical_setup.json --anchor-fit primary
uv run --locked --extra vision python -m scripts.perception.usb_camera --device 0 --setup data/physical_setup.json --anchor-fit joint
```

Primary mode requires 0/1/7 and uses A. Joint mode additionally requires measured
B and detected ID 6. Missing essentials or disagreement rejects the estimate;
no previous good pose or simulated truth replaces it. Configured measured sizes
are used consistently for detector PnP, joint anchor fitting and planar geometry.
No cube velocity, grasp or table support is inferred by these commands.
Bounded/headless output includes detected camera-frame translations, rotation
matrices and reprojection residuals; a measured setup additionally reports the
estimated `base_from_camera_4x4`, cube yaw and anchors used. These are estimates
for independent checking, not measurements of physical accuracy.

Validate against independent measured cube centers/destinations across positions
and yaws, not the anchor-derived estimates themselves. Save attempted trials,
including failures, actual inputs, signed XYZ/XY errors and yaw errors. Place
the cube flat/stationary; never use the planar method for lifted/tilted tracking.

## Remaining simulation dependencies and physical bridge audit

| Dependency | Current simulation | Physical interface already present | Remaining work/replacement |
|---|---|---|---|
| Initial cube/destination pose | Camera pixels, anchor survey, known planes | USB/shared estimator prepared | Actual intrinsics/survey and independent physical validation |
| Grasp confirmation | Both collision pads touch cube | Gripper encoder available through full bus position vector; no GraspBackend confirmation | Validate fusion of gripper opening/readback, camera and possibly load; no detector implemented here |
| Retention during lift/carry | Two-pad contacts; loss stops transport | Encoder/status reads exist | Physical retention guard and timeouts; hand-relative estimate cannot sense slip displacement |
| Cube velocity checks | Direct MuJoCo qvel in release/settle guards | No external cube-velocity sensor/interface | Timestamped camera tracking when visible, or other validated estimation; do not simply drop speed checks |
| Table contact/support | Cube/table contacts plus low/slow conditions | No direct table-support measurement | Validate support inference/sensor before physical release; vision alone during occlusion is insufficient |
| Placement confirmation | Simulated support/ungrasped/speed tests, then post-retreat camera | Post-retreat camera path prepared | Confirm resting, detached cube independently; reject blocked/missing final detections |
| Controller transitions | Timed FSM plus MuJoCo contact/speed/geometry guards | Real joint backend exists, not the full grasp FSM interface | Separate sensor/guard boundary and preserve timeout/release behavior; no direct backend substitution |
| Joint positions/velocity | Calibrated simulated sensing/stiction/delay | `LeRobotSo101Backend`, `JointMap`, encoder reads and finite differences | Verify real order/signs/offsets, limits, rates, quantization, timestamps and model-specific settings |
| TCP/pinch position | FK from sensed joints and modeled offsets | Real backend exposes encoder-based FK TCP | Calibrate real link/TCP/gripper offsets; external reference validation, not encoder-only self-consistency |
| Motor load | Not a calibrated physical contact model | `JointBus.read_status()` reads `Present_Load`, normalizes abs value /1000 | Identify units/behavior experimentally; it is not calibrated N or Nm and sign is discarded |
| Collision/path safety | MuJoCo geometry, table clearance, sampled segments | `SafetyMonitor`, path preflight and sag allowance | Validate physical geometry/clearance/stop behavior; model checks are not collision certification |

Existing motor status also reports temperature/voltage, and settings can be read
back. This does not make an untested load threshold a force sensor. No new
physical grasp/support/retention detector is implemented. The arm stiffness map
has five joints with two assumed values; gripper dynamics and contact friction
remain uncalibrated assumptions. Calibration gains/torque limits are unchanged.

**Hardware execution is consequential:** `LeRobotSo101Backend.reset()` enables
torque/ramps to home; `close()` can ramp to rest and cut torque. They are not
passive inspection methods. Abort cleanup can retain torque if the rest ramp
fails. The camera command never calls them. Existing `TerminalKeys` hardware
input requires POSIX (Linux/devcontainer), although camera preview can run on
Windows. Optional LeRobot is not installed by the vision extra; use the hardware
teammate's tested version and record it rather than installing latest blindly.

## Physical deployment milestones and stopping rules

These are proposed engineering gates, not physical acceptance already achieved.
Agree on the actual camera, gripper, clearance and stopping criteria with the
hardware owner before motion. Keep failed/stopped trials in the record.

| Milestone | Prerequisites and tasks | Acceptance evidence | Stop instead of proceeding when |
|---|---|---|---|
| 1. Camera acquisition | Connect/index camera; fix resolution/focus; inspect top and table tags, without a robot connection | Bounded capture run with valid frames, correct actual dimensions and reliable visible IDs; record host delivery/latency observations | Device/read failures, blur/glare, occlusion, unstable settings or stale frames |
| 2. Calibration/survey | Verify board print/layout; capture diverse views; calibrate K/distortion; survey B/anchors/table/tag sizes | Calibration file, measured setup, reprojection/coverage review and independent checks | Unknown board scale/IDs, poor coverage, large residuals, missing/guessed transforms or nonlevel table assumption |
| 3. Stationary localization | Use camera-only planar command; independently measure many cube/destination locations/yaws | Initial target: >=95% observed localization on >=40 fresh attempts, mean XY <=2 mm, p95 <=3 mm, mean yaw <=2 deg; missing-tag rejection; physical measurement uncertainty documented | Missing essentials, anchor disagreement, large bias/error, uncertainty too large to assess targets; NO robot motion yet |
| 4. Expand camera-facing area | Map actual FOV/reach, tag pixel size, observation-pose occlusion, path clearance/sag; grow in stages | Coverage map, independent localization results across enlarged region, planned path checks and visible anchors | Unseen/poorly resolved regions, unsupported reach/orientation, unsafe paths; do not permanently change baseline sampling |
| 5. Vision reaching | Physical localization accepted; real joint mapping/limits/stop controls reviewed; guarded adapter implemented | Slow fixed safe-hover reaches first, then multiple locations; independent TCP/target errors, no unexpected contact | Wrong joint direction, sag/clearance error, stale poses, communication/temperature/voltage/load/timing aborts |
| 6. Grasp/lift | Calibrate gripper and implement validated physical grasp/retention feedback | Controlled low-risk grasp/hold/lift trials with independent cube retention evidence and tested aborts | Ambiguous grip, slip/drop, unexpected contact, excessive closure or missing guard signals |
| 7. Complete pick/place | All prior gates, physical support/release guards and safe retreat path | Fixed then randomized nearby moves, persistent supported placement and final camera verification; report all attempts | Support uncertain, cube hidden at verification, grasp lost, unsafe lower/return path or failed release |
| 8. Quantitative sim2real | Time-aligned physical logs/configuration and matched sim setups | Localization, joint tracking/sag, independent TCP, grasp and placement error tables; first transfer gap identified | Missing provenance/ground truth, inconsistent conditions or selection bias; no automatic RL retraining |

The expanded region is a central next milestone, not permission for arbitrary
long transfers now. Start from verified observation/home and nearby transfers,
then validate wider areas and longer routes separately. Measure errors before
choosing model/control/calibration changes or a new learning objective.

Use supervision, actual platform emergency-stop/disconnect procedures and a
clear workspace for robot milestones. A camera-window Q key only closes that
window. Software hardware abort may ramp or hold torque; review the platform's
behavior, support the arm when appropriate and avoid unreviewed power/torque
changes with a load. Never bypass a guard or substitute a true simulated pose
to turn a failed physical/localization trial into success.

## Troubleshooting

| Symptom | Inspect/action |
|---|---|
| No camera / wrong index | Rerun bounded discovery; check USB cable/port, OS privacy, competing apps; try another backend/index |
| Requested resolution/FPS ignored | Use actual frame dimensions and host delivery readout; consult device controls; recalibrate at the chosen actual resolution |
| No AprilTag detection | Confirm exact 36h11 patterns/white borders, focus, contrast, pixel coverage and no board/arm obstruction |
| Metric distances consistently scaled | Measure black-square dimensions, print scaling, calibrated resolution and camera/lens identity |
| Calibration looks good but positions wrong | Check B origin, units (meters), matrix direction, axes/signs, table height, cube/tag offsets and independent survey |
| Anchor disagreement | Check IDs, physical movement, measured sizes/orientations/center locations, glare and planar ambiguity; do not average away conflicts |
| Cube tag seen but estimate rejected | Read explicit missing/shape/pose reason; ensure cube is flat/stationary and the plane/square size is measured |
| Gripper hides tags | Use an independently checked observation pose for initial/post-retreat captures; temporary in-motion loss is expected, not a reason for truth fallback |
| Duplicate IDs / false task tags | Remove the ChArUco board and unrelated printed tags from the scene; calibration IDs overlap task IDs |
| Invalid calibration/setup file | Follow the named missing field; template nulls/status must not be bypassed; use the real intrinsic file at its exact resolution |
| GUI/display errors | Use a desktop session, or bounded `--headless --frames N`; avoid installing conflicting OpenCV distributions |
| Validation source-hash mismatch | Re-run independent simulation validation for changed code/settings, not a manual edit of the saved gate |

## Starter prompt for the teammate's Codex

```text
Continue the SO-101 physical vision work on feature/simulated-apriltag-perception
(or main if its PR has been merged). Read AGENTS.md, the perception PR description,
docs/physical_vision_handoff.md, docs/stationary_vision.md, and the linked findings.
Inspect Git status, current code, dependency files and hardware interfaces first;
preserve local changes and the validated simulation/controller/dynamics baseline.

Identify which of the eight physical milestones is next from evidence, not from
the existence of code. Physical USB capture, calibration, localization and full
vision manipulation were not validated in the original development session.
Begin with the camera-only USB command; it must not connect to or move the robot.
Ask me for the actual camera model/settings, printed board/IDs/sizes, robot OS and
LeRobot version, measured anchors/table/cube geometry, and current hardware state
when needed. Do not invent or copy simulated measurements into physical config.

Give exact terminal commands and proceed incrementally. Verify frames and tag
detections, then intrinsics/survey, then independent stationary robot-frame
localization. Log failures and validate each milestone before advancing. Map and
expand the actual camera-facing reachable region after physical localization;
the present narrow simulation region is temporary.

Do not command physical robot motion, call hardware reset/close, enable torque,
change gains/torque limits, or start a policy until calibration, joint mapping,
safety/stop behavior and that milestone's prerequisites have been reviewed and
I explicitly authorize the physical motion. Existing sim contact/velocity guards
still need validated physical replacements before grasping/release. Motor load
is not calibrated force/torque. Keep camera read-only tools separate from control.
Do not weaken guards, use hidden simulation truth as a fallback, overwrite
checkpoints/results, or start RL training as a substitute for physical evidence.
```
