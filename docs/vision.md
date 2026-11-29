# Optional fixed-camera AprilTag perception

For USB discovery, physical calibration/survey, remaining hardware interfaces
and the next teammate/Codex milestones, read the
[self-contained physical vision handoff](physical_vision_handoff.md).

The camera renders real dictionary-generated tag textures and the detector
processes those RGB pixels. No detected pose is read from MuJoCo. The original
multi-face/full-3D localization gate failed. A separate **stationary top-tag,
known-plane mode now passes held-out validation and short vision-controlled
reaching/pick-and-place trials**. See [stationary perception](stationary_vision.md)
for the A-F comparison, current commands and remaining privileged signals.
The validated scripted/RL defaults are unchanged; no training was run.

## Install and run

From the repository root, retain your existing platform-specific Torch source:

```powershell
uv sync --locked --extra vision --group dev
uv run --locked --extra vision python -m scripts.perception.camera_demo --out experiments/camera_view_1
```

This opens the normal passive MuJoCo viewer and a separate annotated OpenCV
camera window. Press Q or Escape in the image window to stop. The scene stays
stationary: this is a visibility/localization demo, not a robot controller.
`--headless` saves `annotated.png` without opening either window. Outputs must
use a new directory, so previous runs are not overwritten.

Camera/scene options include:

```powershell
uv run --locked --extra vision python -m scripts.perception.camera_demo --second-anchor --height 0.55 --distance 0.40 --fovy 45 --resolution 1920 1080 --fps 30 --cube 0.02 -0.04 0.4875 --yaw-deg 30 --out experiments/camera_view_2
```

`--camera-position X Y Z` overrides derived placement, and `--look-at X Y Z`
sets the target. `--anchor-a X Y`, `--anchor-b X Y`, `--destination X Y` and
`--destination-offset X Y Z` configure the table layout. All these coordinates
are in **MuJoCo world meters**; they are not robot-base coordinates. Positive
world X is nominal robot-forward, -Y is robot-right and +Z is upward.

Provisional default: look at `(0.02, 0, 0.475)`, camera at approximately
`(0.14, -0.38158, 1.025)`, 0.55 m above the table and 0.40 m horizontally from
that target. Its downward angle is `atan2(0.55, 0.40) = 53.97 degrees` from
horizontal. Orientation is always derived from position/look-at. Vertical FOV
45 degrees, 1920x1080 RGB, zero distortion. Target capture rate is 30 FPS, not a
claim that rendering/detection sustain 30 FPS. The capture loop never advances
physics to manufacture a camera timestamp; stationary frames share simulation
time. USB frames instead use host receipt time, not verified exposure time.

## Architecture and conventions

```text
MujocoCamera / future UsbCamera
  -> CameraFrame(RGB, timestamp, resolution, K, distortion)
  -> OpenCV 36h11 corners + IPPE square pose candidates
  -> Localizer(surveyed anchor mounts, tag-to-cube mounts)
  -> accepted SceneEstimate or explicit LocalizationError
  -> future initial-pose controller adapter [BLOCKED]
```

`perception/__init__.py` has no runtime imports. Original environments never
import OpenCV, create a renderer or generate tags when vision is disabled.
`VisionSession` explicitly creates an independent decorated scene via
`ScenePreset`; source MJCF, gains, checkpoints and original factories are untouched.

`A_T_B` maps B coordinates into A, using homogeneous column vectors. Rotations
are proper right-handed matrices, angles are radians, translation is meters.
MuJoCo camera axes are +X right, +Y up, -Z forward. OpenCV camera axes are +X
right, +Y down, +Z forward; the conversion rotation is `diag(1,-1,-1)`.
The localizer does not use that simulated camera pose: it derives the camera
extrinsic from surveyed anchors and their image detections.

For a calibrated camera, OpenCV uses `fx, fy, cx, cy` and its distortion model.
For this symmetric MuJoCo camera, `fx=fy=height/(2*tan(fovy/2))`,
`cx=width/2`, `cy=height/2` in viewport-edge coordinates matching the selected
AprilTag line refinement. Do not reuse these ideal intrinsics for a USB camera.
RGB becomes grayscale with `COLOR_RGB2GRAY`; OpenCV image display/storage uses
explicit RGB-to-BGR conversion. Tag corners are TL, TR, BR, BL, with object
points `(-h,+h,0),(+h,+h,0),(+h,-h,0),(-h,-h,0)` for IPPE square.

With table anchor A, cube tag T and cube center O:

```text
B_T_C = B_T_A @ inverse(C_T_A)
B_T_O = B_T_C @ C_T_T @ inverse(O_T_T)
B_T_destination = B_T_C @ C_T_marker @ marker_T_destination
W_T_O = W_T_B @ B_T_O
```

Here B is the fixed `robot_mount` frame, not an actuated shoulder frame. In the
current model its world translation is `(-0.2, 0, 0.4775)`; hard-coding B=W
would produce a large error. The scene helper converts known installation
coordinates into B; the localizer takes only calibration and detections.

## Tags and mounting transforms

All tags use **`DICT_APRILTAG_36h11`**, generated with OpenCV. The marker black
square contains six payload modules plus a one-module black border on each
side. A further one-module white margin produces total sticker side
`1.25 * black_size`. A 20 mm black square therefore fits a 25 mm cube face.
The simulation uses massless, collision-disabled thin sticker boxes offset
10 micrometers from the face, not colliding cubes with modified materials.
Tests verify unchanged body inertia/mass, physical friction, gains and physics.

Tag local x points right across the printed image, y toward its top, z outward.
For cube half-side h=0.0125 m, the following table defines **columns of O_R_T**:

| ID | Location | Black size | O_p_T | Tag x in cube | Tag y in cube | Tag z in cube |
|---|---|---|---|---|---|---|
| 1 | +Z top | 20 mm | (0,0,h) | +X | +Y | +Z |
| 2 | +X side | 20 mm | (h,0,0) | +Y | +Z | +X |
| 3 | +Y side | 20 mm | (0,h,0) | -X | +Z | +Y |
| 4 | -X side | 20 mm | (-h,0,0) | -Y | +Z | -X |
| 5 | -Y side | 20 mm | (0,-h,0) | +X | +Z | -Y |
| 0 | Anchor A | 50 mm | surveyed table mount | +world X | +world Y | +world Z |
| 6 | Optional anchor B | 50 mm | surveyed table mount | +world X | +world Y | +world Z |
| 7 | Proposed destination | 50 mm | configurable | +world X | +world Y | +world Z |
| 10 | Optional gripper | 20 mm proposed | **unmeasured/disabled** | unmeasured | unmeasured | unmeasured |

Top tag is primary when visible; side tags are fallback. Every visible cube
tag is independently converted to a cube center and checked for agreement.
Configured anchor B can substitute for absent A; if both are visible their
camera poses must agree. Neither a missing anchor nor a missing cube/destination
is replaced by simulation truth.

Default destination center is `(0.04,-0.02,0.4875)` world meters. Marker ID 7
sits beside it at `(0.04,-0.12,0.475)`. The marker-to-center offset is therefore
`(0,0.100,0.0125)` in marker coordinates. ID 7 must be printed separately; it was
not in the stated original sheet. That PDF was not provided for pattern/layout
comparison, so physical correspondence is still unverified.

IPPE alternatives are ranked by positive depth and reprojection error. The
alternative reprojection gap is reported; cube gaps below 0.05 px are rejected.
The initial upright-cube task rejects estimated tilt above 20 degrees. These
checks reduce outliers but do not prove the remaining pose is correct. A low
reprojection residual alone does not establish accurate depth. Pose agreement
limits are 8 mm and 12 degrees; stale measurements beyond 150 ms, duplicates
and inconsistent mounts fail explicitly. No persistent last-good pose is reused.

## Independent evaluation and current gate

```powershell
uv run --locked --extra vision python -m scripts.perception.evaluate --out experiments/camera_accuracy_1
```

The sweep runs 108 rendered setups: 3 camera mounts, 3 X positions, 2 Y
positions, 3 yaw angles and 2 heights. It additionally evaluates top-only,
side-only, A-only/B-only and missing measurements by filtering image-derived
detections. Partial/complete occlusions actually overwrite cube-tag image
pixels and rerun detection; they are synthetic masks, not a simulated physical
occluder. Normal rendered scenes also include real arm occlusions.

Outputs: `episodes.json`, `summary.json`, `control_gate.json`, `accuracy.png`,
example annotated images and all scene parameters. Rates include failed
localizations. Pose-error statistics are conditional on accepted estimates;
missing estimates are never entered as zero error. The three mounts are
0.55/0.40, 0.45/0.50 and 0.65/0.30 m height/horizontal distance. The two heights
are resting and 50 mm lifted; no lifting policy is executed during this test.

The original full-3D sweep fails the engineering development gate of >=90% localization
and <=3 mm position p95 (yaw p95 <=3 degrees). These criteria were set after the
initial development sweep, not pre-registered for a paper or approved as hardware
limits. See the [findings](../reports/findings/2026-11-29_camera_apriltag.md).

The separately gated [stationary vision runner](stationary_vision.md) injects
initial cube/yaw/destination estimates without resetting them from truth. It
requires a matching successful held-out validation and all selected essential
tags before motion. The original unconstrained 3D method has not passed that
control gate. The unchanged ground-truth reference commands remain in
[pick_place.md](pick_place.md). Passing camera images to the old RL policy is
not supported.

## Remaining privileged information

| Signal | Current baseline source | Vision milestone status |
|---|---|---|
| Cube center and yaw | MuJoCo body pose / acquisition yaw callback | Stationary runner uses camera initial poses, then hand-relative propagation |
| Destination | Analytic sampled-source transfer or explicit target | Stationary runner overrides with initial camera marker estimate |
| Cube quaternion/velocity | Direct qpos/qvel in full-task observations | Not replaced; stationary initial detections do not supply ongoing velocities |
| Finger contacts / retained grasp | Two collision pads touching cube | Simulated; future sensor interface still needed |
| Table support / supported release | MuJoCo cube/table contacts plus height/speed | Simulated; guards preserved |
| Transport correction / tracking | Live physical cube pose and hand kinematics | Stationary runner substitutes hand-propagated initial pose; does not observe slip displacement |
| Slip/grasp-loss checks and success | Contacts, cube/hand pose, velocities | Still privileged; not physical validation |
| Collision/clearance prediction | MuJoCo geometry and kinematic scratch state | Simulation-based safety approximation remains |

For the opt-in stationary adapter, retaining those guards must be called
**vision-based pose estimation with simulated contact feedback**, not a
hardware-ready or fully vision-based controller. Contact and velocity guards
remain simulated; no physical contact replacement is
implemented in this milestone.

## Physical camera preparation

`Camera` is the shared protocol. `UsbCamera` accepts a measured `Calibration`
and returns RGB `CameraFrame` objects to the same detector. It opens hardware
only when explicitly instantiated and rejects resolution mismatch. Hardware
capture itself has **not been tested**. Its receipt timestamps do not measure
camera buffering/exposure latency; clocks need an explicit mapping to controller
time before checking age across systems.

Start from `configs/vision/physical_setup.template.json`; null/unmeasured values
are intentional and must not be used for control. Record camera/lens settings,
actual black-square sizes, cube dimensions, surveyed anchor transforms and
destination offset. Intrinsics and distortion come from physical calibration,
never from the simulated FOV.

The stated board is 7x5 squares, 25 mm squares, 18 mm markers, 36h11. Its actual
marker ID layout and OpenCV legacy convention are unverified. Generate a
**pixel preview, not a metrically scaled print file**, and compare with the board:

```powershell
uv run --locked --extra vision python -m scripts.perception.calibrate_camera --preview experiments/charuco_preview_1.png
```

Default proposed IDs are 0-16, current OpenCV convention. Use `--ids` with all
17 actual IDs and `--legacy` if appropriate. Confirm orientation, ID arrangement
and physical dimensions before calibration. The preview must not be assumed
identical merely because it detects as a ChArUco board.

When hardware is available, capture 20-30 sharp views at the final resolution
and fixed focus, covering image edges and varied distance/tilt. Avoid robot
motion during calibration. The offline utility requires at least 20 accepted
views with >=8 detected intersections, but human review of diversity is still
required:

```powershell
uv run --locked --extra vision python -m scripts.perception.calibrate_camera --images data/camera_calibration --camera-model YOUR_MODEL --confirm-board-match --out data/camera_calibration.json
```

It refuses output overwrite, records accepted files/board definition and reports
overall reprojection RMS. Independent held-out calibration views, exposure
latency measurement and surveyed robot-frame accuracy remain necessary.

References: [OpenCV marker detection](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html),
[OpenCV calibration/IPPE conventions](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html),
[MuJoCo scene/camera reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html).
