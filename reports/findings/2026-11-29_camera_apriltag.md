# Simulated camera and AprilTag milestone: pixels work, control gate fails

## Outcome

Implemented an optional fixed-camera scene, exact OpenCV 36h11 textures, RGB
frame interface, image-based detection/IPPE pose estimation, anchor-relative
cube/destination localization, viewer, independent accuracy sweep and physical
calibration preparation. **Rendered tags are detected; the current localization
coverage and depth accuracy do not justify connecting vision to robot motion.**

The requested sequencing is preserved: perception is evaluated before control.
No vision-reaching/pick-and-place adapter was enabled, no contact guard was
weakened, no RL policy was trained and no checkpoint was overwritten. Existing
ground-truth controller defaults and source MJCF are unchanged.

Development branch: `feature/simulated-apriltag-perception`, created from the
local validated integration checkout at `5092948`. This is not an update to the
already merged PR #9. Existing local CUDA dependency configuration and personal
viewer outputs were preserved.

## Camera and tag implementation

Provisional camera: 1920x1080, vertical FOV 45 degrees, 30 FPS target, no lens
distortion. Camera is 0.55 m above the tabletop and 0.40 m horizontally from
look-at `(0.02,0,0.475)` world meters, giving a 53.97-degree downward angle from
horizontal. World position is approximately `(0.14,-0.38158,1.025)`. CLI supports
position/look-at overrides, height, distance, FOV, resolution, rate and table
marker layout. These are placeholder installation values, not a physical camera
calibration or a promised 30 FPS throughput.

Exact `DICT_APRILTAG_36h11` pixels are generated programmatically, with black
border and an additional white module. IDs 1-5 are 20 mm black squares rigidly
mounted on the 25 mm cube; IDs 0/6/7 are 50 mm anchor/destination markers. ID 6
is optional, ID 7 is a proposed print addition, and gripper ID 10 remains
disabled because its physical mounting transform is unknown. Five cube-face
mounting transforms and coordinate equations are documented in
[docs/vision.md](../../docs/vision.md).

Visual stickers have zero mass and disabled collision masks. Regression tests
compare body mass/inertia, finger/cube friction, actuator gains, joint ranges,
coordinate counts and exact qpos after 100 physics steps with/without stickers.
The detector/localizer never reads simulated tag/cube poses. World truth enters
only scene setup and external error/overlay evaluation. Anchor survey geometry
is calibration input, not a detected camera pose.

## Accuracy experiment

Final evidence directory:
`experiments/2026-11-29_camera_accuracy_final/`.

- **108 distinct rendered setups:** 3 mounts x 3 X x 2 Y x 3 yaw x 2 heights.
- Camera height/distance pairs: 0.55/0.40, 0.45/0.50, 0.65/0.30 m.
- Cube X: -0.02/0.02/0.06 m; Y: -0.05/0.04 m; yaw: -30/0/+30 degrees.
- Cube center at table rest or 50 mm higher; these are scene placements, not
  claimed successful lifting trials.
- Nine routing/occlusion variants yield **972 records**. Face/anchor-only
  variants filter real detections; partial/complete occlusion overwrites image
  pixels and reruns the detector. The normal images include arm occlusions.
- JSON records, conditional summary statistics, a plot and example annotated
  images are retained. Failed estimates are not entered as zero-error samples.

| Final all-visible-routing metric | Result |
|---|---:|
| Accepted full-scene localization | **43/108 (39.81%)** |
| Mean / p95 / maximum cube Euclidean error | **5.385 / 8.314 / 9.526 mm** |
| Mean absolute X/Y/Z error | 0.736 / 3.097 / 4.178 mm |
| Maximum absolute X/Y/Z error | 2.020 / 6.939 / 7.809 mm |
| Mean / p95 / maximum yaw error | 0.112 / 0.365 / 0.763 degrees |
| Mean / maximum destination error | 0.681 / 0.713 mm |
| Mean / maximum tag reprojection residual | 0.050 / 0.414 px |
| Mean / maximum capture + detection time | 38.97 / 162.07 ms |

Cube/destination accuracy above is conditional on the 43 accepted scenes;
reprojection/timing aggregates describe detections across the normal routing
trials, not guaranteed end-to-end control throughput. The mean capture/detect
time alone is about 25.7 Hz, before all remaining control/display work.

Failures: 36 inconsistent cube-face estimates, 22 missing cube tags, 5 ambiguous
cube poses and 2 estimates outside the upright-cube assumption. Agreement is
checked rather than silently ignoring contradictory visible faces. Complete
cube-tag masking, missing-anchor routing and missing-cube routing all reject
108/108; no truth substitution occurs. Partial half-tag masks also reject all
108, so this is not evidence of useful partial-occlusion tolerance.

The earlier marker layout overlapped some cube evaluation positions, causing
destination occlusion. Moving ID 7 farther beside the landing area (marker-to-
target Y offset 100 mm instead of 60 mm) removes those destination failures in
the final sweep. Earlier runs remain under `camera_accuracy` and
`camera_accuracy_guarded`; their 33/108 result is not the final layout result.

An early side-only analysis exposed a roughly 137-degree yaw outlier despite a
small reprojection residual. The final pipeline exposes planar-candidate gaps,
rejects gaps below 0.05 px, and rejects cube tilt above 20 degrees for this
initial upright-cube task. Those safeguards do not solve the remaining depth
bias or justify arbitrary tilted-cube manipulation. See final JSON for guarded
top-only, side-only and anchor fallback rates/errors separately.

## Decision and milestone status

The development gate requires >=90% localization, <=3 mm position p95 and
<=3-degree yaw p95. **Rate and position fail; yaw passes.** These are engineering
criteria introduced after the first development sweep, not pre-registered
experimental hypotheses or agreed physical acceptance limits. A low
reprojection error cannot by itself certify metric depth accuracy.

| Requested milestone | Status |
|---|---|
| Optional fixed RGB camera and configurable placement | Implemented; headless rendering validated |
| Actual generated textures and rigid cube-face tags | Implemented; image detection and physics invariance tested |
| Shared frame contract and MuJoCo backend | Implemented |
| Physical USB backend | Prepared; no hardware opened/tested |
| Corner detection, pose candidates and anchor transforms | Implemented; accuracy/coverage gate fails |
| Top/side and A/B consistency/fallback | Implemented; failures explicit, robustness not established |
| Dual-window demo | Implemented; headless saved image visually inspected; interactive GUI not exercised |
| Quantitative image evaluation | Completed; failures retained |
| Vision-based reaching | **Deferred because independent perception gate fails** |
| Vision-based pick-and-place | **Deferred; no simulated-contact controller experiment claimed** |
| Privileged contact/pose audit | Documented; original contact guards untouched |
| Physical ChArUco calibration | Offline utility and preview prepared; physical board/measurements unverified |
| Physical setup configuration | Unmeasured template provided |

Existing full-task control still depends on live cube pose/velocity, pad
contacts, cube/table support, grasp retention, physical placement evaluation
and simulated geometry checks. Freezing an initial cube detection does not
replace those later transport signals. A future pose adapter retaining contact
guards must be described as **vision-based pose estimation with simulated
contact feedback**. It is not hardware-ready.

## Dependencies and validation

Added optional extra `vision` containing **opencv-python==4.11.0.86**, via
`uv add --optional vision` and `uv sync --extra vision --group dev`. Existing
CUDA Torch source settings were retained. Installation added OpenCV and rebuilt
the editable project; it did not upgrade other installed dependencies.

Verified Python 3.12.15, OpenCV 4.11.0, MuJoCo 3.14.0, NumPy 2.5.3,
PyTorch 2.14.1+cu130, CUDA 13.0 available, NVIDIA GeForce RTX 5070 detected.
The original local `pyproject.toml`/`uv.lock` CUDA edits remain alongside the new
optional dependency edits; they should not be mistaken for newly introduced
Torch-source changes.

Initial TDD checks failed for absent perception modules and later for an absent
camera-convention helper, then passed after implementation. A source-inspection
test initially matched the word MuJoCo in a docstring; it was corrected to inspect
actual imports. The initial full regression run passed **480 tests, 1 skipped**;
the final run, including the additional camera-axis test, is recorded below.
**Final regression result: 481 passed, 1 skipped in 45.56 seconds.** This includes
24 new perception/calibration tests. A final `uv sync --locked --extra vision
--group dev` checked the installed environment without changing packages.
The skip is the existing optional real LeRobot configuration check. Pytest
plugin autoload and cache provider are disabled for the Windows cleanup issue
observed during prior merge validation.

## Files and reproduction commands

Created `src/rbe_501_so101/perception/{camera,geometry,detection,localization,
scene,session,visualization,calibration,usb_camera}.py`; updated only the existing
perception package docstring. Added `scripts/perception/{common,camera_demo,
evaluate,calibrate_camera}.py` and its package initializer, four
`tests/test_perception*.py` modules, `configs/vision/physical_setup.template.json`,
`docs/vision.md` and this finding. Dependency changes are in `pyproject.toml` and
`uv.lock`. There are no source MJCF, controller, training preset or checkpoint
changes. Experiment outputs are local artifacts, not a claim of publication or
a GitHub upload.

```powershell
# Interactive camera window plus normal MuJoCo viewer; use a fresh output path.
uv run --locked --extra vision python -m scripts.perception.camera_demo --second-anchor --out experiments/camera_review_1

# Independent perception sweep, with JSON, plot and example images.
uv run --locked --extra vision python -m scripts.perception.evaluate --out experiments/camera_review_accuracy_1

# Preview only: verify against the actual printed board before calibration.
uv run --locked --extra vision python -m scripts.perception.calibrate_camera --preview experiments/charuco_review_1.png
```

Ground-truth scripted/SAC replay commands remain in `docs/pick_place.md` and
require matching saved artifacts. A vision-mode reaching/manipulation command
is deliberately not provided because the independent gate failed.

## Next investigation and physical information needed

1. Isolate the small-tag depth bias using projected corner residuals, texture
   sampling and detector refinement comparisons. Preserve raw rendered frames;
   do not compensate using per-scene ground truth or relax consistency limits.
2. Improve visible-tag coverage with a suitable initial arm pose and mount/layout
   sweep. Verify anchor B and cube faces across the intended manipulation region.
3. Evaluate a well-defined multi-tag joint pose fit and ambiguity checks on fresh
   image cases. Report failures and per-face agreement, not only accepted means.
4. Once the independent gate passes on fresh cases, connect initial measured
   poses to reaching, then test full manipulation with remaining privileged
   signals explicitly identified.
5. Obtain camera model/resolution/focus settings, measured mounting geometry,
   printed tag dimensions, actual cube size and surveyed robot-to-anchor poses.
   Compare the supplied physical tag sheet/ChArUco layout with generated previews
   before using the offline calibration utility. ID 7 needs its own print.

No camera was purchased/recommended, no physical calibration was fabricated,
no hardware was operated and no training was launched.
