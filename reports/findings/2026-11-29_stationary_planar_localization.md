# Stationary AprilTag simplification: paired ablations and initial vision control

## Result and scope

**The stationary known-plane pipeline meets the requested preliminary criteria
on a fresh set: 40/40 localizations, 0.319 mm mean XY error, 0.379 mm p95 XY,
0.053-degree mean yaw.** It also rejects images with essential tags erased.
Initial vision-controlled scripted reaching and complete pick/place are now
implemented as opt-in experiments, with simulated contact/velocity guards.

The largest algorithm improvement is removing small-tag depth as an unknown,
not moving the camera or adding anchors. Narrowing the workspace changes the
population and is reported separately. All results are ideal rendered-image
simulation; the stationary plane imposes cube height and does not validate
physical accuracy, lifted tracking or hardware safety.

Work remains on `feature/simulated-apriltag-perception`. No RL training,
checkpoint replacement, source MJCF edit, gain retuning or baseline task/home/
workspace change was performed. Prior camera experiments and findings are
preserved, including the earlier failed full-3D gate. The existing local CUDA
configuration is retained; no dependencies were added in this improvement step.

## Controlled comparisons

First reran the existing **108-case suite** with physical side stickers disabled:

| Original full suite | Accepted | Mean / p95 / max Euclidean error |
|---|---:|---:|
| A: original multi-face implementation, archived final layout | 43/108 (39.8%) | 5.385 / 8.314 / 9.526 mm |
| B: top tag only, otherwise matching suite | 77/108 (71.3%) | 7.081 / 11.089 / 13.848 mm |

The 108-case suite includes three mounts and both resting and 50 mm lifted
heights; it is not planar-mode validation. B removes cross-face conflicts,
but it retains small-tag depth bias. Its higher conditional mean is not proof
that removing side tags worsens the estimator: the accepted population changes.
Remaining B failures are 31 missing top-tag detections. Evidence:
`experiments/2026-11-29_top_only_full_suite/`; original A evidence remains in
`experiments/2026-11-29_camera_accuracy_final/`.

Then ran paired **stationary A-F ablations** at the baseline camera. A/B use
the original six-location/three-yaw grid (18 scenes each), not an exhaustive
reachable-workspace test. C-F use the same 48 restricted scenes: 16 fixed
pickup/destination locations with varied yaw, 16 random pickups/fixed
destinations, and 16 randomized endpoint pairs. An additional 16 expanded
scenes per C-F configuration are reported separately in JSON.

The table below uses primary anchor A throughout so that adding another anchor
does not confound A-F. Error metrics are conditional on accepted estimates.

| Configuration | Accepted | Mean / median / p95 / max XYZ error (mm) | Mean / p95 XY (mm) | Mean yaw (deg) |
|---|---:|---|---:|---:|
| A multi-face, original stationary grid | 10/18 | 6.766 / 6.425 / 8.786 / 9.526 | 4.484 / 6.235 | 0.101 |
| B top-only, same grid | 18/18 | 7.136 / 6.898 / 9.203 / 9.526 | 4.781 / 6.526 | 0.110 |
| C top-only, restricted scenes | 47/48 | 5.513 / 5.280 / 7.496 / 11.795 | 3.070 / 4.264 | 0.088 |
| D C + observation pose | 47/48 | 5.513 / 5.280 / 7.496 / 11.795 | 3.070 / 4.264 | 0.088 |
| E D + known plane | **48/48** | 0.598 / 0.593 / 0.676 / 0.711 | **0.598 / 0.676** | 0.090 |
| F1 E + 0.50/0.35 m camera | 48/48 | 0.550 / 0.545 / 0.633 / 0.654 | 0.550 / 0.633 | 0.073 |
| F2 E + 40-degree FOV | 48/48 | 0.518 / 0.513 / 0.584 / 0.619 | 0.518 / 0.584 | 0.093 |

Do not compare A and C as if they were the same population. On the common
accepted A/B stationary scenes, both already use the top tag as their primary
measurement; removing side tags changes rejection rather than the top-tag pose
calculation. C improves coverage/pixel footprint through scene selection, not a
new algorithm. D does not improve primary-anchor cube results in this region;
it clears anchor B, which is not detected in the home-pose C images. The sole
C/D rejection is the full-3D cube ambiguity check at seed 129017. E uses a
different, constrained measurement model with square-geometry/ray checks; it
does not disable the original 3D checks or lower the acceptance targets.

Mean tag edge size grows from about 35.4 pixels on the original stationary
grid to 39.1 pixels in the restricted region; F1/F2 give 44.4/44.5 pixels. Those
modest pixel increases are not the main improvement. Retain the original
0.55/0.40 m, 45-degree-FOV, 1920x1080 camera because E already passes. All mounts
remain provisional pending physical camera measurements.

Final ablation evidence: `experiments/2026-11-29_stationary_final/` contains
712 paired anchor/method records from 356 rendered setups, plus 80 held-out
anchor records from 40 fresh setups. `protocol.json`, per-stage configs,
`episodes.json`, summaries, annotated examples, negative controls and source
hashes are retained. Review figures are saved separately under
`experiments/2026-11-29_stationary_figures/`, preserving the original evidence.
The combined workspace/occlusion review figure is in
`experiments/2026-11-29_stationary_review_figures/`; these figures were visually
inspected. The interactive GUI itself was not exercised during this headless run.
The earlier development run `stationary_ablation` is retained as well.

## Workspace and observation pose

Actual geometry was checked rather than assuming joint signs or camera-facing
world axes. The camera is world `(0.14,-0.38158,1.025)` looking toward
`(0.02,0,0.475)`. The region is on its negative-Y side of the robot:

- Pan-axis world XY `(-0.1611647,0)`, radius 0.175-0.205 m, bearing -32 to
  -12 degrees. Both endpoints lie in this region and the baseline reach band.
- Fixed pickup `(0.006595,-0.089200,0.4875)`, destination
  `(0.021475,-0.052371,0.4875)`. Random endpoint transfers rotate 10-12 degrees
  at constant radius, about 3.1-4.3 cm; the fixed transfer is about 3.97 cm.
- Expanded-only evaluation: radius 0.16-0.215 m, bearing -38 to -6 degrees,
  transfer 11-12 degrees. E/F localize 16/16 there with either anchor strategy;
  full manipulation is not claimed throughout that expanded region.
- Observation joints `(-60,-45,60,20,0,45)` degrees, clearance 18.700 mm.
  A first +60-degree-pan candidate hid anchor A and was rejected. The selected
  -60-degree pose points the hand toward +world Y, away from the camera-facing
  region and clears both surveyed anchors.

`workspace.png` shows table bounds, robot mount, camera/view direction, the
original reach band, restricted region, samples and anchor positions. The
separate `potential_occlusion.png` projects conservative home-arm geom bounds
onto the table; it is a possible-view-occlusion envelope, not measured collision
or occlusion certification. Static observation clearance does not validate a
physical transition; the control pilot separately checks its transitions.

## Known-plane method and anchor diagnostics

Camera extrinsics are computed from detections of known surveyed anchors.
Configured table/base geometry, cube height and tag mounts are the only priors.
No live camera transform, cube position or table height is read from simulation
to produce an estimate. `VisionSession` now uses an explicit mounting survey
rather than reading the root-body pose for its calibration input.

Undistorted corner rays intersect the known top plane (table +25 mm) and
tabletop plane. An in-plane proper rigid square fit supplies center/yaw. Cube
center is top center minus 12.5 mm; destination applies the marker's known
offset. Reject nonfinite/parallel/behind-camera rays, missing/stale/duplicate
measurements, inconsistent square geometry and incompatible anchors. Optional
joint fitting uses only the two anchors' known corner coordinates and measured
image corners. No third marker or true-camera-pose shortcut is used.

Full 3D IPPE pose estimation remains available, including multi-face mode.
Planar mode is only for stationary cubes resting flat. It cannot establish that
the prior is true from one image; a lifted/tilted object can violate the prior
without every geometry check detecting it. The caller must know the initial/
final scene is stationary/on-table. Z error is approximately zero during the
stationary setup because Z is imposed, **not because depth is perfectly sensed**.

At the baseline mount/observation pose, anchor A's individual camera error is
3.382 mm translation / 0.0311 degrees rotation; B's is 5.770 mm / 0.0701 degrees.
Their independent pose disagreement is 3.358 mm / 0.0458 degrees, within the
unchanged consistency guard. Reprojection residuals are about 0.0428 px for A
and 0.00925 px for B. The joint corner fit has 4.261 mm translation /
0.3656-degree camera rotation error: **it does not improve true camera-pose
accuracy in this experiment**, despite improving planar target XY locally.
Low reprojection error is not a guarantee of accurate extrinsics.

On the same 48 restricted development scenes, planar A-only mean/p95 XY is
0.598/0.676 mm versus joint A+B 0.327/0.359 mm. Both pass. The secondary anchor
provides a measured local improvement and a consistency cross-check in these
ideal images, but does not justify adding more anchors or predict physical
accuracy. Joint full-3D cube XY is worse than A-only on D (4.201 vs 3.070 mm
mean), confirming that anchors alone do not fix small-tag depth estimation.

All per-trial signed XYZ bias, XYZ/XY distributions, yaw, camera error,
reprojection residuals, tag edge pixels, processing time and failure details are
stored in the final JSON. Visibility diagnostics use true projections and
segmentation **only after estimation**, to classify visibility/FOV/robot
occlusion separately from decoding and pose rejection. They never authorize a
control estimate. The original benchmark includes genuine arm occlusions;
negative controls explicitly erase image pixels.

## Fresh validation and preliminary criteria

Selection was frozen on development data before sampling final held-out seeds
**529000-529039**. The selected configuration is E with two-anchor fitting;
the original camera is preferred whenever it passes. F1's slightly smaller
development mean (0.304 vs 0.327 mm) did not justify a different mount.

| Fresh selected result | Value / criterion |
|---|---|
| Scene localization | **40/40 (100%)**, target >=95% |
| Top/A/B/destination detection | **40/40 each** |
| Mean / median / p95 / max XY | **0.319 / 0.317 / 0.379 / 0.390 mm**, targets mean <=2, p95 <=3 |
| Mean / median / p95 / max yaw | **0.053 / 0.035 / 0.136 / 0.151 degrees**, target mean <=2 |
| Signed X/Y/Z bias | +0.314 / -0.049 / approximately 0 mm (Z imposed) |
| Mean / p95 destination XY | 0.319 / 0.371 mm |
| Mean / p95 capture+detect+estimate | 37.76 / 39.09 ms; not sustained 30 FPS |
| Missing cube / all anchors / destination | Correctly rejected in all three rendered-image erasure controls |
| Truth fallback | None; poison-position unit test confirms the control feedback ignores true cube coordinates |

The same fresh scenes with A-only also pass: 0.599 mm mean XY / 0.673 mm p95.
Repeated anchor-camera errors across static scenes are systematic values, not
independent samples of physical calibration noise. Forty ideal simulated
successes meet the empirical engineering target; they do not certify a 95%
population success probability or a physical grasp tolerance.

## Incremental control results

After independent perception passed, performed these stages in order:

| Stage | Final validated run | Result |
|---|---|---:|
| Fixed above-cube reaching | `vision_final_reach_fixed` | **1/1** |
| Randomized above-cube reaching | `vision_final_reach_random` | **8/8** |
| Fixed scripted pick/place + observation return + camera check | `vision_final_pick_fixed` | **1/1** |
| Randomized scripted pick/place + observation return + camera check | `vision_final_pick_random` | **16/16** |

Those directories have prefix `experiments/2026-11-29_`. Earlier prototype
control runs are retained separately and not pooled as independent repeats.
Random reaching error to the estimated above-cube waypoint is 3.423 mm mean /
3.914 mm max, within the pilot's 5 mm approach check. This is actuator/control
tracking error as well as initial perception; it is not pure localization error.

Randomized placement true XY error is **2.950 mm mean / 4.559 mm maximum**;
final camera-versus-true cube error is **0.356 mm mean / 0.394 mm maximum**.
All 16 return to observation, are physically supported/ungrasped, pass camera
placement verification and report no robot/table contact steps or MuJoCo
warnings during the task. Open-hand setup/return transitions separately reject
robot/table or robot/cube contact and warnings. The fixed task's true final XY
error is 3.099 mm. This is a small new-workspace pilot, not evidence that it
outperforms the much larger ground-truth baseline evaluation.

### What the vision controller actually uses

It captures before motion, requires IDs 0/6/1/7, and stores initial measured
cube center/yaw/destination. It refuses setup if the validation gate, source
hashes or camera/installation settings do not match. A bounded checked
gravity-compensated open-hand transition returns to the original home posture
before starting the original timed acquisition; the cube is not reset.

The wrapper replaces object-position observations and the oracle yaw callback.
Before grasp, position is frozen. On two-pad contact it stores a hand-relative
offset and propagates that estimate using sensed robot kinematics. It never
corrects with hidden cube positions. After supported release and retreat, it
returns through checked motion to observation, captures a new image and checks
placement against the destination marker. Continuous visibility during motion
is neither required nor claimed.

Remaining privileged signals: two-pad grasp/contact state, cube/table support,
actual object velocity used by the original low-speed release/settling guards,
simulated geometry/clearance checks and calibrated simulation joint sensing.
The returned full-task observation still contains direct quaternion/velocity
fields, but no RL policy consumes them in this zero-residual scripted pilot.
True final cube position enters only independent outcome evaluation. A
hand-relative propagated estimate cannot measure slip displacement or free
object motion. Retained contact guards still stop on grasp loss.

Describe this as **vision-based pose estimation with simulated contact
feedback (including simulated velocity guards)**. It is not fully vision-based
manipulation or a hardware-ready deployment.

## Tests, changes and next work

Final regression: **497 passed, 1 skipped in 48.55 seconds**, with pytest plugin
autoload and cache provider disabled for the previously documented Windows
cleanup issue. The skip remains the optional real LeRobot configuration test.
New tests first failed for missing planar/control modules, then passed after
implementation. They cover ray-plane validity, synthetic cube/destination poses,
distorted/joint-anchor fitting, missing/conflicting measurements, sampling,
top-only physical invariance, and feedback rejection of poisoned hidden positions.

New modules: `perception/{anchors,planar,workspace,observation,vision_control}.py`.
Updated optional `scene`, `session`, `localization`, `visualization` and camera
demo/common code. Added `scripts/perception/{stationary_benchmark,vision_sequence,
review_plots}.py`, `tests/test_planar_perception.py`, `tests/test_vision_control.py`,
and expanded scene tests. Added `docs/stationary_vision.md`; updated current
vision/pick-place docs. Earlier findings and experiment outputs remain unchanged.
No dependency or CUDA-source changes were needed in this step.

Next physical requirements remain camera intrinsics/distortion at final settings,
surveyed anchor/base/table geometry, measured cube height/tag sizes/offsets,
verified printed dictionary/ChArUco layout, real exposure/latency/lighting tests,
and gripper/contact feedback. Table-height or mounting error can produce XY
bias in an oblique view. Validate the plane prior and observation/motion path
on actual hardware rather than copying joint angles or simulation tolerances.
Current localization margins are encouraging, but physical gripper calibration
and tracking error determine whether 2-3 mm perception targets are sufficient.

Commands and full workflow are in [docs/stationary_vision.md](../../docs/stationary_vision.md).
Do not retrain RL as a substitute for physical measurement or calibration.
