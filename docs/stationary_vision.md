# Stationary top-tag localization and vision-controlled scripted pilot

Use this opt-in experiment for a cube resting flat before motion. Keep the
original [multi-face/3D implementation](vision.md) for comparisons and future
tracking. No baseline home pose, task workspace, MJCF, gains, RL preset or
checkpoint was changed.

## Current recommended setup

- One cube tag: **ID 1**, 20 mm black square, 36h11, 25 mm total white-bordered
  sticker, on a 25 mm cube. `SceneConfig.top_tag_only=True` disables side tags;
  false preserves the prior multi-face geometry. ID 10 stays disabled.
- Existing anchors **0 and 6**, 50 mm black squares, retain their surveyed
  locations. ID 7, also 50 mm, sits beside the destination with a configured
  marker-to-cube-center offset. No third anchor is added.
- Keep the original practical camera: **0.55 m above table, 0.40 m horizontal
  offset from look-at (0.02,0,0.475), 45-degree vertical FOV, 1920x1080**,
  nominal 30 FPS. This implies a 53.97-degree downward angle from horizontal.
  Alternative camera/FOV experiments did not justify changing the baseline.
- Observation joint angles in model order are **(-60,-45,60,20,0,45) degrees**.
  Measured simulated table clearance is about 18.7 mm. This is a simulation
  setup, not a validated physical joint prescription. Shoulder-pan sign was
  checked using kinematics/rendering; +60 degrees hid anchor A.
- Camera-facing perception region, in world polar coordinates around surveyed
  pan axis `(-0.1611647,0)`: radius **0.175-0.205 m**, bearing **-32 to -12
  degrees**. Fixed pickup is `(0.006595,-0.089200,0.4875)` and fixed destination
  `(0.021475,-0.052371,0.4875)`. Random nearby transfers rotate 10-12 degrees at
  the same radius, about 3.1-4.3 cm. Table bounds and original radial/azimuth
  constraints remain respected; this restriction is perception-only.

`WorkspaceConfig` exposes radius, bearing, fixed endpoints, small random-pickup
region and transfer angles. Four stages are `fixed`, `random_pickup`,
`random_both`, `expanded`. Expanded evaluation uses radius 0.16-0.215 m,
bearing -38 to -6 degrees, and 11-12-degree transfers to retain >=3 cm moves.
Do not interpret a reach-band check as proof that every transfer succeeds.

## Known-plane estimator

The level robot-base/table installation is configured, not read from hidden
simulator state. Default surveyed world-from-base translation is
`(-0.2,0,0.4775)`; table Z in that base frame is **-0.0025 m**.
The top-tag plane is table Z + 0.025 m; cube center Z is table Z + 0.0125 m.

For each detected corner, `undistortPoints` produces normalized coordinates
`(u,v)`. The ray in base coordinates is:

```text
r_B = B_R_C @ [u,v,1]
p_B = B_p_C + ((plane_z - B_p_C.z) / r_B.z) * r_B
```

Reject parallel/nonfinite/behind-camera intersections. Fit a proper 2D rotation
and translation between known square corners and reconstructed XY corners to
obtain yaw/center. Reject inconsistent square geometry. Subtract the configured
top-tag-to-center height, and apply the destination marker's configured offset
after similarly intersecting its corners with the table plane.

The small-tag PnP translation/orientation is not used for planar cube position.
Camera extrinsics still come from detected anchors and surveyed mounts. Primary
mode uses A; joint mode checks independent A/B pose consistency, then fits both
sets of image corners. Joint-mode benchmark rows require both anchors; missing
B is not silently counted as a successful two-anchor trial. The general estimator
retains the explicit configured single-anchor fallback for non-control uses.

**Height is imposed by the stationary-flat prior, not measured.** This does not
validate lifted/tilted tracking or detect all violations of the prior. Geometry
checks are necessary but cannot prove the cube is resting flat. Callers must
assert the stationary condition; `stationary_on_table=False` is rejected. Use
the preserved full-3D method for unrestricted tracking experiments.

## Reproduce the staged comparison

```powershell
uv sync --locked --extra vision --group dev

# B on the identical original 108-case suite (including lifted setups).
uv run --locked --extra vision python -m scripts.perception.evaluate --top-tag-only --out experiments/top_only_full_1

# A-F paired stationary ablations, camera candidates, independent held-out cases,
# negative image controls, configs, provenance and workspace plot.
uv run --locked --extra vision python -m scripts.perception.stationary_benchmark --fresh-seed 529000 --out experiments/stationary_compare_1

# Additional figures without overwriting or rerunning the evidence.
uv run --locked --extra vision python -m scripts.perception.review_plots --experiment experiments/stationary_compare_1 --out experiments/stationary_figures_1
```

A/B use the original six-position, three-yaw stationary grid at the baseline
mount: 18 scenes each. C-F use identical restricted samples: 16 fixed-location
yaws, 16 random pickups/fixed targets, 16 random endpoints. Sixteen expanded
scenes are reported separately. This is not a pooled comparison of identical
populations across A and C. The earlier original 108-case A and new 108-case B
cover three mounts/two heights and remain separate historical/full-suite
results. They are not stationary-plane control validation.

The original camera E is selected if it passes; otherwise development candidates
F1 (0.50/0.35 m, 45-degree FOV) and F2 (0.55/0.40 m, 40-degree FOV) are considered.
Selection uses only development scenes. Forty separate-seed randomized scenes
then evaluate the chosen setup. Erased cube, anchors and destination are tested
in actual rendered images. All previous experiment directories are preserved.

Current selected held-out result: **40/40**, mean XY **0.319 mm**, p95 XY
**0.379 mm**, mean yaw **0.053 degrees**. The preliminary criteria are unchanged:
>=95% localization, mean XY <=2 mm, p95 XY <=3 mm, mean yaw <=2 degrees,
essential-tag rejection and no truth fallback. These ideal-image simulation
results are not physical accuracy guarantees.

## View simplified versus original configurations

```powershell
# Original multi-face/3D scene.
uv run --locked --extra vision python -m scripts.perception.camera_demo --out experiments/view_original_1

# Top-only, observation pose, restricted region and stationary planar estimation.
uv run --locked --extra vision python -m scripts.perception.camera_demo --top-tag-only --restricted-workspace --observation-pose --localization planar --second-anchor --anchor-fit joint --out experiments/view_stationary_1

# Same simplified scene, but unconstrained 3D pose estimation for comparison.
uv run --locked --extra vision python -m scripts.perception.camera_demo --top-tag-only --restricted-workspace --observation-pose --localization 3d --second-anchor --out experiments/view_stationary_3d_1
```

The workspace outline is hidden by default, independently of the restricted
sampling flag. Add `--show-workspace` to draw it in cyan, explicitly labeled
as the workspace on the table plane. Its height uses configured table geometry;
there is no hardcoded cube half-height subtraction. The temporary region's
sampling boundaries are unchanged, and can be expanded after physical-camera
validation without changing this display toggle.

Detected tag boundaries remain green, and a yellow crosshair marks the
estimated physical cube center. IDs, edge pixel sizes, reprojection residuals,
coordinates and separate XY/Z validation errors use high-contrast text panels.
The normal MuJoCo viewer stays available alongside the camera window.
`--headless` saves an example without opening windows. The observation pose can
be configured via `--observation-deg`; changing it requires new clearance and
visibility validation. The green region outline uses estimated camera pose;
ground truth is used only in explicitly labeled validation text.

## Incremental control commands

The runner checks a passed held-out/negative-control gate, matching camera/
installation config and exact estimator-source hashes. Changing those inputs
requires revalidation. Output directories must be new.

```powershell
# 1. Fixed reaching above the cube (no descent/closure).
uv run --locked --extra vision python -m scripts.perception.vision_sequence --validation experiments/stationary_compare_1 --mode reach --stage fixed --out experiments/vision_reach_fixed_1

# 2. Multiple reaching positions.
uv run --locked --extra vision python -m scripts.perception.vision_sequence --validation experiments/stationary_compare_1 --mode reach --stage random_both --count 8 --out experiments/vision_reach_random_1

# 3. Fixed full sequence.
uv run --locked --extra vision python -m scripts.perception.vision_sequence --validation experiments/stationary_compare_1 --mode pick-place --stage fixed --out experiments/vision_place_fixed_1

# 4. Randomized full sequence after reviewing the prior stage.
uv run --locked --extra vision python -m scripts.perception.vision_sequence --validation experiments/stationary_compare_1 --mode pick-place --stage random_both --count 16 --seed 429000 --out experiments/vision_place_random_1
```

These commands do not train or load a neural policy. A trial starts in the
observation pose, captures the stationary scene and refuses motion if any of
IDs 0/6/1/7 is absent. It stores estimated cube/yaw/destination. A checked,
gravity-compensated open-hand transition returns to the original home posture
before starting the original timed acquisition; the cube/environment is not
reset. Rate, table-clearance and actual contact checks protect that transition.

The initial vision pose replaces the controller's object observation and yaw
callback. After simulated two-pad grasp contact, position is propagated using
sensed hand pose and the captured hand-to-object offset. It is not corrected
with hidden live cube coordinates. After supported release/retreat, a checked
return to observation precedes an independent new camera estimate. Temporary
in-motion tag occlusion is expected; it is not an initial detection failure.

The existing simulated contacts, object speed/velocity guards, geometry-based
clearance checks and joint sensing remain. A frozen/hand-propagated estimate
cannot measure actual slip displacement. True cube position is used externally
to evaluate final outcome, not to correct reaching or transport. The full-task
Gym observation still exposes simulated quaternion/velocity fields, but this
script uses zero residuals and does not feed them to an RL policy. This remains
**vision-based pose estimation with simulated contact feedback**, including
simulated velocity checks. It is not a fully hardware-ready perception system.

Current control evidence: fixed reach 1/1, randomized reach 8/8; fixed full task
1/1, randomized full task 16/16 including return and camera verification. Random
placement XY error is 2.95 mm mean / 4.56 mm maximum, larger than localization
error. That remaining difference includes control, grasp-offset and contact
effects; perception accuracy alone does not guarantee grasp/placement precision.

## Physical setup still needed

Measure camera intrinsics/distortion at final resolution/focus, mounting/base
survey, table plane, cube height, true tag sizes and tag-to-center offsets.
Confirm printed dictionary patterns and the ChArUco ID/convention layout. Test
blur, exposure, lighting/glare, tag visibility and latency with real images.
An incorrect table height creates lateral error in an oblique view; the plane
prior must be calibrated rather than taken from simulation. Two anchors provide
a useful cross-check, not immunity to survey/calibration errors. Gripper/contact
feedback and joint settings still require physical validation. Do not interpret
the observation-pose angles or the preliminary 2/3 mm targets as physical safety
or grasp-tolerance approval.

See the [experiment report](../reports/findings/2026-11-29_stationary_planar_localization.md)
for full A-F results, anchor diagnostics, limitations and file inventory.
