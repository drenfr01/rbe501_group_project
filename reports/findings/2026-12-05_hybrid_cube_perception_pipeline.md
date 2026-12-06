# Perception Sim2Real Findings: Modular Hybrid Cube Perception Pipeline

Date: 2026-12-05
Branch: `duncan/real-pick-place-rl`

## 1. Problem: Small-Tag Optical Dropout on Physical Trials
Across 38 recorded physical pick-and-place trials in `data/pick_place_trials/`, **14 trials aborted with `Missing cube top tag`** (12 at Photo 1, 2 at Photo 2), while the three `70 mm` desk AprilTags (`ID 0`, `ID 6`, `ID 7`) remained reliable for camera registration and destination localization.

Root cause observed in stationary overhead-oblique Logitech C920s frames (`1920x1080`):
- The `20 mm` black-square `36h11` tag (`25 mm` total sticker, `ID 1`) sits flush on top of the `25.4 mm` blue cube with a narrow white quiet zone.
- At oblique viewing angles, near `45°` cube yaw, or under the parked robot arm's soft shadow, OpenCV's adaptive thresholding merges the thin white quiet zone with the cube edge/shadow, producing zero Tag `1` hits even after `TagDetector`'s 2x upscaled subpixel fallback pass.
- Because perception only runs while the arm is parked (Photo 1 and Photo 2), downstream trajectory planning, safety shields, and the residual RL policy are unaffected.

## 2. Modular Architecture (`CubeLocalizer` Protocol)
Cube localization was decoupled from desk registration (`ID 0`, `ID 6`, `ID 7`) behind a single `@runtime_checkable` `CubeLocalizer` protocol (`src/rbe_501_so101/perception/cube_localizer.py`):
- **`AprilTagCubeLocalizer`:** Wraps calibrated planar ray-plane localization (`plane_tag()`) for Tag `1`, returning `None` cleanly on miss or shape-residual rejection.
- **`BlueCubeLocalizer` (`src/rbe_501_so101/perception/cube_cv.py`):** 3D visible-face silhouette fitter resting on `table_z_base_m`:
  1. Projects the reachable desk polar sector centered on `shoulder_pan` (`SIM_PAN_AXIS_XY - robot_mount_pos_m[:2]`, `+38.835 mm` in `+X`) swept across both `table_z_base_m` and `table_z_base_m + cube_side_m` so outer-reach cubes (`x_base ≈ 0.334 m`) are never clipped.
  2. Segments the blue cube in HSV inside the workspace mask and renders the largest `cv2.RETR_EXTERNAL` contour with `cv2.FILLED` (healing dark interior Sharpie markings like `"15"` while preserving the concave top-tag V-notch).
  3. Initializes `(x, y)` by intersecting the undistorted mask centroid ray with `z = table_z + 0.45 * cube_side` and shifting `0.35 * cube_side` away from the camera to cancel front-face centroid bias.
  4. Runs a 3-stage coarse (`4 mm / 5°`) → fine (`1 mm / 1°`) → polish (`0.25 mm / 0.25°`) IoU search over `(x, y, yaw mod 90°)` using per-face perspective visibility culling and returns the 3D cube **center** (`z = table_z_base_m + cube_side_m / 2`), rejecting any fit below `min_iou = 0.70`.
- **`FallbackCubeLocalizer` & Factory:** Defaults to `CubeDetectorMode.HYBRID` (`apriltag_planar` → `cv_cube_3d`), with `--cube-detector {hybrid,cv_only,apriltag_only}` exposed in `scripts/sim2real/collect/run_physical_pick_place.py`.
- **Pure-Source Burst Aggregation (`StationarySceneCapturer`):** Mixed AprilTag/CV bursts select one pure source (preferring `apriltag_planar` when `>= ceil(num_frames / 2)` frames succeed) so differently-biased sensors are never blended across the `1.5 mm` spread gate. Destination yaw always uses full `360°` averaging; cube yaw uses `mod 90°` circular averaging only when `cube_yaw_mod90=True`.
- **Fail-Safe Telemetry & Diagnostics:** `UsbEstimateSource` skips Tag `1` in `cv_only` mode (avoiding redundant 4K upscales) and wraps localization in `try / except / finally` so `latest_park_photo.jpg` is always saved (with a cyan 3D cube wireframe + green source/confidence banner on success, or red error banner on failure). `VisionSnapshotSummary` persists `cube_source` and `cube_confidence` into every `trial.json`.

## 3. Real-Photo Validation & Sim2Real Discoveries
Testing the pipeline against real historical stationary park photos (`configs/vision/physical_setup.json`, primary Anchor `0` registration on saved annotated JPEGs where Anchor `6` carried legacy green border strokes) uncovered two critical physical-perception findings:

### 3.1 Specular Glare Desaturation on Vertical Faces (`park_61d030e.jpg`, Light Cube)
- Overhead desk lighting created specular reflection on the right vertical face of the blue cube, washing its HSV saturation down to `S ≈ 56–65` (while preserving blue hue `H ≈ 106–108`).
- At the initial `hsv_lower = (95, 90, 60)` threshold, the glare-lit face was dropped, causing the 3D silhouette fitter to treat the cube as single-face-visible (`IoU = 0.8355`, `16.59°` yaw error vs. `trial.json`).
- Lowering the default saturation floor to `hsv_lower = (95, 50, 60)` recovered the full specular face while producing **zero** false background contours across all three historical desk photos (`contours >= 50 px`: exactly one cube contour per frame).

### 3.2 Quantitative Results on Historical Real Desk Photos (`hsv_lower = (95, 50, 60)`)
Relative `(cube - dest)` vectors cancel the constant primary-vs-joint anchor shift when comparing against the original joint-anchor `trial.json` AprilTag ground truth:

| Historical Capture | AprilTag ID 1 Status | CV 3D IoU | Runtime | Rel. XY Error vs. AprilTag | Mod-90° Yaw Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `park_5bda6ed.jpg` (Failed run, `MISSING: [1]`) | **Failed (`None`)** | `0.9408` | `93.3 ms` | N/A (recovered full pose) | N/A (visual corner lock) |
| `latest_park_photo.jpg` (Heavy cube, `"15"` Sharpie) | Detected (`trial.json`) | `0.9460` | `93.5 ms` | **`1.13 mm`** | **`1.34°`** |
| `park_61d030e.jpg` (Light cube, specular glare) | Detected (`trial.json`) | `0.9299` | `93.4 ms` | **`0.96 mm`** | **`3.59°`** (`0.84°` at `S=45`) |

- On the real failed run photo (`park_5bda6ed.jpg`), `apriltag_only` reproduced the failure (`Missing cube pose`) while writing an annotated failure JPEG; `hybrid` and `cv_only` both recovered `[245.32, 164.50, 17.61] mm` (`yaw = 43.00°`, `IoU = 0.9408`), passed 3-frame `StationarySceneCapturer` aggregation, and completed an end-to-end `PhysicalPickPlaceRunner` Rung A hover replay cleanly.

### 3.3 Implementation Caveat Caught by TDD
- Passing two overlapping polygons (`bot_px`, `top_px`) in a single `cv2.fillPoly(mask, [bot_px, top_px], 255)` call invokes OpenCV's even-odd (XOR) fill rule, zeroing out the entire overlapping workspace interior. Filling them in separate `cv2.fillPoly` calls followed by perimeter side quads yields the true 3D swept projection union while preserving the concave robot-base cutout.

## 4. Live Hardware Evening Validation: Warm Tungsten Lighting & Silhouette Noise Floor
Running the first live Rung A check in `--cube-detector cv_only` mode under warm evening indoor tungsten lighting (`20261205_214540_rung_a_hover_cv_hover_check`) aborted during Photo 1 observation with `Cube yaw spread 17.94 deg exceeds 2.00 deg`, revealing three real-world sim2real perception effects that did not appear in daylight desk captures:

### 4.1 Warm Illuminant Shift & Perimeter-Erosion Yaw Bias
- **Chromaticity shift:** Compared to daylight captures (`workspace median CIE Lab b* = 138–139`), warm evening tungsten lighting shifted the entire scene `+15` units yellow (`Lab b* = 153–155`). Under warm light, the blue cube's raw blue channel dropped to `B ≈ 57/255` and its HSV hue shifted down into cyan-green (`H` 25th percentile `= 95`, 5th percentile `= 88`, `V ≈ 63–79`). The daylight threshold `hsv_lower = (95, 50, 60)` sliced right through the 25th percentile of the cube's hue, eroding ~25% of the blue pixels (`mask_area ≈ 3145–3446 px` vs. `4800 px` rendered 3D cube).
- **Yaw-shrinkage bias of unweighted IoU under perimeter erosion:** Because the projected area of a cube's visible vertical faces varies by ~20% with yaw (maximum near `45°` where two faces are equally visible, minimum near `0°/90°` where one face dominates), an eroded observed mask causes unweighted binary IoU to gain a spurious score boost by rotating the candidate cube away from `45°` to shrink its rendered area (`54° → 35°`, flattening the yaw peak and causing `17.94°` frame-to-frame jumps).

### 4.2 Integer-Rasterization Plateaus & Low-Light MJPG Chroma Noise
- Even after recovering the full cube mask, live 1080p MJPG frames under dim warm light exhibited `std ≈ 3.7` RGB levels (`p95 = 9` out of `B ≈ 57`) of chroma block noise along the dim cube rim (~240 XOR pixels per frame), while integer-rounded `cv2.fillConvexPoly` created ~1.5°–2° discrete IoU plateaus where hard `argmax` jumped discontinuously across stationary frames.

### 4.3 Fixes & Live Hardware Verification (5 Consecutive Bursts on `/dev/video0`)
1. **Workspace CIE Lab `b*` Chromaticity Normalization (`_normalize_workspace_white_balance`):** Before HSV thresholding, `segment_blue_cube_mask()` shifts CIE Lab `b*` so the median projected desk surface aligns with the daylight wood reference (`white_balance_ref_lab_b = 138.0`, clamped to `±40.0`), paired with `hsv_lower = (90, 55, 45), hsv_upper = (135, 255, 255)`. This removes warm tungsten (`-15 b*`) and cool LED shifts while leaving daylight (`delta_b ≈ -1`) virtually unchanged.
2. **Anti-Aliased Subpixel Soft-Polish (`_polish_stage_soft`):** Widened Stage 2 yaw search to `±8°` (`fine_yaw_radius_deg = 8.0`) and replaced Stage 3 integer binary `argmax` with `cv2.LINE_AA` + `shift=4` (1/16-px subpixel) soft IoU against a Gaussian-smoothed observed mask, taking the softmax-weighted mod-90° circular centroid across top-band candidates (`band = 0.003`, `temp = 0.001`).
3. **Sensor-Specific Yaw Spread Gate (`StationaryCaptureConfig.max_cv_yaw_spread_rad = 5.0°`):** Keeps the strict `2.0°` yaw spread gate unchanged for subpixel AprilTag PnP (`~0.14°` live spread) and `1.50 mm` XY spread strict for all detectors, while setting `5.0°` specifically for mod-90° CV silhouette bursts (well within the parallel-jaw gripper's `±12°` mechanical self-alignment tolerance, while still rejecting real motion/glare).

Live verification on `/dev/video0` under the exact same warm evening tungsten lighting (comparing 5 consecutive 5-frame `cv_only` bursts against a live `hybrid` AprilTag ID 1 ground-truth burst at `[199.42, 73.35] mm`, `yaw = 53.85°`):

| Live Burst (`cv_only`, Tag 1 disabled) | Status | Soft IoU | XY Error vs. AprilTag | Mod-90° Yaw Error | 5-Frame XY Spread | 5-Frame Yaw Spread |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Burst 0 | **PASS** | `0.886` | `0.53 mm` | `1.68°` | `0.29 mm` | `3.03°` |
| Burst 1 | **PASS** | `0.885` | `0.28 mm` | `2.56°` | `0.53 mm` | `2.17°` |
| Burst 2 | **PASS** | `0.882` | `0.52 mm` | `2.33°` | `0.36 mm` | `1.75°` |
| Burst 3 | **PASS** | `0.881` | `0.47 mm` | `2.70°` | `0.40 mm` | `1.24°` |
| Burst 4 | **PASS** | `0.883` | `0.60 mm` | `2.21°` | `0.18 mm` | `2.88°` |

All 5/5 live evening bursts passed with **`0.28–0.60 mm` XY accuracy**, **`1.68°–2.70°` yaw accuracy**, and **`0.18–0.53 mm` XY spread**, while historical daylight photos retained `0.897–0.937` IoU (`0.2°` yaw error on the `"15"` heavy cube).

