# Modular Hybrid Cube Perception Spec

> **Purpose:** Specify the decoupled `CubeLocalizer` perception seam and streamlined
> hybrid AprilTag + 3D blue-cube CV fallback for stationary SO-101 physical pick-and-place
> captures (Photo 1 and Photo 2), eliminating `Missing cube top tag` trial aborts while
> keeping the architecture clean and extensible for future CV/ML detectors.

---

## 1. Problem & Motivation

Our stationary physical perception pipeline uses a fixed overhead-oblique Logitech C920s
webcam (`1920×1080`) with four `DICT_APRILTAG_36h11` markers:
- **Three `70 mm` desk tags (`ID 0`, `ID 6`, `ID 7`)** for camera extrinsic registration (`base_from_camera`) and destination localization (`base_from_destination`).
- **One `20 mm` black-square cube top tag (`ID 1`, `25 mm` / ~1-inch total sticker)** taped to the top of the `25.4 mm` blue cube (`configs/vision/physical_setup.json`, `TagSheetConfig`).

While the three `70 mm` desk tags detect reliably on virtually every frame, Tag `ID 1`
frequently drops out in real trials — causing **14 of 36** recorded physical trials in
`data/pick_place_trials/` to abort with `Missing cube top tag` (12 at Photo 1, 2 at Photo 2).

### Root Cause
- At the oblique camera viewing angle, the `20 mm` `36h11` tag foreshortens tightly and sits flush against the blue cube edge with a narrow white quiet zone.
- When the cube sits rotated near `45°` or inside the parked robot arm's soft shadow, OpenCV's adaptive thresholding merges the thin white quiet zone with the cube edge/shadow, producing zero tag hits even after `TagDetector`'s 2× subpixel fallback pass.

Because perception runs **only while the arm is parked** (Photo 1 before planning, Photo 2
after retreat), this failure is isolated to stationary cube localization. Downstream
planning (`PhysicalTrajectoryPlanner`), safety shields (`SafetyMonitor`), and the trained
residual RL policy (`SO101PickPlaceReal-v0`) require zero changes or retraining.

---

## 2. Design Goals & Non-Goals

### Goals
1. **Clean extensibility seam:** Decouple cube pose estimation from desk registration (`ID 0`, `ID 6`, `ID 7`) behind a single `CubeLocalizer` protocol so future detectors (e.g., `pupil-apriltags`, YOLO-seg, SAM) can be plugged in without touching `PlanarLocalizer`, `StationarySceneCapturer`, or `PhysicalPickPlaceRunner`.
2. **Eliminate Tag `ID 1` aborts:** Default to `hybrid` mode (`AprilTagCubeLocalizer` → `BlueCubeLocalizer` fallback), with `--cube-detector {hybrid,cv_only,apriltag_only}` for clean mode switching.
3. **Preserve AprilTag accuracy and existing contracts:** Pure AprilTag bursts remain bit-for-bit identical in pose precision, full `(-pi, pi]` yaw, and test behavior.
4. **Fail-closed safety & clear diagnostics:** Reject low-IoU or out-of-workspace blobs rather than guessing, always save `latest_park_photo.jpg` (even on failure), and record `cube_source` + `cube_confidence` in every `trial.json`.

### Non-Goals (Intentional Simplifications)
- **No nested `CubeMaskSegmenter` protocol** until a second mask model actually exists.
- **No live per-frame shadow cross-validation pipeline:** Validate CV-vs-AprilTag accuracy offline on saved raw desk photos for the academic paper rather than complicating live bursts.
- **No mixed-sensor pose blending:** A stationary burst aggregates a single pure detector source rather than averaging AprilTag and CV frames together.
- **No continuous tracking while lifted/grasped:** Stationary on-table assumption (`stationary_on_table=True`) remains strictly enforced.

---

## 3. Architecture & Data Flow

```mermaid
flowchart LR
    Frame["CameraFrame + TagDetector"] --> SceneReg["PlanarLocalizer: Desk Registration (tags 0,6,7)"]
    SceneReg -->|"CubeLocalizationContext"| Localizer["CubeLocalizer (Protocol)"]
    subgraph impls [Pluggable CubeLocalizer Implementations]
        FB["FallbackCubeLocalizer"] --> AT["AprilTagCubeLocalizer"]
        FB --> CV["BlueCubeLocalizer (cube_cv.py)"]
    end
    Localizer --> FB
    FB -->|"CubePoseEstimate"| Est["SceneEstimate -> StationarySceneCapturer"]
    Est -->|"3D wireframe + source badge"| Snap["save_annotated_capture() (try/finally)"]
```

### Coordinate & Kinematic Invariants
- **Base frame (`robot_mount`):** All `SceneEstimate` poses are expressed in `robot_mount` coordinates (`+X` forward, `+Z` table-normal up).
- **Cube pose origin:** Every `CubeLocalizer` MUST return `base_from_cube` at the **3D cube center**, i.e., `z = table_z_base_m + cube_side_m / 2.0`, matching `AprilTagCubeLocalizer`, `draw_cube_center()`, and `PhysicalTrajectoryPlanner`.
- **Workspace polar origin (`shoulder_pan`):** Planner workspace bounds (`PhysicalPickPlaceConfig.radial_min_m = 0.120`, `radial_max_m = 0.300`, `azimuth_max_deg = 60.0`) are measured around `SIM_PAN_AXIS_XY`, which is offset `+38.835 mm` along `+X` from `SIM_ROBOT_MOUNT_POS_M`. The CV workspace mask MUST use this same `pan_axis_base_xy = SIM_PAN_AXIS_XY - env_cfg.robot_mount_pos_m[:2]` origin so valid outer-reach cubes (`x_base ≈ 0.339 m`) are never clipped.
- **4-fold yaw symmetry:** `nearest_face_axis()` in `kinematics/oracle_jaw_ik.py` and `SYMMETRIC_BRANCH_OFFSETS_RAD` in `planning/planner.py` are strictly invariant to `±90°` cube yaw offsets. Therefore `yaw mod 90°` from `BlueCubeLocalizer` is kinematically exact for grasping.

---

## 4. Module & Contract Specification

### 4.1 Configuration (`src/rbe_501_so101/config.py`)

Add `CubeDetectorMode` and a validated frozen `CubeCvConfig`:

```python
class CubeDetectorMode(StrEnum):
    """Selectable cube localization strategy for stationary desk captures."""

    HYBRID = "hybrid"
    CV_ONLY = "cv_only"
    APRILTAG_ONLY = "apriltag_only"
```

`CubeCvConfig` fields (no magic numbers in perception modules, validated in `__post_init__`):
- **HSV thresholds:** `hsv_lower: tuple[int, int, int] = (95, 90, 60)`, `hsv_upper: tuple[int, int, int] = (130, 255, 255)`
- **Workspace sector (around `shoulder_pan`):** `workspace_r_min_m: float = 0.10`, `workspace_r_max_m: float = 0.32`, `workspace_az_limit_deg: float = 65.0`, `workspace_margin_m: float = 0.02`
- **Blob filtering & morphology:** `min_blob_area_px: int = 800`, `max_blob_area_px: int = 25000`, `morph_open_px: int = 3`, `morph_close_px: int = 7`
- **3D silhouette & IoU fitting:**
  - `include_top_face: bool = False` (the `25 mm` white sticker covers ~98% of the `25.4 mm` top face)
  - `min_iou: float = 0.70`
  - `roi_pad_px: int = 80` (large enough to prevent clipping during coarse XY search shifts)
  - `initial_ray_offset_fraction: float = 0.35` (shifts initial 2D-centroid ray hit away from camera to cancel the ~8–12 mm front-face perspective bias)
  - 3-stage search parameters:
    - Coarse: `coarse_xy_radius_m = 0.016`, `coarse_xy_step_m = 0.004`, `coarse_yaw_step_deg = 5.0`
    - Fine: `fine_xy_radius_m = 0.004`, `fine_xy_step_m = 0.001`, `fine_yaw_step_deg = 1.0`
    - Polish: `polish_xy_radius_m = 0.001`, `polish_xy_step_m = 0.00025`, `polish_yaw_step_deg = 0.25` (keeps quantization jitter well under the `1.5 mm` / `2.0°` stationary spread gates)

Extend `PhysicalPickPlaceConfig`:
- `cube_detector_mode: CubeDetectorMode = CubeDetectorMode.HYBRID`
- `cube_cv: CubeCvConfig = field(default_factory=CubeCvConfig)`

### 4.2 Core Protocol & Pipeline (`src/rbe_501_so101/perception/cube_localizer.py`)

- `CubeLocalizationContext` (frozen dataclass):
  - `frame: CameraFrame`
  - `base_from_camera: Pose`
  - `detections: Mapping[int, Detection]` (post-`validate_measurements()`)
  - `table_z_base_m: float`
  - `cube_side_m: float`
- `CubePoseEstimate` (frozen dataclass):
  - `base_from_cube: Pose`
  - `source: str` (e.g. `"apriltag_planar"`, `"cv_cube_3d"`)
  - `confidence: float` (`1.0` for planar AprilTag, best IoU in `[0, 1]` for CV)
  - `tag_ids: tuple[int, ...]` (`(1,)` for AprilTag, `()` for CV)
  - `yaw_mod90: bool = False`
- `@runtime_checkable class CubeLocalizer(Protocol)`:
  - `name: str`
  - `localize(self, ctx: CubeLocalizationContext) -> CubePoseEstimate | None`
- `AprilTagCubeLocalizer(plane: PlaneConfig, tag_id: int = 1)`:
  - Wraps `plane_tag()` at `z = ctx.table_z_base_m + ctx.cube_side_m`, shifts down by `-ctx.cube_side_m / 2` to cube center, and returns `None` cleanly if `tag_id` is absent or `plane_tag()` raises `LocalizationError`.
- `FallbackCubeLocalizer(stages: tuple[CubeLocalizer, ...])`:
  - Validates `len(stages) >= 1`; runs stages in order and returns the first non-`None` `CubePoseEstimate` (or `None` if all fail).
- `build_cube_localizer(mode: CubeDetectorMode, plane_cfg: PlaneConfig, cv_cfg: CubeCvConfig, env_cfg: PhysicalEnvironmentConfig) -> CubeLocalizer`:
  - `APRILTAG_ONLY` → `AprilTagCubeLocalizer(plane_cfg)`
  - `CV_ONLY` → `BlueCubeLocalizer(cv_cfg, env_cfg)`
  - `HYBRID` → `FallbackCubeLocalizer((AprilTagCubeLocalizer(plane_cfg), BlueCubeLocalizer(cv_cfg, env_cfg)))`

### 4.3 3D Visible-Face Blue-Cube Localizer (`src/rbe_501_so101/perception/cube_cv.py`)

`BlueCubeLocalizer(cv_cfg: CubeCvConfig, env_cfg: PhysicalEnvironmentConfig)` implements `CubeLocalizer` via small (<25 lines) pure helper functions:

1. **`project_workspace_mask(frame, base_from_camera, table_z_base_m, cube_side_m, cv_cfg, env_cfg) -> np.ndarray`:**
   - Computes `pan_axis_base_xy = np.asarray(SIM_PAN_AXIS_XY) - np.asarray(env_cfg.robot_mount_pos_m[:2])`.
   - Builds the polar sector boundary at `r ∈ [r_min - margin, r_max + margin]` and `az ∈ [-az_limit, +az_limit]` around `pan_axis_base_xy`.
   - Projects the sector boundary at **both** `z = table_z_base_m` and `z = table_z_base_m + cube_side_m` via `cv2.projectPoints` (including `frame.distortion`), and fills the union/convex hull of both polygons so the upper faces of boundary cubes are never clipped.
2. **`segment_blue_cube_mask(image_rgb, workspace_mask, cv_cfg) -> np.ndarray | None`:**
   - Converts RGB→HSV, thresholds `[hsv_lower, hsv_upper]`, masks by `workspace_mask`, and applies morphological open (`morph_open_px`) + close (`morph_close_px`).
   - Extracts external contours via `cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`, filters by `min_blob_area_px <= area <= max_blob_area_px`, and renders the largest valid contour with `cv2.drawContours(..., thickness=cv2.FILLED)` (heals internal dark Sharpie markings like `"15"` on the heavy cube without closing the concave top-tag V-notch).
   - Returns `None` if no valid contour exists.
3. **`initial_cube_xy_from_mask(mask, frame, base_from_camera, table_z_base_m, cube_side_m, offset_fraction) -> np.ndarray`:**
   - Computes mask centroid `(u, v)`, undistorts via `cv2.undistortPoints(..., frame.intrinsic, frame.distortion)`, and intersects the ray with `z = table_z_base_m + 0.45 * cube_side_m`.
   - Shifts `(x, y)` away from `base_from_camera.position[:2]` along the unit horizontal camera-to-hit vector by `offset_fraction * cube_side_m` (~9 mm) to compensate for front-face centroid bias.
4. **`render_visible_cube_mask(cx, cy, table_z_base_m, cube_side_m, yaw, frame, base_from_camera, roi_origin_xy, roi_shape_hw, *, include_top_face) -> np.ndarray`:**
   - Generates the 8 cube corners in `robot_mount` frame (`z ∈ [table_z, table_z + cube_side]`), transforms to camera frame (`base_from_camera.inverse()`), and projects with `cv2.projectPoints(..., frame.distortion)`.
   - Culls each vertical side face using per-face perspective visibility: `dot(R_z(yaw) @ n_outward, camera_pos - face_center) > 0` (plus the `+Z` top face if `include_top_face=True`), and fills visible face quads inside the ROI buffer.
5. **`fit_cube_pose_iou(...) -> tuple[float, float, float, float] | None`:**
   - Crops `mask` to its bounding box padded by `roi_pad_px` (default `80 px`).
   - Runs 3-stage coarse → fine → polish IoU maximization over `(x, y, yaw)`.
   - Wraps candidate yaws modulo `pi / 2` (`yaw % (math.pi / 2.0)`) at every stage so poses near `0° / 90°` never clip at the boundary.
   - Returns `(cx, cy, yaw_rad, best_iou)` if `best_iou >= cv_cfg.min_iou`, else `None`.
6. **`BlueCubeLocalizer.localize(ctx)`:**
   - Runs steps 1–5 and returns `CubePoseEstimate(Pose.euler_z(yaw, [cx, cy, ctx.table_z_base_m + ctx.cube_side_m / 2.0]), source="cv_cube_3d", confidence=best_iou, tag_ids=(), yaw_mod90=True)`.

### 4.4 Scene Estimate & Planar Localizer (`localization.py`, `planar.py`)

- Add backward-compatible default fields to `SceneEstimate`:
  - `cube_source: str = "apriltag_planar"`
  - `cube_confidence: float = 1.0`
  - `cube_yaw_mod90: bool = False`
- Add optional `cube_localizer: CubeLocalizer | None = None` to `PlanarLocalizer.__init__()` defaulting to `AprilTagCubeLocalizer(self.plane)`.
- In `PlanarLocalizer.estimate_frame()`:
  1. Validate measurements, register camera via desk anchors (`0`, `6`), and require `self.cfg.destination_id` (`7`).
  2. Build `CubeLocalizationContext` and call `self._cube_localizer.localize(ctx)`.
  3. Raise `LocalizationError("Missing cube pose (all cube localizers failed)")` if `None`.
  4. Return `SceneEstimate` populated with `cube_est.base_from_cube`, `cube_est.tag_ids`, `cube_est.source`, `cube_est.confidence`, and `cube_est.yaw_mod90`.

### 4.5 Stationary Burst Aggregation & Debug Capture (`stationary_capture.py`)

- **4-fold symmetric yaw helpers:**
  - `circular_mean_mod90_rad(angles_rad)` via `atan2(mean(sin 4a), mean(cos 4a)) / 4` (wrapped to `[0, pi/2)` or `(-pi/4, pi/4]`).
  - `angular_diff_mod90_rad(a, b)` wrapped into `(-pi/4, pi/4]`.
- **Pure-source burst selection in `StationarySceneCapturer.capture()`:**
  - Capture all `num_frames` validated frames (enforcing `required_anchors` on every frame).
  - Aggregate `base_from_destination` across all `num_frames` using **full 360°** `circular_mean_rad()` (destination Tag `7` is never 90°-symmetric).
  - For `base_from_cube`: if frames come from mixed `cube_source` values, select the dominant pure subset — preferring `"apriltag_planar"` if it succeeded on at least `math.ceil(num_frames / 2)` frames, otherwise selecting the dominant fallback source. Never blend two differently-biased sensors into one median/spread check.
  - Aggregate cube yaw with `circular_mean_mod90_rad()` / `angular_diff_mod90_rad()` **only** when the selected subset has `cube_yaw_mod90=True`; pure AprilTag bursts keep full `(-pi, pi]` `circular_mean_rad()` so existing behavior and tests remain intact.
  - Propagate `cube_source`, mean `cube_confidence`, `cube_yaw_mod90`, and `cube_tag_ids` onto the merged `SceneEstimate`.
- **Resilient `UsbEstimateSource` & `save_annotated_capture()`:**
  - Accept optional `cube_localizer: CubeLocalizer | None = None` and `cube_detector_mode: CubeDetectorMode = CubeDetectorMode.HYBRID`.
  - In `cv_only` mode, omit Tag `1` from the `sizes` dict passed to `TagDetector.detect()` so OpenCV does not run 5 unnecessary 4K fallback upscales per capture hunting for an ignored tag.
  - Run `estimate_frame()` inside `try / except / finally` so `save_annotated_capture()` **always** writes `latest_park_photo.jpg`:
    - On success: draw green desk AprilTag boxes, projected cyan 3D cube wireframe (using `estimate.base_from_cube`, `base_from_camera`, `frame.intrinsic`, `frame.distortion`, `cube_side_m`), and a green banner displaying `Cube: <source> (conf=<val>)` without flagging Tag `1` as red `MISSING` when CV succeeded.
    - On `LocalizationError`: draw detected tags and a red banner showing the exact failure reason so hardware debugging is never stuck on a stale image.

### 4.6 Trial Artifacts & CLI (`pick_place_runner.py`, `run_physical_pick_place.py`)

- Extend `VisionSnapshotSummary` with default-valued `cube_source: str = "apriltag_planar"` and `cube_confidence: float = 1.0`, populated in `from_capture()`.
- Add `--cube-detector {hybrid,cv_only,apriltag_only}` (default `hybrid`) to `scripts/sim2real/collect/run_physical_pick_place.py`.
- Construct the `CubeLocalizer` via `build_cube_localizer()`, pass it into `UsbEstimateSource`, and print Photo 1 / Photo 2 `cube_source` and `cube_confidence` in `_print_trial_outcome()`.

---

## 5. TDD Verification Plan

1. **Slice 1 — Core Protocol & Pipeline (`tests/test_cube_perception_pipeline.py`):**
   - `CubeCvConfig` rejects invalid HSV bounds, non-positive sizes/steps, or `min_iou` outside `(0, 1]`.
   - `AprilTagCubeLocalizer` matches `plane_tag()` pose and returns `None` cleanly on missing/invalid Tag `1`.
   - `FallbackCubeLocalizer` respects stage ordering, falls back on `None`, returns `None` when all fail, and rejects empty stage tuples.
   - `build_cube_localizer()` constructs the expected localizer for `hybrid`, `cv_only`, and `apriltag_only`.
2. **Slice 2 — 3D Blue-Cube CV (`tests/test_cube_perception_pipeline.py`):**
   - Synthetic calibrated camera + rendered 3D blue cube (with white top face and realistic distortion):
     - Yaws `0°`, `30°`, `45°`, `70°`, grazing camera-aligned angle, and `0°/90°` boundary (`0.5°`, `89.5°`) recover cube center within `< 1.0 mm` XY and `< 1.5°` yaw (mod `90°`).
     - Cube near outer `shoulder_pan` boundary (`r = 0.295 m`, `x_base ≈ 0.334 m`) is not clipped by the 3D swept pan-centered workspace mask.
     - Dark Sharpie-like hole drawn on a visible blue vertical face is healed by `RETR_EXTERNAL` filling and still fits within tolerance.
     - Blue decoy blob outside the workspace is ignored; malformed/low-IoU blob returns `None`.
   - **Fixture hygiene:** Never assert against the mutable, annotated `data/pick_place_trials/latest_park_photo.jpg`. If real-image regression tests are added later, commit an immutable, raw (unannotated) PNG under `tests/fixtures/`.
3. **Slice 3 — Integration (`tests/test_planar_perception.py`, `tests/test_stationary_capture.py`, `tests/test_physical_pick_place_runner.py`):**
   - `PlanarLocalizer` delegates to injected `CubeLocalizer` and preserves default AprilTag-only behavior when omitted.
   - Pure AprilTag bursts preserve full `(-pi, pi]` yaw; destination yaw always stays 360°.
   - Pure CV bursts wrapping across `0°/90°` aggregate cleanly via mod-90° math.
   - Mixed AprilTag + CV bursts select the dominant pure source without triggering false `1.5 mm` spread aborts.
   - `UsbEstimateSource` writes `latest_park_photo.jpg` even when `estimate_frame()` raises `LocalizationError`, and omits Tag `1` from `TagDetector.detect()` in `cv_only` mode.
   - `VisionSnapshotSummary` serializes `cube_source` and `cube_confidence`; `--cube-detector` CLI accepts all 3 modes cleanly.
4. **Regression & Paper Report:**
   - Run full `pytest` suite and check lints via `ReadLints`.
   - Document the small-tag optical dropout root cause, streamlined hybrid `CubeLocalizer` architecture, and offline CV-vs-AprilTag validation results in `reports/findings/2026-12-05_hybrid_cube_perception_pipeline.md`.
