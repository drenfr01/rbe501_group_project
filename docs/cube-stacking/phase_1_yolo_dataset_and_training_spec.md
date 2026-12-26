# Phase 1 Implementation Spec: ROI-Cropped Hybrid Dataset, Phone-Witness Tagless GT & Local YOLO-seg Training (5070 Ti)

> **Parent Roadmap:** [phased_implementation_plan.md](phased_implementation_plan.md)
> **Prerequisites:** [phase_0a_geometry_and_guardrails_spec.md](phase_0a_geometry_and_guardrails_spec.md) *(Phase 0A)* and [phase_0_core_and_wiring_spec.md](phase_0_core_and_wiring_spec.md) *(Phase 0B — `RoiTransform`, `SceneImage`, `ObjectMask`, `ObjectMaskDetector`, height-aware `project_workspace_mask`, `WORLD`-everywhere `PlanarLocalizer`, and `UsbObservationSource` must all be merged first.)*
> **Status:** Implementation-ready technical specification (TDD-first, local-first on workstation RTX 5070 Ti).
> **Scope Boundary:** Phase 1 builds the calibrated workspace-ROI synthetic + real dataset pipeline, the zero-print **Phone Witness Camera** tagless ground-truth protocol, semi-automated SAM 3.1/2.1 mask bootstrapping & review tooling, strict session-disjoint dataset validation, local `yolo11s-seg` / `yolo11m-seg` training, and the fail-closed `manifest.json` weight contract. Live `YoloCubeSegmenter` + occlusion-aware 3D silhouette fitting + live hardware stacking integration are scoped cleanly to **Phase 2**.

---

## 1. Current Issues & Scope

With Phase 0A and Phase 0B complete, the robot stack speaks one canonical `FrameId.WORLD` coordinate frame and exposes clean Layer-0 contracts (`SceneImage`, `RoiTransform`, `ObjectMask`, `ObjectMaskDetector`), but five perception-data and model gaps block tagless 3-cube stacking:

1. **Classical HSV cannot separate touching or stacked identical blue cubes.**
   `MultiColorCubeLocalizer` extracts one external contour per color range. Two touching or stacked identical 25.4 mm blue cubes fuse into a single blue blob, causing silhouette IoU failure or severe XY/height error.
2. **Full-frame `1920×1080` YOLO-seg input collapses mask resolution on 1-inch cubes.**
   On the fixed oblique C920s (`fx ≈ 1510.7`, `fy ≈ 1502.9`, `cx ≈ 949.0`, `cy ≈ 579.5`, camera at `~[0.340, -0.415, 0.345] m` in robot base), a 25.4 mm cube spans only `~65–85 px` in the raw `1920×1080` frame. Downscaling the full frame to `imgsz=640` shrinks each cube to `~22–28 px` — only **`~5.5–7.0` stride-4 YOLO prototype mask pixels** — destroying corner precision and blurring the 1–2 px seam between flush-aligned stacked cubes.
   By contrast, cropping to the calibrated height-aware workspace ROI (`project_workspace_mask(max_stack_height=3)` + `24 px` pad → `~1209×1054` px) and training at **`imgsz=960`** increases each cube to `~52–67 px` (**`~13–17` stride-4 prototype pixels**, ~6× the prototype mask area of full-frame `640`) while keeping RTX 5070 Ti inference `<10 ms`.
3. **No calibrated synthetic + real hybrid dataset exists for identical blue 2- and 3-cube stacks.**
   Standard MuJoCo `mjGEOM_BOX` cubes stacked flush (`dx = dy = dyaw = 0`) share coplanar vertical faces with zero visual seam, and naive foreground pasting onto desk photos loses both table contact shadows and inter-cube seam shading. Meanwhile, `UsbCamera` locks manual focus (`50`) and optional exposure, but does not yet lock manual **white balance (`wb_temperature`)** or stamp full V4L2 lock verification into dataset capture metadata.
4. **No sub-millimeter, zero-touch physical ground-truth test set exists for tagless real photos.**
   Hand-flipping tagged cubes upside down introduces `1–3 mm / 2–5°` placement error (larger than Phase 2's `<2.0 mm / <2.0°` accuracy target), and no 2D/3D printer is required or assumed available. Without a clean real tagless GT test split, Phase 2 cannot quantify millimeter lift across `AprilTag`, `HSV-CV`, `SAM 3.1`, and `YOLO-seg`.
5. **No fail-closed model manifest or leakage-proof split contract protects Phase 2 inference.**
   Without a sidecar `manifest.json` binding `weights/best.pt` to its exact ROI recipe, `imgsz`, `undistorted` policy, class list, camera calibration SHA-256, and dataset SHA-256 — and without automated session/background-plate leakage checks — a mismatched crop or leaked validation photo can silently invalidate both live runs and academic benchmarks.

---

## 2. Proposed Design

Following Section 7 of [phased_implementation_plan.md](phased_implementation_plan.md) (*Production Robotics Guardrails*), Phase 1 introduces six modular Layer-2 components under `src/rbe_501_so101/perception/` plus thin CLI entrypoints under `scripts/perception/` — keeping `core/` strictly pure Python + NumPy and `perception/` strictly within `ALLOWED_LAYER_IMPORTS["perception"] = {"core", "config"}`:

```mermaid
flowchart TB
    subgraph Calib["Calibrated Physical Priors (Single Source of Truth)"]
        PS["configs/vision/physical_setup.json\n& data/calibration/camera_calibration.json"]
        ROI["Height-Aware Workspace ROI\nproject_workspace_mask(max_stack_height=3)\n-> RoiTransform (~1209x1054)"]
    end

    subgraph Synth["Synthetic Branch (Distortion-Matched MuJoCo)"]
        BG["Real Empty-Desk Backgrounds\n(Train Sessions Only)"]
        MJ["perception/synthetic_renderer.py\nExact MjsCamera Intrinsics + Two-Pass Shadows\n+ Micro-Bevel/Seam Cues + Dist Remap"]
        SYN_DS["1,500–3,000 ROI Crops\nExact MuJoCo Instance Polygons\n(45% Stacked · 20% Flush-Aligned)"]
    end

    subgraph Real["Real Branch (Locked C920s V4L2 + Rear Phone Witness)"]
        CAP["scripts/perception/capture_dataset.py\nLocked Focus=50, Exposure, WB\nRaw PNG + Extrinsics + Session ID"]
        WIT["perception/witness_gt.py\nChArUco-Calibrated Phone Witness\nShared Anchors 0 & 6 + Hidden Back-Face Tags\n-> 3-DOF Upright Solver + Cross-Camera Overlay"]
        LAB["perception/mask_bootstrap.py\nSAM 3.1 ('blue cube') -> SAM 2.1 -> Manual\n+ Interactive OpenCV Review CLI"]
    end

    subgraph Train["Validation, Local 5070 Ti Training & Manifest Contract"]
        BLD["perception/dataset_builder.py\nSession-Disjoint & BG-Leakage Validator\n+ Real Oversampling + dataset_sha256"]
        TRN["perception/yolo_trainer.py\nyolo11s/m-seg @ imgsz=960\n(flipud=0.0, Safe Augs, overlap_mask=False)"]
        MAN["models/perception/<run>/\nweights/best.pt + manifest.json\n(Fail-Closed Runtime Contract)"]
        EVL["perception/yolo_eval.py\nStratified Gate: Tabletop / Touching /\nOffset Stack / Flush Stack / Empty"]
    end

    PS --> ROI
    ROI --> MJ
    BG --> MJ
    MJ --> SYN_DS
    ROI --> CAP
    CAP --> WIT
    CAP --> LAB
    SYN_DS --> BLD
    LAB --> BLD
    WIT --> BLD
    BLD --> TRN
    TRN --> MAN
    MAN --> EVL
    BLD --> EVL
```

### Core Design Choices (Settled)
1. **Distortion Policy (`undistorted: false`):** Raw C920s pixels are cropped without resampling (matching existing `CameraFrame`, `TagDetector`, and `cube_cv.py::_CameraProjection`). Synthetic MuJoCo pinhole renders apply forward lens distortion via `cv2.remap` whenever `np.any(dist_coeffs != 0)` (zero-cost identity fast path under the current zero-distortion calibration).
2. **Canonical ROI & Resolution (`max_stack_height=3`, `roi_pad_px=24`, `imgsz=960`):** Both synthetic and real pipelines compute `RoiTransform` via `project_workspace_mask(..., max_stack_height=3)` + `workspace_roi_transform(..., pad_px=24)`. Training defaults to `yolo11s-seg` at `imgsz=960` on the RTX 5070 Ti (with `yolo11m-seg` and `imgsz=640` supported via config for ablation).
3. **Two-Pass Shadow Compositing + Flush-Stack Micro-Bevel Realism:** Synthetic scenes use exact `MjsCamera` pinhole intrinsics (`resolution`, `sensor_size`, `focal_pixel`, `principal_pixel` — verified against `cv2.projectPoints` to `<1.0 px`), composite cubes onto `train`-session real empty-desk photos (~80%) using a two-pass shadow ratio (`rgb_scene / rgb_empty`) plus pure-MuJoCo randomized desk backgrounds (~20%), and render subtle `0.2–0.6 mm` recessed edge/seam cues so flush-aligned stacked cubes retain physically realistic boundary cues.
4. **Zero-Print, Zero-Touch Physical GT Protocol (Rear Phone Witness Camera):**
   - For **training & validation** captures (~50–150 real frames), no 3D pose GT is needed: cubes are rotated so any existing taped tag sits on the hidden back vertical face (invisible to the C920s; never underneath so stack height and friction remain exact).
   - For the **frozen tagless GT test split (~20–30 frames)**, the user's phone (1.0× landscape lens, AE/AF locked, JPEG, calibrated once on the already-printed ChArUco board via existing `scripts/calibration/camera.py --images`) captures a simultaneous rear photo seeing **desk anchors `0` & `6`** plus the **hidden back-face 20 mm AprilTags (`1`, `2`, `3`)**.
   - Each photo independently registers `world_from_phone_camera` via `anchor_camera(..., anchor_mode="joint")`, solves every cube's upright 3-DOF pose `(cx, cy, yaw)` at its discrete stack layer via pure-NumPy Gauss-Newton corner-reprojection minimization, checks anchor consistency & reprojection residual fail-closed, and renders a **cross-camera 3D wireframe overlay** onto *both* the rear phone photo and the front tagless C920s photo for immediate visual verification.
   - Secondary **geometric-invariant checks** (touching-pair center distance `25.4 mm`, stack vertical step `Δz = 25.4 mm`) are computed automatically on every GT record.
5. **Fail-Closed Dataset & Weight Contracts:** Pre-training validation enforces pairwise-disjoint `session_id` splits, zero background-plate leakage from `val`/`test` into synthetic `train`, `reviewed == True` on all `val`/`test` real labels, valid normalized `[0, 1]` polygons, and deterministic `dataset_sha256`. Post-training packaging stamps a strict `manifest.json` validated fail-closed by Phase 2 at load time.

---

## 3. Implementation Details

All new code adheres strictly to `AGENTS.md`: Python 3.12+ syntax, frozen dataclasses / `StrEnum`s, class & function docstrings, functions `<25` lines, `ruff` McCabe complexity `<= 10`, `complexipy <= 10`, `pyright` standard mode, zero magic numbers, and `tests/test_architecture_boundaries.py` green.

### 3.1 Manifest Contract, Typed Configs & V4L2 White-Balance Lock

#### A. Strict Sidecar Manifest (`src/rbe_501_so101/perception/yolo_manifest.py`)
Layer 2 (imports only `core`, `config`, `numpy`, and stdlib — zero `ultralytics` or `cv2` dependency so manifests can be validated anywhere):
- `YOLO_MANIFEST_SCHEMA_VERSION: int = 1`
- `YoloManifestError(ValueError)`: raised fail-closed on any schema, hash, class, undistortion, resolution, or ROI contract mismatch.
- `YoloRoiRecipe(frozen=True, slots=True)`:
  - `max_stack_height: int = 3`
  - `roi_pad_px: int = 24`
  - `workspace_r_min_m: float = 0.10`
  - `workspace_r_max_m: float = 0.32`
  - `workspace_az_limit_deg: float = 65.0`
  - `workspace_margin_m: float = 0.02`
  - `cube_side_m: float = PHYSICAL_CUBE_SIDE_M`
  - `@classmethod from_configs(cls, cv_cfg: CubeCvConfig, env_cfg: PhysicalEnvironmentConfig, *, max_stack_height: int = 3, roi_pad_px: int = 24) -> YoloRoiRecipe`
  - `matches(other: YoloRoiRecipe, *, tol: float = 1e-6) -> bool`
- `YoloModelManifest(frozen=True)`:
  - `schema: int = YOLO_MANIFEST_SCHEMA_VERSION`
  - `model_variant: str` *(e.g., `"yolo11s-seg"`, `"yolo11m-seg"`)*
  - `weights_relpath: str = "weights/best.pt"`
  - `weights_sha256: str`
  - `class_names: tuple[str, ...] = ("cube",)`
  - `imgsz: int = 960`
  - `undistorted: bool = False`
  - `roi_recipe: YoloRoiRecipe`
  - `nominal_roi_xyxy: tuple[int, int, int, int]` *(canonical `[x0, y0, x1, y1]`)*
  - `full_resolution_wh: tuple[int, int] = (1920, 1080)`
  - `camera_calibration_sha256: str`
  - `physical_setup_sha256: str`
  - `dataset_name: str`
  - `dataset_sha256: str`
  - `git_commit: str = ""`
  - `val_metrics: Mapping[str, Any] = field(default_factory=dict)`
- Repository & validation helpers:
  - `sha256_file(path: Path) -> str`
  - `save_yolo_manifest(manifest: YoloModelManifest, model_dir: Path) -> Path`
  - `load_yolo_manifest(model_dir: Path) -> YoloModelManifest`
  - `validate_yolo_manifest_for_runtime(manifest: YoloModelManifest, model_dir: Path, *, expected_roi_recipe: YoloRoiRecipe, expected_full_wh: tuple[int, int], expected_undistorted: bool = False, runtime_roi: RoiTransform | None = None, max_roi_drift_px: int = 48) -> Path`:
    - Verifies `schema == 1`, `class_names == ("cube",)`, `weights_path.is_file()`, `sha256_file(weights_path) == manifest.weights_sha256`, `manifest.undistorted == expected_undistorted`, `manifest.full_resolution_wh == expected_full_wh`, `manifest.roi_recipe.matches(expected_roi_recipe)`, and (when `runtime_roi` is passed) `max(|runtime_xyxy - nominal_xyxy|) <= max_roi_drift_px`. Returns verified `weights_path` or raises `YoloManifestError`.

#### B. Typed Phase 1 Configs (`src/rbe_501_so101/perception/dataset_config.py`)
All tunable constants live in validated frozen dataclasses (zero magic numbers):
- `ScenarioBucket(StrEnum)`: `EMPTY_DESK`, `SINGLE_TABLETOP`, `SCATTERED_2_3`, `TOUCHING_PAIR`, `OFFSET_STACK_2`, `FLUSH_STACK_2`, `OFFSET_STACK_3`, `FLUSH_STACK_3`.
- `SyntheticRenderConfig(frozen=True)`:
  - `num_samples: int = 2000`, `seed: int = 42`
  - `roi_recipe: YoloRoiRecipe = YoloRoiRecipe()`
  - `scenario_weights: Mapping[ScenarioBucket, float]` — defaults to:
    - `EMPTY_DESK`: `0.05`
    - `SINGLE_TABLETOP`: `0.15`
    - `SCATTERED_2_3`: `0.20`
    - `TOUCHING_PAIR`: `0.15`
    - `OFFSET_STACK_2`: `0.15`
    - `FLUSH_STACK_2`: `0.10`
    - `OFFSET_STACK_3`: `0.10`
    - `FLUSH_STACK_3`: `0.10`
    *(Total: **45% stacked**, **20% explicitly flush-aligned**, **15% touching pairs**, **5% empty-desk hard negatives**.)*
  - `flush_xy_max_m: float = 0.0015`, `flush_yaw_max_deg: float = 3.0`
  - `offset_xy_range_m: tuple[float, float] = (0.0015, 0.0075)`, `offset_yaw_range_deg: tuple[float, float] = (3.0, 45.0)`
  - `touching_gap_range_m: tuple[float, float] = (0.0002, 0.008)`
  - `min_separated_center_dist_m: float = 0.042`
  - `camera_pos_jitter_m: float = 0.003`, `camera_rot_jitter_deg: float = 0.8`
  - `seam_crevice_height_range_m: tuple[float, float] = (0.0002, 0.0006)` *(subtle dark horizontal seam recess between stacked cubes)*
  - `seam_bevel_inset_m: float = 0.0004`
  - `real_bg_probability: float = 0.80`
  - `shadow_ratio_clip: tuple[float, float] = (0.25, 1.05)`
  - `cube_rgb_base: tuple[float, float, float] = (0.14, 0.34, 0.78)`, `cube_rgb_jitter: float = 0.08`
  - `jpeg_quality_range: tuple[int, int] = (75, 98)`, `blur_sigma_max: float = 0.8`, `sensor_noise_std_max: float = 4.0`
  - `min_visible_mask_area_px: int = 120`, `polygon_epsilon_frac: float = 0.003`
- `CameraLockConfig(frozen=True)`:
  - `focus: int = 50`, `exposure: int | None = None`, `wb_temperature: int | None = None`, `focus_tol: int = 1`, `exposure_tol: float = 2.0`, `wb_tol: float = 50.0`
- `WitnessGtConfig(frozen=True)`:
  - `back_tag_size_m: float = 0.020`
  - `cube_side_m: float = PHYSICAL_CUBE_SIDE_M`
  - `tag_thickness_m: float = 0.0002`
  - `cube_tag_ids: tuple[int, ...] = (1, 2, 3)`
  - `tag_face_offsets_m: Mapping[int, tuple[float, float]] = field(default_factory=dict)` *(optional ruler-measured `(du_right_m, dv_up_m)` if a taped tag is slightly off-center on its vertical face)*
  - `max_reprojection_px: float = 1.5`
  - `max_normal_tilt_deg: float = 12.0`
  - `max_stack_height: int = 3`
  - `gn_max_iters: int = 10`, `gn_step_tol: float = 1e-7`
- `YoloTrainConfig(frozen=True)`:
  - `model_variant: str = "yolo11s-seg"`
  - `imgsz: int = 960`
  - `epochs: int = 100`, `patience: int = 25`, `batch: int = 8`, `lr0: float = 0.005`, `workers: int = 4`, `device: str = "0"`, `seed: int = 42`
  - Safe oblique-tabletop augmentations: `fliplr: float = 0.5`, `flipud: float = 0.0`, `degrees: float = 3.0`, `translate: float = 0.05`, `scale: float = 0.15`, `mosaic: float = 0.3`, `close_mosaic: int = 20`, `mixup: float = 0.0`, `copy_paste: float = 0.0`, `hsv_h: float = 0.015`, `hsv_s: float = 0.4`, `hsv_v: float = 0.4`, `overlap_mask: bool = False`
  - `real_oversample_factor: int = 8`
  - Optional Stage-2 real-heavy fine-tune: `stage2_enabled: bool = False`, `stage2_epochs: int = 25`, `stage2_lr0: float = 1e-4`
- `YoloEvalGateConfig(frozen=True)`:
  - `conf_threshold: float = 0.35`, `iou_match_threshold: float = 0.50`, `nms_iou: float = 0.55`
  - `min_map50_mask: float = 0.92`
  - `min_map50_95_mask: float = 0.72`
  - `min_median_mask_iou: float = 0.85`
  - `min_tabletop_recall: float = 0.95`, `min_tabletop_precision: float = 0.95`
  - `min_stacked_separation_rate: float = 0.85` *(exact `pred_count == gt_count` AND every GT cube matched at `IoU >= 0.50` across offset + flush 2-/3-cube stacks)*
  - `max_empty_desk_fp_rate: float = 0.02`

#### C. Manual White-Balance Lock in `UsbCamera` (`perception/usb_camera.py`, `config.py`)
- Extend `UsbCamera.__init__` with optional backward-compatible `wb_temperature: int | None = None`:
  - When set, calls `CAP_PROP_AUTO_WB = 0` and `CAP_PROP_WB_TEMPERATURE = wb_temperature`.
- Add `"auto_wb"` to `UsbCamera.read_camera_settings()`.
- Add `verify_camera_locks(readback: Mapping[str, float | int | str], lock: CameraLockConfig) -> None` raising `OSError` if manual focus, exposure, or white balance failed to stick.
- Add optional `camera_wb_temperature: int | None = None` to `PhysicalEnvironmentConfig`.

---

### 3.2 Height-Aware ROI & Distortion-Matched MuJoCo Synthetic Generator

#### A. Stratified 3D Scene Sampler (`src/rbe_501_so101/perception/synthetic_scenarios.py`)
Pure NumPy + `core` + `config` (no OpenGL needed, 100% deterministic under `np.random.Generator`):
- `SyntheticCubePlacement(frozen=True)`: `object_id: str`, `xyz_world_m: np.ndarray`, `yaw_rad: float`, `stack_level: int`, `side_m: float`.
- `SyntheticSceneSample(frozen=True)`: `sample_id: str`, `bucket: ScenarioBucket`, `cubes: tuple[SyntheticCubePlacement, ...]`, `arm_qpos_rad: np.ndarray`, `camera_world_pose: Pose`.
- Samples cube placements strictly inside the reachable polar workspace centered on `pan_world_xy` (`r ∈ [workspace_r_min_m, workspace_r_max_m]`, `az ∈ [-workspace_az_limit_deg, +workspace_az_limit_deg]`):
  - Guarantees **zero 3D AABB/OBB interpenetration** on the table (`min_separated_center_dist_m` for scattered cubes; `side_m + gap` with `gap ∈ touching_gap_range_m` for touching pairs).
  - Guarantees **physical gravity support** for every `stack_level > 0` (`z = table_z_world_m + (level + 0.5) * side_m`, resting on `level - 1` within `flush_xy_max_m` / `flush_yaw_max_deg` for flush stacks or `offset_xy_range_m` / `offset_yaw_range_deg` for offset stacks).
  - Jitters `world_from_camera` around the calibrated C920s extrinsics by `±camera_pos_jitter_m` and `±camera_rot_jitter_deg`.
  - Jitters the parked SO-101 arm around `SkillConfig.observation_deg` (`±5°` per joint) so the background arm posture varies naturally.

#### B. Calibrated MuJoCo Renderer & Two-Pass Shadow Compositor (`src/rbe_501_so101/perception/synthetic_renderer.py`)
Layer 2 (`mujoco`, `cv2`, `numpy`, `core`, `config`, `perception` — zero `backends/` import):
1. **Exact Calibrated `MjsCamera` Setup:**
   - Loads `models/so101/so101.xml` via `mujoco.MjSpec.from_file(...)`.
   - Raises `spec.visual.global_.offwidth = cal.width` (`1920`) and `offheight = cal.height` (`1080`).
   - Shifts `table_top` to `table_z_world_m`, parks legacy `cube`, and adds 3 free-positioned visual cube bodies (`cube_0..2`, `side_m = 0.0254 m`).
   - To reproduce real-world flush-stack seams, each cube body carries its primary box geom plus an optional subtle top/bottom micro-bevel seam trim (`0.2–0.6 mm` darker recessed lip, randomized per sample) — ensuring flush stacks never merge into an unphysical featureless rectangle.
   - Configures `MjsCamera` from OpenCV `K` (`fx, fy, cx, cy`) and `world_from_camera` (`R_cv`):
     - `R_mj = [R_cv[:, 0], -R_cv[:, 1], -R_cv[:, 2]]` → `cam.quat = mju_mat2Quat(R_mj)`.
     - `cam.resolution = [W, H]`, `cam.sensor_size = [W, H]`, `cam.focal_pixel = [fx, fy]`, `cam.principal_pixel = [W/2 - cx, cy - H/2]` *(exact sign convention verified to `<1.0 px` against `cv2.projectPoints` in our Slice 1-2 invariant test!)*.
2. **Two-Pass Shadow Compositing (`composite_with_shadows`):**
   - Pass 1 (cubes parked out of view): renders `rgb_empty` + `seg_empty`.
   - Pass 2 (cubes placed at `sample.cubes`): renders `rgb_scene` + `seg_scene` (`enable_segmentation_rendering()`).
   - Extracts exact per-cube binary masks from `seg_scene` (`objtype == mjOBJ_GEOM`, `objid == cube_geom_id`).
   - When compositing onto a `train`-session real empty-desk photo `bg_real` (~80% of samples):
     - Computes `shadow_ratio = np.clip(rgb_scene.astype(f32) / np.maximum(rgb_empty.astype(f32), 1.0), *shadow_ratio_clip)` on table pixels (`seg_scene == table_geom_id`).
     - Multiplies `bg_real * shadow_ratio` outside `cube_union_mask` (transferring realistic directional contact shadows onto the real wood desk!) and blends `rgb_scene` inside `cube_union_mask` with 1-px anti-aliased alpha feathering + subtle color-temperature match to `bg_real`.
   - Applies photometric domain randomization: lighting direction/intensity, blue cube albedo/specularity jitter, mild Gaussian blur, additive sensor noise, and JPEG recompression artifacts.
3. **Distortion Matching (`apply_forward_distortion`):**
   - If `np.any(cal.distortion != 0.0)`: builds pixel remap `(map_x, map_y)` mapping distorted output pixels `(u_d, v_d)` through `cv2.undistortPoints` back to undistorted pinhole pixels `(u_u, v_u)`, applying `cv2.remap(..., INTER_LINEAR)` to RGB and `cv2.remap(..., INTER_NEAREST)` to the integer instance-ID mask.
   - If `np.all(cal.distortion == 0.0)`: fast-path zero-copy no-op.
4. **Height-Aware ROI Crop & Polygon Export:**
   - Computes `ws_mask = project_workspace_mask(frame, sample.camera_world_pose, table_z_world_m, side_m, cv_cfg, env_cfg, pan_xy=pan_world_xy, max_stack_height=roi_recipe.max_stack_height)` and `roi = workspace_roi_transform(ws_mask, pad_px=roi_recipe.roi_pad_px)`.
   - Crops RGB and each visible cube mask (`area >= min_visible_mask_area_px`) to `roi`, converts each mask to a closed normalized YOLO-seg polygon (`class_id = 0`, `[x1 y1 x2 y2 ...]` in `[0, 1]`), and records sample provenance (`sample_id`, `bucket`, `background_session_id`, `roi_transform`, `cubes` GT poses in `WORLD`).
- **CLI (`scripts/perception/generate_synthetic_cubes.py`):** Supports `--num-samples`, `--real-bg-dir`, `--train-sessions`, `--out-dir`, `--seed`, and automatically writes `samples_grid.png` (a 4×4 visual montage of rendered ROI crops with ground-truth instance polygon overlays, highlighting flush 2- and 3-cube stacks).

---

### 3.3 Real Oblique Capture, Locked Exposure/WB & Rear Phone Witness GT Protocol

#### A. Phone Witness Calibration & Upright Back-Face GT Solver (`src/rbe_501_so101/perception/witness_gt.py`)
Zero printing required; reuses existing `scripts/calibration/camera.py --images` and `perception/anchors.py`:

1. **One-Time Phone Calibration Workflow (5 minutes, documented in CLI help & spec):**
   - Phone set to **landscape**, **1.0× main lens** (macro/auto-lens-switching off), **AE/AF locked** at ~45 cm desk distance, JPEG format.
   - Capture 25–30 diverse views of the already-printed 7×5 ChArUco board (`25 mm` squares, `18 mm` markers).
   - Run existing CLI:
     ```bash
     python scripts/calibration/camera.py \
       --images data/camera_calibration/phone_witness \
       --out data/calibration/phone_witness_calibration.json \
       --device-name "Phone Witness"
     ```
   - Verify RMS reprojection `< 1.0 px` and consistent image dimensions (add a small check in `calibrate_images` / `witness_gt.py` rejecting HEIC or mismatched portrait/landscape EXIF dimensions cleanly).
2. **Simultaneous Paired GT Capture:**
   - Place 1–3 blue cubes on the desk or in 2-/3-cube offset or flush stacks with each cube's already-taped **20 mm AprilTag (`1`, `2`, `3`)** on its **back vertical face** (facing away from the C920s so the C920s sees 100% bare blue faces).
   - C920s captures a stationary burst (`5` frames → median `world_from_c920s` via anchors `0` & `6` + raw `1920×1080` PNG + cropped ROI PNG).
   - Rear Phone Witness camera (propped or held ~35–45 cm behind the desk seeing **both desk anchors `0` & `6`** and the **back-face cube tags**) captures a paired JPEG.
3. **Constrained 3-DOF Upright Vertical-Face Tag Solver (`solve_witness_cubes_world`):**
   - Registers `world_from_phone = converter.to_world(anchor_camera(phone_frame, measured, setup.localization, anchor_mode="joint"))`. Fails closed if either anchor `0` or `6` is missing or `anchor_consistency` exceeds threshold.
   - For each detected back-face tag `tid ∈ cfg.cube_tag_ids`:
     - Computes initial 6-DOF IPPE world pose `world_from_tag = world_from_phone @ det.camera_from_tag`.
     - Rejects if the tag's outward normal `world_from_tag.matrix[:3, 2]` tilts more than `max_normal_tilt_deg` from horizontal (catches bad IPPE flips or tilted cubes).
     - Infers discrete `stack_level = clamp(round((tag_z - (table_z_world_m + 0.5 * side_m)) / side_m), 0, max_stack_height - 1)` and fixes upright center height `cz = table_z_world_m + (stack_level + 0.5) * side_m`.
     - Initializes `(cx, cy, yaw)` from `world_from_tag` shifted inward by `-(side_m / 2 + tag_thickness_m)` along horizontal normal `n_xy` (compensating for optional `tag_face_offsets_m[tid]`).
     - Refines `(cx, cy, yaw)` via **pure-NumPy Gauss-Newton** (8 pixel residuals from the 4 corners, 3 unknowns, analytical/central-diff Jacobian, `<= 10` iterations) minimizing 2D reprojection error onto `phone_frame` through `cv2.projectPoints`.
     - Rejects if refined corner reprojection RMSE exceeds `max_reprojection_px` (`1.5 px`).
   - Computes **geometric-invariant diagnostics** (`WitnessGeometryChecks`):
     - For any touching pair (`dist_xy < 1.2 * side_m`): records `abs(dist_xy - side_m) * 1000` (mm).
     - For any stacked pair (`level_diff == 1`, `dist_xy < 0.75 * side_m`): records `xy_offset_mm` and verifies physical support exists underneath.
   - **Cross-Camera Visual Verification (`render_cross_camera_gt_overlays`):**
     - Projects every solved `WORLD` cube wireframe onto **both** the rear phone photo (verifying alignment over the back-face tags) **and** the front tagless C920s photo (verifying pixel-perfect alignment over the bare blue cubes via `CameraProjection` from `perception/overlay.py`)! Saves both overlays alongside `gt_poses.json`.

#### B. Real Dataset & Witness Capture CLI (`scripts/perception/capture_dataset.py`)
Camera-only (never imports hardware motor bus or moves the arm); three modes:
1. `--mode lock-camera`: live C920s preview with histogram & V4L2 focus/exposure/WB lock verification, writing `configs/vision/camera_lock.json`.
2. `--mode capture --session <id> --lighting <label> --scenario <bucket>`: verifies V4L2 locks fail-closed, registers `world_from_camera` via anchors `0` & `6`, computes height-aware `RoiTransform`, saves lossless raw `1920×1080` PNG + cropped ROI PNG + per-frame provenance JSON (`session_id`, `lighting`, `scenario`, `camera_settings_readback`, `world_from_camera_4x4`, `roi_transform`, `anchor_ids`).
3. `--mode import-witness-gt --session <id> --c920-dir <dir> --phone-dir <dir> --phone-cal <json>`: pairs timestamped/indexed C920s tagless captures with rear Phone Witness photos, runs `solve_witness_cubes_world()`, writes `gt_poses.json`, prints summary reprojection/anchor metrics, and outputs cross-camera wireframe verification images for human approval before freezing the GT test split.

---

### 3.4 Semi-Automated Mask Bootstrapping & Interactive Review

#### A. `MaskBootstrapper` Protocol & Polygon Helpers (`src/rbe_501_so101/perception/mask_bootstrap.py`)
- `PointPrompt(frozen=True, slots=True)`: `x: float`, `y: float`, `is_positive: bool = True`.
- `MaskBootstrapper(Protocol)`:
  - `segment_instances(roi_rgb: np.ndarray, *, text_prompt: str = "blue cube", point_prompts: Sequence[tuple[PointPrompt, ...]] = ()) -> tuple[ObjectMask, ...]`.
- Implementations (lazy-importing heavy torch/SAM packages so unit tests stay fast and CPU-safe):
  - `Sam31Bootstrapper`: loads `facebook/sam3.1` on CUDA (RTX 5070 Ti), runs concept prompt `"blue cube"` plus optional per-instance positive/negative point prompts on flush seams, and returns `tuple[ObjectMask, ...]` (also conforms cleanly to Phase 2's `ObjectMaskDetector` adapter for zero-shot `SAM 3.1 + 3D Silhouette` offline ablation!).
  - `Sam21Bootstrapper`: fallback using SAM 2.1 point prompts when `facebook/sam3.1` weights are gated/unavailable.
- Pure OpenCV/NumPy polygon utilities (tested to `IoU >= 0.98` round-trip):
  - `mask_to_yolo_polygon(mask: np.ndarray, *, epsilon_frac: float = 0.003, min_area_px: int = 120) -> np.ndarray | None` — extracts largest external contour, simplifies via `cv2.approxPolyDP`, normalizes to `[0, 1]` clipped safely within `[0.0, 1.0]`, rejects `<3` vertices or degenerate areas.
  - `yolo_polygon_to_mask(poly_norm: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray` — inverse rasterizer for validation and IoU scoring.
  - `resolve_overlapping_instance_masks(masks: Sequence[ObjectMask]) -> tuple[ObjectMask, ...]` — ensures clean, non-corrupted instance boundaries when SAM emits slightly overlapping seam pixels (higher-score / upper-cube mask wins shared border pixels).
  - `write_yolo_seg_label(path: Path, polygons: Sequence[np.ndarray], class_id: int = 0) -> None` and `read_yolo_seg_label(path: Path) -> list[tuple[int, np.ndarray]]`.

#### B. Interactive OpenCV Review Tool (`scripts/perception/label_masks.py`)
- Iterates through unlabeled real ROI PNGs in a session directory, runs the selected `MaskBootstrapper` (`sam3.1`, `sam2.1`, or `manual`), overlays distinct semi-transparent instance colors + contour outlines + a 3× seam-zoom inset, and supports fast keyboard/mouse QA:
  - `A`: accept & save YOLO-seg `.txt` with `reviewed: true` in `annotation_meta.json`
  - `Left-Click` / `Right-Click`: add positive / negative point prompt to refine active instance (re-runs SAM on the ROI in `<100 ms`)
  - `N`: start a new instance (splits a merged flush stack)
  - `D`: delete active instance
  - `M`: draw manual polygon vertices directly
  - `S`: skip/reject bad frame

---

### 3.5 Session-Split Dataset Builder & Leakage Validator

#### A. Unified Dataset Layout (`data/datasets/cubes_yolo_seg_v1/`)
```text
data/datasets/cubes_yolo_seg_v1/
├── dataset.yaml              # path, train: train.txt, val: val.txt, test: test.txt, names: {0: cube}
├── dataset_meta.json         # roi_recipe, session splits, scenario counts, real_oversample_factor, dataset_sha256
├── train.txt                 # synthetic train images + real train images (repeated real_oversample_factor times)
├── val.txt                   # strictly held-out REAL val session(s)
├── test.txt                  # frozen REAL Phone-Witness tagless GT session(s)
├── images/{synth,real}/      # ROI-cropped PNGs (zero image duplication on disk)
├── labels/{synth,real}/      # canonical YOLO-seg normalized polygon .txt files
└── gt_test/
    ├── gt_poses.json         # frozen WORLD-frame cube poses + witness diagnostics + cross-camera paths
    └── overlays/             # C920s + Phone Witness verification wireframes
```

#### B. Builder & Fail-Closed Validator (`src/rbe_501_so101/perception/dataset_builder.py`)
- `DatasetValidationError(ValueError)`
- `DatasetValidationReport(frozen=True)`: `dataset_sha256: str`, `split_counts: Mapping[str, int]`, `scenario_counts: Mapping[str, Mapping[str, int]]`, `train_sessions: tuple[str, ...]`, `val_sessions: tuple[str, ...]`, `test_sessions: tuple[str, ...]`.
- `build_yolo_seg_dataset(...)`:
  - Takes explicit `train_sessions`, `val_sessions`, and `test_sessions` lists (never random frame-level splitting!).
  - Writes `train.txt` combining synthetic train images with real train images repeated `real_oversample_factor` times (avoiding file duplication on disk).
  - Writes `val.txt` and `test.txt` strictly from real held-out sessions, copies frozen `gt_poses.json` into `gt_test/`, writes `dataset.yaml` and `dataset_meta.json`, and immediately runs `validate_yolo_seg_dataset()`.
- `validate_yolo_seg_dataset(dataset_dir: Path) -> DatasetValidationReport` (fail-closed):
  1. **Zero session overlap:** Asserts `train_sessions`, `val_sessions`, and `test_sessions` are pairwise disjoint.
  2. **Zero background-plate leakage:** Asserts every synthetic sample's `background_session_id` (when real-composited) belongs strictly to `train_sessions` and never to `val_sessions` or `test_sessions`.
  3. **Human QA enforcement:** Asserts every real image in `val` and `test` has `reviewed == True` in `annotation_meta.json`.
  4. **Label & polygon integrity:** Every image in `train.txt` / `val.txt` / `test.txt` has a matching `.txt` label file; every line has `class_id == 0`, an even number `>= 6` of finite floats strictly in `[0.0, 1.0]`, and polygon area `>= min_visible_mask_area_px` (empty `.txt` allowed strictly for `EMPTY_DESK` frames).
  5. **Deterministic digest:** Computes `dataset_sha256` over sorted split file lists and label/image SHA-256 hashes.
- **CLI (`scripts/perception/build_yolo_dataset.py`):** Builds and validates the dataset and prints a scenario-by-split coverage table.

---

### 3.6 Local RTX 5070 Ti YOLO-seg Trainer & Stratified Evaluation Gate

#### A. Trainer Wrapper & Manifest Stamper (`src/rbe_501_so101/perception/yolo_trainer.py`)
- Lazy-imports `ultralytics.YOLO` behind an injectable `_YoloTrainBackend` protocol so unit tests verify every argument, fail-closed dataset check, and manifest artifact on CPU without installing `ultralytics`.
- Runs `validate_yolo_seg_dataset(dataset_dir)` **before** invoking training.
- Trains with `YoloTrainConfig` (explicitly enforcing `flipud=0.0` so oblique gravity orientation is never inverted, `overlap_mask=False`, `close_mosaic=20`, `imgsz=960`).
- Supports optional Stage-2 low-LR real-balanced fine-tuning (`stage2_enabled=True`) if Stage-1 flush-stack separation lags real `val` targets.
- Copies `best.pt` into `models/perception/<run_name>/weights/best.pt`, hashes `best.pt`, `camera_calibration.json`, and `physical_setup.json`, resolves current `git_commit`, and saves the verified **`manifest.json`** via `save_yolo_manifest()`.

#### B. Stratified Mask Evaluator & Gate (`src/rbe_501_so101/perception/yolo_eval.py`)
Pure NumPy + OpenCV scoring over predicted `tuple[ObjectMask, ...]` vs. GT masks (decoupled from Ultralytics so both YOLO-seg and Phase 2's SAM 3.1 baseline share one identical evaluator!):
- Matches predicted masks to GT masks per frame using exact Hungarian assignment on pairwise mask IoU (`core/matching.py` / pure-NumPy enumeration, since `N <= 8`).
- Computes:
  - Overall `mAP@50(M)` and `mAP@50-95(M)` (evaluated with `retina_masks=True`).
  - Per-bucket (`EMPTY_DESK`, `SINGLE_TABLETOP`, `SCATTERED_2_3`, `TOUCHING_PAIR`, `OFFSET_STACK_2/3`, `FLUSH_STACK_2/3`):
    - Instance recall, precision, exact count match rate (`pred_count == gt_count`), separation success rate (exact count AND all matched `IoU >= 0.50`), median & p10 matched mask IoU.
    - Under-segmentation / merged-stack rate (`pred_count < gt_count` with `max_mask_area > 1.45×` expected single-cube area — tracking how often Phase 2's composite merged-stack fallback would activate).
  - Empty-desk false-positive rate (`FP frames / empty frames`).
  - Inference latency (mean / p95 ms) and peak GPU VRAM (MB) on the RTX 5070 Ti.
- Evaluates pass/fail against `YoloEvalGateConfig`, writes `eval_report.json` (and updates `manifest.json` `val_metrics`), and exports annotated failure overlays under `models/perception/<run_name>/eval_failures/*.png`.
- **CLIs:** `scripts/perception/train_yolo_seg.py` and `scripts/perception/eval_yolo_seg.py`.

---

### 3.7 Optional Dependencies & `.gitignore`
- **`pyproject.toml`:**
  ```toml
  [project.optional-dependencies]
  vision = [
      "opencv-python==4.11.0.86",
  ]
  perception-ml = [
      "ultralytics>=8.3.0",
      "pyyaml>=6.0",
      "pillow>=10.0",
  ]
  ```
  *(SAM 3.1 / SAM 2.1 packages stay isolated in an optional `labeling` group or workstation-only install so runtime robot inference and CI stay lightweight.)*
- **`.gitignore`:**
  - Ignore `/data/datasets/`, `/data/raw_captures/`, `/models/perception/*/weights/*.pt`, and `/runs/` so large binary datasets and raw `.pt` weights never bloat Git, while permitting lightweight `manifest.json` and `eval_report.json` summaries to be tracked when desired.

---

## 4. TDD Slices, Verification Gates & Alternatives Considered

### 4.1 TDD Execution Order (5 Vertical Slices)

Write failing tests first for every slice, verify they fail, implement, and verify green:

| Slice | Tests Written First | Modules Implemented |
| :---: | :--- | :--- |
| **1-1: Manifest, Configs & V4L2 WB Lock** | `tests/test_phase1_manifest_and_configs.py` (manifest JSON round-trip, fail-closed `YoloManifestError` on tampered weights hash / wrong `undistorted` / wrong `class_names` / mismatched `YoloRoiRecipe` / excessive ROI drift, config range validation, `UsbCamera` WB setting + `verify_camera_locks` fail-closed test) | `perception/yolo_manifest.py`, `perception/dataset_config.py`, `perception/usb_camera.py`, `config.py` |
| **1-2: Synthetic Scenarios, Distortion-Matched Renderer & Polygon Export** | `tests/test_phase1_synthetic_generator.py` (scenario non-overlap & gravity-support invariants, flush-stack `|dx|,|dy|<=1.5 mm` & `|dyaw|<=3°` distribution, two-pass shadow compositing math, forward distortion remap identity + non-zero test, polygon-to-mask round-trip IoU `>= 0.98`, MuJoCo-vs-`cv2.projectPoints` `<1.0 px` projection invariant test skipped cleanly only if headless GL unavailable) | `perception/synthetic_scenarios.py`, `perception/synthetic_renderer.py`, `scripts/perception/generate_synthetic_cubes.py` |
| **1-3: Phone Witness GT Solver & Capture CLI** | `tests/test_phase1_witness_gt.py` (synthetic calibrated phone image projecting known back-face tags on tabletop + offset 2-cube + flush 3-cube stacks → asserts `solve_witness_cubes_world()` recovers `(cx, cy, z)` within `<0.5 mm` & yaw within `<0.5°`, rejects tilted/high-reproj/missing-anchor shots fail-closed, validates `WitnessGeometryChecks` and cross-camera wireframe rendering) | `perception/witness_gt.py`, `scripts/perception/capture_dataset.py` |
| **1-4: Mask Bootstrapper & Session-Disjoint Dataset Validator** | `tests/test_phase1_dataset_builder.py` (mocked `MaskBootstrapper` overlap resolution & YOLO `.txt` export, fail-closed rejection of overlapping `train`/`val`/`test` sessions, fail-closed rejection of `val`/`test` background plate leaked into synthetic `train`, fail-closed rejection of unreviewed `val`/`test` real frames, fail-closed invalid polygon rejection, deterministic `dataset_sha256`) | `perception/mask_bootstrap.py`, `perception/dataset_builder.py`, `scripts/perception/label_masks.py`, `scripts/perception/build_yolo_dataset.py` |
| **1-5: Trainer Wrapper, Stratified Gate Evaluator & Boundaries** | `tests/test_phase1_trainer_and_eval.py` (mocked Ultralytics trainer verifying `flipud=0.0`, `overlap_mask=False`, `imgsz=960`, pre-train validation hook, and valid `manifest.json` output; stratified evaluator scoring exact count, flush-stack merge failure, and empty-desk FP gating; `tests/test_architecture_boundaries.py` green) | `perception/yolo_trainer.py`, `perception/yolo_eval.py`, `scripts/perception/train_yolo_seg.py`, `scripts/perception/eval_yolo_seg.py`, `pyproject.toml`, `.gitignore` |

### 4.2 Phase 1 Verification Gates (All Must Pass Before Starting Phase 2)

1. **Automated code quality, architecture & unit test suite:**
   ```bash
   pytest
   pyright
   ruff check src tests scripts
   complexipy src/rbe_501_so101
   ```
2. **Synthetic visual sanity check (workstation RTX 5070 Ti):**
   ```bash
   python scripts/perception/generate_synthetic_cubes.py --num-samples 2000 --real-bg-dir data/raw_captures/empty_desk --train-sessions train_bg_01 --out-dir data/datasets/synth_v1
   ```
   Visually inspect `data/datasets/synth_v1/samples_grid.png` to confirm crisp polygon boundaries on flush-aligned 2- and 3-cube stacks, realistic table contact shadows, and zero Level-2 ROI clipping.
3. **Real capture, Phone Witness GT & leakage-free dataset validation:**
   - Calibrate phone witness camera via `scripts/calibration/camera.py --images ...` (RMS `< 1.0 px`).
   - Capture ~50–150 real C920s ROI frames across `>= 4` sessions (locked focus `50`, exposure, WB) + ~20–30 paired Phone Witness tagless GT test frames; inspect cross-camera GT wireframe overlays on front tagless C920s photos to confirm `<1–2 px` visual lock.
   - Bootstrap & review all real masks (`reviewed == True` on `val`/`test`) and run `scripts/perception/build_yolo_dataset.py` with zero validation errors.
4. **Local RTX 5070 Ti training & stratified held-out real `val` exit gate:**
   ```bash
   python scripts/perception/train_yolo_seg.py --dataset data/datasets/cubes_yolo_seg_v1 --out-dir models/perception/yolo11s_seg_960_v1
   python scripts/perception/eval_yolo_seg.py --model-dir models/perception/yolo11s_seg_960_v1 --dataset data/datasets/cubes_yolo_seg_v1 --split val
   ```
   Must pass all `YoloEvalGateConfig` thresholds on held-out real `val` sessions:
   - `mAP@50(M) >= 0.92`, `mAP@50-95(M) >= 0.72`, median matched mask IoU `>= 0.85`
   - Tabletop (isolated + touching) recall `>= 0.95` and precision `>= 0.95`
   - Stacked (offset + flush 2-/3-cube) instance separation rate `>= 0.85`
   - Empty-desk false-positive rate `<= 0.02`
   - `validate_yolo_manifest_for_runtime()` passes cleanly on `models/perception/yolo11s_seg_960_v1/`.
   *(Frozen `test` Phone-Witness GT split remains untouched during Phase 1 model selection and is evaluated once in Phase 2's offline perception ablation and recorded in `reports/findings/`.)*

### 4.3 Alternatives Considered

#### A. Tagless Ground-Truth Protocol: Phone Witness Camera vs. Hand-Flipping Cubes vs. Printable Grid/Jig
- **Hand-flipping tagged cubes upside down:** Rejected for 3D pose GT because lifting and flipping a 25.4 mm cube introduces `1–3 mm` XY and `2–5°` yaw human placement error (exceeding Phase 2's `<2.0 mm / <2.0°` metric), and a bottom tag alters stack height/friction. *(Orienting tags onto the hidden back vertical face is still used for training/val mask capture where 3D pose GT is not required.)*
- **Printable 1:1 grid / 3D-printed alignment jig:** Rejected for Phase 1 because no paper or 3D printer is currently available on site.
- **Selected — ChArUco-Calibrated Rear Phone Witness Camera:** Requires zero printing and zero touching of the cubes, reuses existing `scripts/calibration/camera.py --images`, already-printed ChArUco board, desk anchors `0` & `6`, and existing cube tags `1–3`, works for arbitrary offset and flush 3-cube stacks, and provides immediate cross-camera wireframe verification on the front tagless C920s image.

#### B. Raw Distorted Pixels (`undistorted: false`) vs. Live Undistortion (`undistorted: true`)
- **Alternative:** Undistort every live C920s frame before ROI cropping and zero `dist_coeffs`.
- **Why rejected:** Adds resampling blur to real 1-inch cube edges, risks silent double-undistortion bugs across `TagDetector` and `cube_cv.py::_CameraProjection` (which already handle `dist_coeffs` natively), and gives zero benefit when `camera_calibration.json` already has `dist_coeffs = [0, 0, 0, 0, 0]`. Applying optional forward distortion remap to synthetic renders keeps live frames untouched and stays distortion-consistent if a future lens calibration has non-zero distortion.

#### C. ROI Crop at `imgsz=960` vs. Full-Frame `640` or ROI `640`
- **Alternative:** Train on full `1920×1080` at `imgsz=640`, or ROI-cropped at `imgsz=640`.
- **Why rejected:** Full-frame `640` collapses a 25.4 mm cube to `~5.5–7.0` stride-4 prototype mask pixels; ROI `640` (`~9–11` mask px) still risks blurring 1–2 px flush-stack seams. ROI `960` (`~13–17` mask px) gives crisp mask edges for Phase 2's 3D silhouette fitter while running `<10 ms` per stationary frame on the RTX 5070 Ti.
