# Phase 1 Implementation Spec: ROI-Cropped Hybrid Dataset, Rear C920s Witness Tagless GT & Local YOLO-seg Training (5070 Ti)

> **Parent Roadmap:** [phased_implementation_plan.md](phased_implementation_plan.md)
> **Prerequisites:** [phase_0a_geometry_and_guardrails_spec.md](phase_0a_geometry_and_guardrails_spec.md) *(Phase 0A)* and [phase_0_core_and_wiring_spec.md](phase_0_core_and_wiring_spec.md) *(Phase 0B — `RoiTransform`, `SceneImage`, `ObjectMask`, `ObjectMaskDetector`, height-aware `project_workspace_mask`, `WORLD`-everywhere `PlanarLocalizer`, and `UsbObservationSource` must all be merged first.)*
> **Status:** Implementation-ready technical specification (TDD-first, local-first on workstation RTX 5070 Ti).
> **Scope Boundary:** Phase 1 builds the calibrated workspace-ROI synthetic + real dataset pipeline, the **Rear C920s Witness Camera** tagless ground-truth protocol (using a second identical Logitech C920s strictly as an offline metrology/evaluation camera, never fed into live perception), semi-automated SAM 3.1/2.1 mask bootstrapping & review tooling, strict session-disjoint dataset validation, local `yolo11s-seg` / `yolo11m-seg` training, and the immutable fail-closed `manifest.json` weight contract. Live `YoloCubeSegmenter` + occlusion-aware 3D silhouette fitting + live hardware stacking integration are scoped cleanly to **Phase 2**.

---

## 1. Current Issues & Scope

With Phase 0A and Phase 0B complete, the robot stack speaks one canonical `FrameId.WORLD` coordinate frame and exposes clean Layer-0 contracts (`SceneImage`, `RoiTransform`, `ObjectMask`, `ObjectMaskDetector`), but five perception-data and model gaps block tagless 3-cube stacking:

1. **Classical HSV cannot separate touching or stacked identical blue cubes.**
   `MultiColorCubeLocalizer` extracts one external contour per color range. Two touching or stacked identical 25.4 mm blue cubes fuse into a single blue blob, causing silhouette IoU failure or severe XY/height error.
2. **Full-frame `1920×1080` YOLO-seg input collapses mask resolution on 1-inch cubes.**
   On the fixed oblique front C920s (`fx ≈ 1510.7`, `fy ≈ 1502.9`, `cx ≈ 949.0`, `cy ≈ 579.5`, camera at `~[0.340, -0.415, 0.345] m` in robot base), a 25.4 mm cube spans only `~65–85 px` in the raw `1920×1080` frame. Downscaling the full frame to `imgsz=640` shrinks each cube to `~22–28 px` — only **`~5.5–7.0` stride-4 YOLO prototype mask pixels** — destroying corner precision and blurring the 1–2 px seam between flush-aligned stacked cubes.
   By contrast, cropping to the calibrated height-aware workspace ROI (`project_workspace_mask(max_stack_height=3)` + `24 px` pad → `~1209×1054` px) and training at **`imgsz=960`** increases each cube to `~52–67 px` (**`~13–17` prototype pixels at `mask_ratio=4`, or `~26–34` at `mask_ratio=2`**) while keeping RTX 5070 Ti inference fast (`<15 ms`).
3. **No calibrated synthetic + real hybrid dataset exists for identical blue 2- and 3-cube stacks.**
   Standard MuJoCo `mjGEOM_BOX` cubes stacked flush (`dx = dy = dyaw = 0`) share coplanar vertical faces with zero visual seam, and naive foreground pasting onto desk photos loses both table contact shadows and inter-cube seam shading. Meanwhile, `UsbCamera` locks manual focus (`50`) and optional exposure, but does not yet enforce `cv2.CAP_V4L2`, warmup draining before readback, manual **white balance (`wb_temperature`)**, or fail-closed lock verification in dataset capture metadata.
4. **No sub-millimeter, zero-touch physical ground-truth test set exists for tagless real photos.**
   Hand-flipping tagged cubes upside down introduces `1–3 mm / 2–5°` placement error (larger than Phase 2's `<2.0 mm / <2.0°` accuracy target), and smartphones suffer from voice-coil focus breathing, OIS principal-point drift, and manual JPEG-transfer pairing friction. A second fixed **Logitech C920s** mounted behind the desk (`~55–65 cm` away, opposite viewing angle) gives rigid, repeatable V4L2 calibration, one-keypress paired raw capture, and reusable second-angle evaluation/video through Phases 2–5.
5. **No immutable fail-closed model manifest or leakage-proof split contract protects Phase 2 inference.**
   Without a sidecar `manifest.json` binding `weights/best.pt` to its exact ROI recipe, `imgsz`, `undistorted` policy, class list, camera calibration SHA-256, and dataset SHA-256 — and without automated session/background-plate leakage checks — a mismatched crop or leaked validation photo can silently invalidate both live runs and academic benchmarks.

---

## 2. Proposed Design

Following Section 7 of [phased_implementation_plan.md](phased_implementation_plan.md) (*Production Robotics Guardrails*), Phase 1 introduces six modular Layer-2 components under `src/rbe_501_so101/perception/` plus thin CLI entrypoints under `scripts/perception/` — keeping `core/` strictly pure Python + NumPy and `perception/` strictly within `ALLOWED_LAYER_IMPORTS["perception"] = {"core", "config"}`:

```mermaid
flowchart TB
    subgraph Calib["Calibrated Physical Priors (Single Source of Truth)"]
        PS["configs/vision/physical_setup.json\ndata/calibration/camera_calibration.json\ndata/calibration/witness_c920s_calibration.json"]
        ROI["Height-Aware Workspace ROI\nproject_workspace_mask(max_stack_height=3)\n-> RoiTransform (~1209x1054)"]
    end

    subgraph Synth["Synthetic Branch (Distortion-Matched MuJoCo)"]
        BG["Real Empty-Desk Backgrounds\n(Train Sessions Only)"]
        MJ["perception/synthetic_renderer.py\nExact MjsCamera + Body-ID Seg Masks\n+ Pose-Locked Two-Pass Shadows + Dist Remap"]
        SYN_DS["1,500–3,000 ROI Crops\nExact MuJoCo Instance Polygons\n(45% Stacked · 20% Flush-Aligned)"]
    end

    subgraph Real["Real Branch (Locked Front C920s + Rear C920s Witness)"]
        CAP["scripts/perception/capture_dataset.py\nLocked V4L2 Focus, Exposure, WB\nBare Cubes (train/val) + Dual-C920s Sequential GT"]
        WIT["perception/witness_gt.py\nChArUco-Calibrated Rear C920s Witness\nStrict Anchors 0 & 6 + Dual-IPPE Upright Solver\n+ Quantitative Cross-Camera Mask IoU Gate"]
        LAB["perception/mask_bootstrap.py\nSAM 3.1 ('blue cube') -> SAM 2.1 -> Manual\n+ Interactive OpenCV Review CLI"]
    end

    subgraph Train["Validation, Local 5070 Ti Training & Manifest Contract"]
        BLD["perception/dataset_builder.py\nSession-Disjoint & BG-Leakage Validator\n+ Bucket Floor Checks + dataset_sha256"]
        TRN["perception/yolo_trainer.py\nyolo11s/m-seg @ imgsz=960, mask_ratio=2\n(Stage-1 Hybrid -> Optional Stage-2 Real FT)"]
        MAN["models/perception/<run>/\nweights/best.pt + immutable manifest.json\n(Fail-Closed Runtime Contract)"]
        EVL["perception/yolo_eval.py\nStratified Gate: Tabletop / Offset Stack /\nFlush Stack / Boundary Error / Empty & Distractors"]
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
1. **Distortion Policy (`undistorted: false`):** Raw front-C920s pixels are cropped without resampling (matching existing `CameraFrame`, `TagDetector`, and `cube_cv.py::_CameraProjection`). Synthetic MuJoCo pinhole renders apply full-frame forward lens distortion via `cv2.remap` (using `cv2.undistortPoints(..., P=K)`) **before** ROI cropping whenever `np.any(dist_coeffs != 0)` (zero-cost identity fast path under zero-distortion calibration).
2. **Canonical ROI & Resolution (`max_stack_height=3`, `roi_pad_px=24`, `imgsz=960`, `mask_ratio=2`):** Both synthetic and real pipelines compute `RoiTransform` via `project_workspace_mask(..., max_stack_height=3)` + `workspace_roi_transform(..., pad_px=24)`. Training defaults to `yolo11s-seg` at `imgsz=960` with `mask_ratio=2` (2× prototype resolution on the 16 GB RTX 5070 Ti for crisp 1–2 px flush-stack seams; `mask_ratio=4`, `imgsz=640`, and `yolo11m-seg` supported via config for ablation).
3. **Pose-Locked Two-Pass Shadow Compositing + Body-ID Masks + Seam Realism:**
   - Synthetic scenes configure `MjsCamera` via `(resolution, focal_pixel, principal_pixel)` (without redundant `sensor_size`) and are verified to `<1.0 px` against `cv2.projectPoints`.
   - Instance masks are extracted by **body ID** (`model.geom_bodyid[objid] == cube_body_id`) so primary box + micro-bevel seam geoms stay intact inside every polygon.
   - When compositing onto `train`-session real empty-desk photos (~80% of samples), the MuJoCo camera stays locked to that photo's recorded `world_from_camera` (or warps `bg_real` via matching homography `K @ dR @ K^-1`) so synthetic cubes never float relative to desk perspective/anchors; full 6-DOF camera pose jitter is applied freely on the ~20% pure-MuJoCo scenes.
4. **Zero-Touch Physical GT Protocol (Second Identical Logitech C920s Rear Witness Camera):**
   - **Training, validation, and all live robot runs use 100% bare tagless blue cubes** (zero tags or tape anywhere on the cubes — eliminating any risk of white-border or tape cues leaking into training/val images).
   - **Only the frozen ~20–30 frame offline GT test split** uses back-face AprilTags (`1`, `2`, `3`) facing *away* from the front C920s, viewed by a **second identical Logitech C920s** rigidly mounted behind the desk (`~55–65 cm` away, opposite oblique viewing angle) so both desk anchors `0` & `6` (43.3 cm apart diagonally) and all 3 cubes stay cleanly in frame.
   - The rear C920s is pinned deterministically by Linux USB port path (`/dev/v4l/by-path/...`, preventing `/dev/video*` swaps between two identical C920s webcams), calibrated once with locked manual V4L2 focus/exposure/WB using existing `scripts/calibration/camera.py --device <witness-dev> --intrinsics --focus <val> --out data/calibration/witness_c920s_calibration.json`, and captured **sequentially** with the front C920s on stationary scenes (avoiding dual-1080p MJPG USB hub bandwidth contention).
   - The rear C920s is strictly an **offline metrology and evaluation camera** (never consumed by live runtime perception), keeping Phase 2–5 monocular benchmarks apples-to-apples while providing a permanent second viewing angle for live failure-mode video and post-stack measurement in Phases 2–5.
   - `witness_gt.py` fails closed unless **both** anchors `0` & `6` are detected with tight consistency (`<= 4 mm`, `<= 1.0°`) and joint anchor reprojection RMSE (`<= 1.5 px`), evaluates **both** IPPE planar candidates to pick the upright-consistent normal (eliminating IPPE flip drops), snaps in-plane tag roll to the nearest `90°` multiple, refines `(cx, cy, yaw)` via pure-NumPy Gauss-Newton, normalizes cube yaw modulo `90°`, and runs an **automated quantitative cross-camera mask IoU check (`>= 0.85`)** comparing the projected 3D GT silhouette on the front tagless C920s image against the reviewed front-camera mask.
5. **Fail-Closed Dataset & Immutable Weight Contracts:** Pre-training validation enforces pairwise-disjoint `session_id` splits, zero background-plate leakage from `val`/`test` into synthetic `train`, minimum real bucket sample floors (including `>= 50` real empty/distractor frames in `val`), `reviewed == True` on all `val`/`test` real labels, valid normalized `[0, 1]` polygons, and deterministic `dataset_sha256`. Post-training packaging stamps an **immutable** `manifest.json` validated fail-closed by Phase 2 at load time, while evaluation metrics live in a separate typed `eval_report.json`.

---

## 3. Implementation Details

All new code adheres strictly to `AGENTS.md`: Python 3.12+ syntax, frozen dataclasses / `StrEnum`s, class & function docstrings, functions `<25` lines, `ruff` McCabe complexity `<= 10`, `complexipy <= 10`, `pyright` standard mode (adding all new Phase 1 `perception/` modules to `[tool.pyright] include` in `pyproject.toml`), zero magic numbers, and `tests/test_architecture_boundaries.py` green.

### 3.1 Immutable Manifest Contract, Typed Configs & V4L2 Lock Enforcement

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
- `YoloModelManifest(frozen=True, slots=True)` *(immutable once written by trainer; evaluation results live separately in `eval_report.json`)*:
  - `schema: int = YOLO_MANIFEST_SCHEMA_VERSION`
  - `model_variant: str` *(e.g., `"yolo11s-seg"`, `"yolo11m-seg"`)*
  - `weights_relpath: str = "weights/best.pt"`
  - `weights_sha256: str`
  - `class_names: tuple[str, ...] = ("cube",)`
  - `imgsz: int = 960`
  - `mask_ratio: int = 2`
  - `undistorted: bool = False`
  - `roi_recipe: YoloRoiRecipe`
  - `nominal_roi_xyxy: tuple[int, int, int, int]` *(canonical `[x0, y0, x1, y1]`)*
  - `full_resolution_wh: tuple[int, int] = (1920, 1080)`
  - `camera_calibration_sha256: str`
  - `physical_setup_sha256: str`
  - `dataset_name: str`
  - `dataset_sha256: str`
  - `git_commit: str = ""`
- Repository & validation helpers:
  - `sha256_file(path: Path) -> str`
  - `save_yolo_manifest(manifest: YoloModelManifest, model_dir: Path) -> Path`
  - `load_yolo_manifest(model_dir: Path) -> YoloModelManifest`
  - `validate_yolo_manifest_for_runtime(manifest: YoloModelManifest, model_dir: Path, *, expected_roi_recipe: YoloRoiRecipe, expected_full_wh: tuple[int, int], expected_undistorted: bool = False, runtime_roi: RoiTransform | None = None, max_roi_drift_px: int = 48) -> Path`:
    - Verifies `schema == 1`, `class_names == ("cube",)`, `weights_path.is_file()`, `sha256_file(weights_path) == manifest.weights_sha256`, `manifest.undistorted == expected_undistorted`, `manifest.full_resolution_wh == expected_full_wh`, `manifest.roi_recipe.matches(expected_roi_recipe)`, and (when `runtime_roi` is passed) `max(|runtime_xyxy - nominal_xyxy|) <= max_roi_drift_px`. Returns verified `weights_path` or raises `YoloManifestError`.

#### B. Typed Phase 1 Configs (`src/rbe_501_so101/perception/dataset_config.py`)
All tunable constants live in validated frozen dataclasses (zero magic numbers):
- `ScenarioBucket(StrEnum)`: `EMPTY_DESK`, `HARD_NEGATIVE_DISTRACTOR`, `SINGLE_TABLETOP`, `SCATTERED_2_3`, `TOUCHING_PAIR`, `OFFSET_STACK_2`, `FLUSH_STACK_2`, `OFFSET_STACK_3`, `FLUSH_STACK_3`.
- `SyntheticRenderConfig(frozen=True, slots=True)`:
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
    *(Total: **45% stacked**, **20% explicitly flush-aligned**, **15% touching pairs**, **5% empty-desk hard negatives**; real hard-negative distractors are captured directly on the physical desk.)*
  - `flush_xy_max_m: float = 0.0015`, `flush_yaw_max_deg: float = 3.0`
  - `offset_xy_range_m: tuple[float, float] = (0.0015, 0.0075)`, `offset_yaw_range_deg: tuple[float, float] = (3.0, 45.0)`
  - `touching_gap_range_m: tuple[float, float] = (0.0002, 0.008)`
  - `min_separated_center_dist_m: float = 0.042`
  - `camera_pos_jitter_m: float = 0.003`, `camera_rot_jitter_deg: float = 0.8` *(applied freely on pure-MuJoCo backgrounds; real-composited frames either stay pose-locked or homography-warp `bg_real`)*
  - `seam_crevice_height_range_m: tuple[float, float] = (0.0002, 0.0006)`
  - `seam_bevel_inset_m: float = 0.0004`
  - `real_bg_probability: float = 0.80`
  - `shadow_ratio_clip: tuple[float, float] = (0.25, 1.05)`
  - `cube_rgb_base: tuple[float, float, float] = (0.14, 0.34, 0.78)`, `cube_rgb_jitter: float = 0.08`
  - `jpeg_quality_range: tuple[int, int] = (75, 98)`, `blur_sigma_max: float = 0.8`, `sensor_noise_std_max: float = 4.0`
  - `min_visible_mask_area_px: int = 120`, `polygon_epsilon_frac: float = 0.002`
- `CameraLockConfig(frozen=True, slots=True)`:
  - `focus: int = 50`, `exposure: int | None = None`, `wb_temperature: int | None = None`
  - `warmup_frames: int = 8` *(drained before V4L2 property readback so C920s firmware commits manual settings)*
  - `focus_tol: int = 1`, `exposure_tol: float = 2.0`, `wb_tol: float = 50.0`
  - `require_manual_exposure_and_wb: bool = True` *(enforced by dataset capture CLI; loaded from `camera_lock.json`)*
- `WitnessCameraConfig(frozen=True, slots=True)`:
  - `device: str = "/dev/v4l/by-path/..."` *(explicit port-stable V4L2 path distinguishing rear C920s from front C920s)*
  - `calibration_path: Path = Path("data/calibration/witness_c920s_calibration.json")`
  - `lock: CameraLockConfig = CameraLockConfig(focus=50)`
  - `burst_frames: int = 5`
  - `sequential_capture: bool = True` *(close/idle front stream before opening rear stream on stationary scenes to avoid dual-1080p MJPG USB hub contention)*
- `WitnessGtConfig(frozen=True, slots=True)`:
  - `back_tag_size_m: float = 0.020` *(configurable — e.g. `0.015–0.016 m` if smaller tags are printed for extra blue border margin)*
  - `cube_side_m: float = PHYSICAL_CUBE_SIDE_M`
  - `tag_thickness_m: float = 0.0002`
  - `cube_tag_ids: tuple[int, ...] = (1, 2, 3)`
  - `required_anchor_ids: tuple[int, int] = (0, 6)`
  - `max_anchor_consistency_m: float = 0.004` *(strict metrology gate, much tighter than runtime's 15 mm)*
  - `max_anchor_consistency_deg: float = 1.0`
  - `max_anchor_reprojection_px: float = 1.5`
  - `tag_face_offsets_m: Mapping[int, tuple[float, float]] = field(default_factory=dict)`
  - `max_reprojection_px: float = 1.5`
  - `max_normal_tilt_deg: float = 12.0`
  - `min_cross_camera_mask_iou: float = 0.85` *(automated consistency gate against reviewed front C920s masks)*
  - `max_stack_height: int = 3`
  - `gn_max_iters: int = 10`, `gn_step_tol: float = 1e-7`
- `DatasetSplitFloors(frozen=True, slots=True)`:
  - `min_val_empty_and_distractor_frames: int = 50` *(statistically supports measuring `<= 0.02` FP rate)*
  - `min_val_tabletop_frames: int = 20`
  - `min_val_offset_stack_frames: int = 15`
  - `min_val_flush_stack_frames: int = 15`
- `YoloTrainConfig(frozen=True, slots=True)`:
  - `model_variant: str = "yolo11s-seg"`
  - `imgsz: int = 960`, `mask_ratio: int = 2`
  - `epochs: int = 100`, `patience: int = 25`, `batch: int = 8`, `lr0: float = 0.005`, `workers: int = 4`, `device: str = "0"`, `seed: int = 42`
  - Safe fixed-oblique-tabletop augmentations: `fliplr: float = 0.5`, `flipud: float = 0.0`, `degrees: float = 3.0`, `translate: float = 0.05`, `scale: float = 0.15`, `mosaic: float = 0.0` *(default off on fixed calibrated camera; ablate `0.3` via config)*, `close_mosaic: int = 20`, `mixup: float = 0.0`, `copy_paste: float = 0.0`, `hsv_h: float = 0.015`, `hsv_s: float = 0.4`, `hsv_v: float = 0.4`, `overlap_mask: bool = False`
  - **Stage-2 Real-Heavy Fine-Tune (default enabled; avoids fragile duplicate lines in `train.txt`):** `stage2_enabled: bool = True`, `stage2_epochs: int = 30`, `stage2_lr0: float = 2e-4`, `stage2_real_fraction: float = 0.70` *(built with unique file paths via deterministic synthetic subsampling alongside all real train frames, never duplicate lines in `train.txt`)*
- `YoloEvalGateConfig(frozen=True, slots=True)`:
  - `conf_threshold: float = 0.35`, `iou_match_threshold: float = 0.50`, `nms_iou: float = 0.55`
  - `min_map50_mask: float = 0.92`
  - `min_map50_95_mask: float = 0.72`
  - `min_median_mask_iou: float = 0.85`
  - `max_median_boundary_err_px: float = 1.5` *(guards silhouette corner/edge precision for Phase 2 3D fitting)*
  - `min_tabletop_recall: float = 0.95`, `min_tabletop_precision: float = 0.95`
  - `min_offset_stack_separation_rate: float = 0.90`
  - `min_flush_stack_separation_rate: float = 0.80` *(gated independently from offset stacks!)*
  - `max_empty_desk_fp_rate: float = 0.02` *(measured across `EMPTY_DESK` + `HARD_NEGATIVE_DISTRACTOR`)*

#### C. Manual White-Balance Lock & V4L2 Enforcement in `UsbCamera` (`perception/usb_camera.py`, `config.py`)
- Extend `UsbCamera.__init__` with optional backward-compatible `wb_temperature: int | None = None`, `device: int | str` *(accepting stable `/dev/v4l/by-path/...` strings)*, and `warmup_frames: int = 0`:
  - When `wb_temperature is not None`, sets `CAP_PROP_AUTO_WB = 0` and `CAP_PROP_WB_TEMPERATURE = wb_temperature`.
  - When `warmup_frames > 0`, drains `warmup_frames` reads so C920s V4L2 firmware commits manual focus, exposure, and white balance before readback.
- Add `"auto_wb"` to `UsbCamera.read_camera_settings()`.
- Add `verify_camera_locks(readback: Mapping[str, float | int | str], lock: CameraLockConfig) -> None` raising `OSError` if manual focus, exposure, or white balance failed to stick (or if `require_manual_exposure_and_wb=True` and either value is `None` or still auto). Dataset capture always opens `UsbCamera` with `backend=cv2.CAP_V4L2`.
- Add optional `camera_wb_temperature: int | None = None` to `PhysicalEnvironmentConfig`.

---

### 3.2 Height-Aware ROI & Distortion-Matched MuJoCo Synthetic Generator

#### A. Stratified 3D Scene Sampler (`src/rbe_501_so101/perception/synthetic_scenarios.py`)
Pure NumPy + `core` + `config` (no OpenGL needed, 100% deterministic under `np.random.Generator`):
- `SyntheticCubePlacement(frozen=True, slots=True)`: `object_id: str`, `xyz_world_m: np.ndarray`, `yaw_rad: float`, `stack_level: int`, `side_m: float`.
- `SyntheticSceneSample(frozen=True, slots=True)`: `sample_id: str`, `bucket: ScenarioBucket`, `cubes: tuple[SyntheticCubePlacement, ...]`, `arm_qpos_rad: np.ndarray`, `camera_world_pose: Pose`, `use_real_bg: bool`.
- Samples cube placements strictly inside the reachable polar workspace centered on `pan_world_xy` (`r ∈ [workspace_r_min_m, workspace_r_max_m]`, `az ∈ [-workspace_az_limit_deg, +workspace_az_limit_deg]`):
  - Guarantees **zero 3D AABB/OBB interpenetration** on the table (`min_separated_center_dist_m` for scattered cubes; `side_m + gap` with `gap ∈ touching_gap_range_m` for touching pairs).
  - Guarantees **physical gravity support** for every `stack_level > 0` (`z = table_z_world_m + (level + 0.5) * side_m`, resting on `level - 1` within `flush_xy_max_m` / `flush_yaw_max_deg` for flush stacks or `offset_xy_range_m` / `offset_yaw_range_deg` for offset stacks).
  - Applies full 6-DOF `world_from_camera` jitter (`±camera_pos_jitter_m`, `±camera_rot_jitter_deg`) on pure-MuJoCo scenes, and keeps real-background-composited scenes **pose-locked** to the selected real empty-desk background's recorded `world_from_camera` (or applies matching pure-rotation homography warp to `bg_real`).
  - Jitters the parked SO-101 arm around `SkillConfig.observation_deg` (`±5°` per joint).

#### B. Calibrated MuJoCo Renderer & Two-Pass Shadow Compositor (`src/rbe_501_so101/perception/synthetic_renderer.py`)
Layer 2 (`mujoco`, `cv2`, `numpy`, `core`, `config`, `perception` — zero `backends/` import):
1. **Exact Calibrated `MjsCamera` Setup & Body-ID Segmentation:**
   - Loads `models/so101/so101.xml` via `mujoco.MjSpec.from_file(...)`.
   - Raises `spec.visual.global_.offwidth = cal.width` (`1920`) and `offheight = cal.height` (`1080`).
   - Shifts `table_top` to `table_z_world_m`, parks legacy `cube`, and adds 3 free-positioned visual cube bodies (`cube_0..2`, `side_m = 0.0254 m`).
   - To reproduce real-world flush-stack seams, each cube body carries its primary box geom plus an optional subtle top/bottom micro-bevel seam trim (`0.2–0.6 mm` darker recessed lip, randomized per sample).
   - Configures `MjsCamera` from OpenCV `K` (`fx, fy, cx, cy`) and `world_from_camera` (`R_cv`) using pixel intrinsics only (no redundant `sensor_size`):
     - `R_mj = [R_cv[:, 0], -R_cv[:, 1], -R_cv[:, 2]]` → `cam.quat = mju_mat2Quat(R_mj)`.
     - `cam.resolution = [W, H]`, `cam.focal_pixel = [fx, fy]`, `cam.principal_pixel = [W/2 - cx, cy - H/2]` *(exact convention verified to `<1.0 px` against `cv2.projectPoints` in our Slice 1-2 invariant test)*.
2. **Two-Pass Shadow Compositing (`composite_with_shadows`):**
   - Pass 1 (cubes parked out of view): renders `rgb_empty` + `seg_empty`.
   - Pass 2 (cubes placed at `sample.cubes`): renders `rgb_scene` + `seg_scene` (`enable_segmentation_rendering()`).
   - Extracts exact per-cube binary masks by **body ID**: `(seg_scene[:, :, 1] == mjOBJ_GEOM) & (geom_to_body[seg_scene[:, :, 0]] == cube_body_id)` — guaranteeing primary + micro-bevel geoms are unified into one pixel-accurate mask.
   - When compositing onto a `train`-session real empty-desk photo `bg_real` (~80% of samples):
     - Computes `shadow_ratio = np.clip(rgb_scene.astype(f32) / np.maximum(rgb_empty.astype(f32), 1.0), *shadow_ratio_clip)` on table pixels (`seg_scene == table_geom_id`).
     - Multiplies `bg_real * shadow_ratio` outside `cube_union_mask` (transferring realistic directional contact shadows onto the real wood desk) and blends `rgb_scene` inside `cube_union_mask` with 1-px anti-aliased alpha feathering + subtle color-temperature match to `bg_real`.
   - Applies photometric domain randomization: lighting direction/intensity, blue cube albedo/specularity jitter, mild Gaussian blur, additive sensor noise, and JPEG recompression artifacts.
3. **Full-Frame Distortion Matching (`apply_forward_distortion`):**
   - Runs on the **full `1920×1080` frame before ROI cropping** (so radial distortion stays centered at `(cx, cy)`):
     - If `np.any(cal.distortion != 0.0)`: builds pixel remap `(map_x, map_y)` mapping distorted output pixels `(u_d, v_d)` via `cv2.undistortPoints(..., K, dist, P=K)` back to undistorted pinhole pixel coordinates `(u_u, v_u)`, applying `cv2.remap(..., INTER_LINEAR)` to RGB and `cv2.remap(..., INTER_NEAREST)` to the integer instance-ID mask.
     - If `np.all(cal.distortion == 0.0)`: fast-path zero-copy no-op.
4. **Height-Aware ROI Crop & Polygon Export:**
   - Computes `ws_mask = project_workspace_mask(frame, sample.camera_world_pose, table_z_world_m, side_m, cv_cfg, env_cfg, pan_xy=pan_world_xy, max_stack_height=roi_recipe.max_stack_height)` and `roi = workspace_roi_transform(ws_mask, pad_px=roi_recipe.roi_pad_px)`.
   - Crops RGB and each visible cube mask (`area >= min_visible_mask_area_px`) to `roi`, converts each mask to a closed normalized YOLO-seg polygon (`class_id = 0`, `[x1 y1 x2 y2 ...]` in `[0, 1]`), and records sample provenance (`sample_id`, `bucket`, `background_session_id`, `roi_transform`, `cubes` GT poses in `WORLD`).
- **CLI (`scripts/perception/generate_synthetic_cubes.py`):** Supports `--num-samples`, `--real-bg-dir`, `--train-sessions`, `--out-dir`, `--seed`, writes `samples_grid.png` (4×4 visual montage with GT polygon overlays), and optionally takes `--real-flush-dir` to emit `seam_comparison_grid.png` placing real flush-stack crops directly beside synthetic flush-stack crops to verify seam realism visually.

---

### 3.3 Real Oblique Capture, Locked V4L2 & Rear C920s Witness GT Protocol

#### A. Rear C920s Witness Camera Setup & Upright Back-Face GT Solver (`src/rbe_501_so101/perception/witness_gt.py`)
Uses a **second identical Logitech C920s** mounted rigidly behind the desk (`~55–65 cm` away, opposite oblique angle) strictly as an offline ground-truth / evaluation witness camera:

1. **One-Time Hardware Pinning & Calibration (Reuses Existing CLI):**
   - Identify each camera's stable Linux USB port path via `ls -l /dev/v4l/by-path/` (e.g., front C920s vs. rear witness C920s; plug into separate USB root ports if streaming simultaneously, though stationary GT capture runs sequentially by default).
   - Mount the rear C920s `~55–65 cm` behind the workspace at a `~35–45°` oblique angle so **both desk anchors `0` & `6`** (43.3 cm diagonal span) and all 3 cubes sit cleanly in frame without arm occlusion.
   - Sweep focus and calibrate intrinsics once with existing `scripts/calibration/camera.py`:
     ```bash
     python scripts/calibration/camera.py --device /dev/v4l/by-path/<rear-port>-video-index0 --sweep-focus
     python scripts/calibration/camera.py --device /dev/v4l/by-path/<rear-port>-video-index0 --intrinsics --focus 50 --out data/calibration/witness_c920s_calibration.json --device-name "Rear Witness C920s"
     ```
   - Lock rear C920s exposure & white balance into `configs/vision/witness_camera_lock.json` via `capture_dataset.py --mode lock-camera`.
2. **Simultaneous Paired Stationary GT Capture (`test` Split Only):**
   - *Important separation:* All `train`/`val` captures and all live robot trials use **100% bare tagless cubes**. Only the frozen ~20–30 frame `test` GT split temporarily places AprilTags (`1`, `2`, `3`) on the **back vertical face** of each cube (facing away from the front C920s).
   - *Physical tag-margin check (run once on 1 flush 2-cube stack before full capture):* Because a 20 mm `36h11` black square + 2.5 mm white border spans `25.0 mm` on a `25.4 mm` face (`0.2 mm` margin), verify on one test stack that (a) zero white border peeks into the front C920s view and (b) the rear C920s reliably detects the bottom tag under a flush upper cube; if needed, configure `back_tag_size_m` to `0.015–0.016 m` with smaller printed tags.
   - One keypress in `capture_dataset.py --mode capture-witness-gt` captures a stationary 5-frame burst from the **front C920s** (bare blue faces + median `world_from_front_c920s` via anchors `0` & `6` + raw `1920×1080` PNG + cropped ROI PNG), closes/idles the front stream, and immediately captures a stationary 5-frame burst from the **rear C920s witness** (anchors `0` & `6` + hidden back-face tags `1–3` + median `world_from_witness_c920s`).
3. **Constrained 3-DOF Upright Vertical-Face Tag Solver (`solve_witness_cubes_world`):**
   - Calls `mount_from_witness, anchor_ids = anchor_camera(witness_frame, measured, tight_loc_cfg, mode="joint")` (using `WitnessGtConfig.max_anchor_consistency_m = 0.004` and `max_anchor_consistency_deg = 1.0`).
   - **Fails closed unless BOTH anchors `0` and `6` are present** (`set(anchor_ids) == set(cfg.required_anchor_ids)`) and **joint anchor corner reprojection RMSE `<= cfg.max_anchor_reprojection_px` (`1.5 px`)**.
   - Converts once: `world_from_witness = converter.to_world(FramePose(FrameId.ROBOT_MOUNT, mount_from_witness)).pose`.
   - For each detected back-face tag `tid ∈ cfg.cube_tag_ids`:
     - Evaluates **both** planar solutions from `cv2.solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE)` in `WORLD`, selecting the candidate whose outward tag normal `world_from_tag.matrix[:3, 2]` is closest to horizontal (avoiding false rejections from IPPE planar flips!). Rejects fail-closed if even the best candidate tilts more than `max_normal_tilt_deg` (`12°`) from horizontal.
     - Snaps the tag's in-plane roll around its outward normal to the nearest `90°` multiple (`0°/90°/180°/270°`) so taped tag orientation cannot corrupt corner correspondence or `tag_face_offsets_m`.
     - Infers discrete `stack_level = clamp(round((tag_z - (table_z_world_m + 0.5 * side_m)) / side_m), 0, max_stack_height - 1)` and fixes upright center height `cz = table_z_world_m + (stack_level + 0.5) * side_m`.
     - Initializes `(cx, cy, yaw)` from `world_from_tag` shifted inward by `-(side_m / 2 + tag_thickness_m)` along horizontal normal `n_xy` (compensating for optional `tag_face_offsets_m[tid]`).
     - Refines `(cx, cy, yaw)` via **pure-NumPy Gauss-Newton** (8 pixel residuals from the 4 corners, 3 unknowns, central-diff Jacobian, `<= 10` iterations) minimizing 2D reprojection error onto `witness_frame` through `cv2.projectPoints`.
     - Rejects if refined corner reprojection RMSE exceeds `max_reprojection_px` (`1.5 px`).
     - Stores both canonical `yaw_rad` and `yaw_mod90_rad` (`[-π/4, +π/4)`) for Phase 2 symmetric tagless evaluation.
   - Computes **geometric-invariant diagnostics** (`WitnessGeometryChecks`):
     - For any touching pair (`dist_xy < 1.2 * side_m`): records `abs(dist_xy - side_m) * 1000` (mm).
     - For any stacked pair (`level_diff == 1`, `dist_xy < 0.75 * side_m`): records `xy_offset_mm` and verifies physical support exists underneath.
   - **Cross-Camera Visual & Quantitative Mask-IoU Verification (`verify_witness_cross_camera`):**
     - Projects every solved `WORLD` cube wireframe onto **both** the rear witness C920s image and the front tagless C920s image (via `CameraProjection` from `perception/overlay.py`) and saves side-by-side verification PNGs.
     - When reviewed front-camera masks are available, projects the solved 3D GT cube silhouettes onto the front C920s frame and asserts per-cube **cross-camera mask IoU `>= min_cross_camera_mask_iou` (`0.85`)** — automatically catching any subtle calibration drift or anchor misregistration before freezing `gt_poses.json`.

#### B. Real Dataset & Dual-C920s Witness Capture CLI (`scripts/perception/capture_dataset.py`)
Camera-only (never imports hardware motor bus or moves the arm); three modes:
1. `--mode lock-camera --device <v4l-path> --out <lock-json>`: live `CAP_V4L2` C920s preview with histogram & V4L2 focus/exposure/WB lock verification (draining warmup frames before readback), writing `configs/vision/camera_lock.json` (or `witness_camera_lock.json`).
2. `--mode capture --session <id> --lighting <label> --scenario <bucket> --lock-config configs/vision/camera_lock.json`: captures **100% bare tagless cubes** (plus `EMPTY_DESK` and `HARD_NEGATIVE_DISTRACTOR` frames with non-cube desk clutter/glare/arm shifts); verifies V4L2 locks fail-closed, registers `world_from_camera` via anchors `0` & `6`, computes height-aware `RoiTransform`, saves lossless raw `1920×1080` PNG + cropped ROI PNG + per-frame provenance JSON (`session_id`, `lighting`, `scenario`, `camera_settings_readback`, `world_from_camera_4x4`, `roi_transform`, `anchor_ids`).
3. `--mode capture-witness-gt --session <id> --front-device <path> --witness-device <path> --front-lock <json> --witness-lock <json> --witness-cal <json>`: performs one-keypress sequential dual-C920s burst capture, runs `solve_witness_cubes_world()` live on the spot (immediately alerting if anchor consistency, reprojection, or tag detection fails so you can retake right away!), writes `gt_poses.json`, and saves paired front+rear wireframe overlays.

---

### 3.4 Semi-Automated Mask Bootstrapping & Interactive Review

#### A. `MaskBootstrapper` Protocol & Polygon Helpers (`src/rbe_501_so101/perception/mask_bootstrap.py`)
- `PointPrompt(frozen=True, slots=True)`: `x: float`, `y: float`, `is_positive: bool = True`.
- `MaskBootstrapper(Protocol)`:
  - `segment_instances(roi_rgb: np.ndarray, *, text_prompt: str = "blue cube", point_prompts: Sequence[tuple[PointPrompt, ...]] = ()) -> tuple[ObjectMask, ...]`.
- Implementations (lazy-importing heavy torch/SAM packages so unit tests stay fast and CPU-safe):
  - `Sam31Bootstrapper`: loads `facebook/sam3.1` on CUDA (RTX 5070 Ti), runs concept prompt `"blue cube"` plus optional per-instance positive/negative point prompts on flush seams, and returns `tuple[ObjectMask, ...]` (also conforms cleanly to Phase 2's `ObjectMaskDetector` adapter for zero-shot `SAM 3.1 + 3D Silhouette` offline ablation).
  - `Sam21Bootstrapper`: fallback using SAM 2.1 point prompts when `facebook/sam3.1` weights are gated/unavailable.
- Pure OpenCV/NumPy polygon utilities (tested to `IoU >= 0.98` round-trip):
  - `mask_to_yolo_polygon(mask: np.ndarray, *, epsilon_frac: float = 0.002, min_area_px: int = 120) -> np.ndarray | None` — extracts largest external contour (emitting a structured warning if a secondary disconnected contour exceeds `10%` of the largest contour's area), simplifies via `cv2.approxPolyDP` with tight `epsilon_frac=0.002` to preserve sharp silhouette corners, normalizes to `[0, 1]` clipped safely within `[0.0, 1.0]`, and rejects `<3` vertices or degenerate areas.
  - `yolo_polygon_to_mask(poly_norm: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray` — inverse rasterizer for validation and IoU scoring.
  - `resolve_overlapping_instance_masks(masks: Sequence[ObjectMask], *, priority_order: Sequence[int] | None = None) -> tuple[ObjectMask, ...]` — removes overlapping seam pixels using explicit reviewer `priority_order` (when provided) or descending confidence score (never assuming smaller-`y` wins, because foreground tabletop cubes sit *lower* in image `y` and occlude cubes behind them).
  - `write_yolo_seg_label(path: Path, polygons: Sequence[np.ndarray], class_id: int = 0) -> None` and `read_yolo_seg_label(path: Path) -> list[tuple[int, np.ndarray]]`.

#### B. Interactive OpenCV Review Tool (`scripts/perception/label_masks.py`)
- Iterates through unlabeled real ROI PNGs in a session directory, runs the selected `MaskBootstrapper` (`sam3.1`, `sam2.1`, or `manual`), overlays distinct semi-transparent instance colors + sharp contour outlines + a 3× seam-zoom inset (helping verify SAM masks do not bleed into dark table contact shadows), and supports fast keyboard/mouse QA:
  - `A`: accept & save YOLO-seg `.txt` with `reviewed: true` in `annotation_meta.json`
  - `Left-Click` / `Right-Click`: add positive / negative point prompt to refine active instance (re-runs SAM on the ROI in `<100 ms`)
  - `N`: start a new instance (splits a merged flush stack)
  - `[` / `]`: raise / lower active instance's overlap priority order
  - `D`: delete active instance
  - `M`: draw manual polygon vertices directly
  - `S`: skip/reject bad frame

---

### 3.5 Session-Split Dataset Builder & Leakage Validator

#### A. Unified Dataset Layout (`data/datasets/cubes_yolo_seg_v1/`)
```text
data/datasets/cubes_yolo_seg_v1/
├── dataset.yaml              # Stage-1: train: train_stage1.txt, val: val.txt, test: test.txt, names: {0: cube}
├── dataset_stage2.yaml       # Stage-2: train: train_stage2.txt (real-heavy unique paths), val: val.txt, test: test.txt
├── dataset_meta.json         # roi_recipe, session splits, scenario counts, dataset_sha256
├── train_stage1.txt          # unique synthetic train images + unique real train images (no duplicate paths!)
├── train_stage2.txt          # all unique real train images + deterministic synthetic subset (~30%) for Stage-2 fine-tune
├── val.txt                   # strictly held-out REAL val session(s) meeting DatasetSplitFloors
├── test.txt                  # frozen REAL Rear-C920s-Witness tagless GT session(s)
├── images/{synth,real}/      # ROI-cropped PNGs (zero image duplication on disk)
├── labels/{synth,real}/      # canonical YOLO-seg normalized polygon .txt files
└── gt_test/
    ├── gt_poses.json         # frozen WORLD-frame cube poses + witness diagnostics + cross-camera IoU checks
    └── overlays/             # Front C920s + Rear C920s verification wireframes
```

#### B. Builder & Fail-Closed Validator (`src/rbe_501_so101/perception/dataset_builder.py`)
- `DatasetValidationError(ValueError)`
- `DatasetValidationReport(frozen=True, slots=True)`: `dataset_sha256: str`, `split_counts: Mapping[str, int]`, `scenario_counts: Mapping[str, Mapping[str, int]]`, `train_sessions: tuple[str, ...]`, `val_sessions: tuple[str, ...]`, `test_sessions: tuple[str, ...]`.
- `build_yolo_seg_dataset(...)`:
  - Takes explicit `train_sessions`, `val_sessions`, and `test_sessions` lists (never random frame-level splitting).
  - Writes `train_stage1.txt` (unique synthetic + unique real train paths — zero fragile duplicate lines in `.txt`!) and `train_stage2.txt` (all unique real train frames + deterministic subset of synthetic frames achieving `stage2_real_fraction = 0.70`).
  - Writes `val.txt` and `test.txt` strictly from real held-out sessions, copies frozen `gt_poses.json` into `gt_test/`, writes `dataset.yaml`, `dataset_stage2.yaml`, and `dataset_meta.json`, and immediately runs `validate_yolo_seg_dataset()`.
- `validate_yolo_seg_dataset(dataset_dir: Path, *, floors: DatasetSplitFloors | None = None) -> DatasetValidationReport` (fail-closed):
  1. **Zero session overlap:** Asserts `train_sessions`, `val_sessions`, and `test_sessions` are pairwise disjoint.
  2. **Zero duplicate paths in split files:** Asserts every split `.txt` contains strictly unique file paths.
  3. **Zero background-plate leakage:** Asserts every synthetic sample's `background_session_id` (when real-composited) belongs strictly to `train_sessions` and never to `val_sessions` or `test_sessions`.
  4. **Human QA & split-floor enforcement:** Asserts every real image in `val` and `test` has `reviewed == True` in `annotation_meta.json`, and (when `floors` is provided) asserts held-out `val` meets `DatasetSplitFloors` (`>= 50` empty/distractor frames, `>= 20` tabletop, `>= 15` offset stacks, `>= 15` flush stacks).
  5. **Label & polygon integrity:** Every image has a matching `.txt` label file; every line has `class_id == 0`, an even number `>= 6` of finite floats strictly in `[0.0, 1.0]`, and polygon area `>= min_visible_mask_area_px` (empty `.txt` allowed strictly for `EMPTY_DESK` and `HARD_NEGATIVE_DISTRACTOR` frames).
  6. **Deterministic digest:** Computes `dataset_sha256` over sorted split file lists and label/image SHA-256 hashes.
- **CLI (`scripts/perception/build_yolo_dataset.py`):** Builds and validates the dataset and prints a scenario-by-split coverage table.

---

### 3.6 Local RTX 5070 Ti YOLO-seg Trainer & Stratified Evaluation Gate

#### A. Trainer Wrapper & Immutable Manifest Stamper (`src/rbe_501_so101/perception/yolo_trainer.py`)
- Lazy-imports `ultralytics.YOLO` behind an injectable `_YoloTrainBackend` protocol so unit tests verify every argument, fail-closed dataset check, Stage-1 → Stage-2 handoff, and manifest artifact on CPU without installing `ultralytics`.
- Runs `validate_yolo_seg_dataset(dataset_dir)` **before** invoking training.
- Runs **Stage 1** (`dataset.yaml`, `YoloTrainConfig`, explicitly enforcing `flipud=0.0`, `overlap_mask=False`, `imgsz=960`, `mask_ratio=2`, `mosaic=0.0` default).
- When `stage2_enabled=True` (default): initializes from Stage 1's `best.pt` and runs **Stage 2** low-LR (`2e-4`) real-heavy fine-tuning on `dataset_stage2.yaml` (`stage2_epochs=30`), cleanly adapting mask edges and flush-stack seams to real C920s optics without relying on Ultralytics path duplication.
- Copies the final `best.pt` into `models/perception/<run_name>/weights/best.pt`, hashes `best.pt`, `camera_calibration.json`, and `physical_setup.json`, resolves current `git_commit`, and writes the **immutable `manifest.json`** via `save_yolo_manifest()`.

#### B. Stratified Mask & Boundary Evaluator (`src/rbe_501_so101/perception/yolo_eval.py`)
Pure NumPy + OpenCV scoring over predicted `tuple[ObjectMask, ...]` vs. GT masks (decoupled from Ultralytics so both YOLO-seg and Phase 2's SAM 3.1 baseline share one identical evaluator):
- Typed frozen result dataclasses (`BucketEvalMetrics`, `YoloEvalReport`) — zero untyped `Mapping[str, Any]` metric bags.
- Matches predicted masks to GT masks per frame using exact Hungarian assignment on pairwise mask IoU (`core/matching.py` / pure-NumPy enumeration, since `N <= 8`).
- Computes:
  - Overall `mAP@50(M)` and `mAP@50-95(M)` (evaluated with `retina_masks=True`).
  - **Boundary / Edge Precision:** Symmetric contour distance (`median_boundary_err_px`, `p90_boundary_err_px`) between matched predicted and GT contours using `cv2.distanceTransform`, directly measuring silhouette corner/edge quality for Phase 2's 3D fitter.
  - Per-bucket (`EMPTY_DESK`, `HARD_NEGATIVE_DISTRACTOR`, `SINGLE_TABLETOP`, `SCATTERED_2_3`, `TOUCHING_PAIR`, `OFFSET_STACK_2/3`, `FLUSH_STACK_2/3`):
    - Instance recall, precision, exact count match rate (`pred_count == gt_count`), separation success rate (exact count AND all matched `IoU >= 0.50`), median & p10 matched mask IoU.
    - Under-segmentation / merged-stack rate (`pred_count < gt_count` with `max_mask_area > 1.45×` expected single-cube area — tracking how often Phase 2's composite merged-stack fallback would activate).
  - Negative false-positive rate (`FP frames / (empty + distractor frames)`).
  - **End-to-end inference latency** (mean / p95 ms including ROI crop, forward pass, and `retina_masks=True` postprocessing) and peak GPU VRAM (MB) on the RTX 5070 Ti.
- Evaluates pass/fail against `YoloEvalGateConfig` (gating `offset` and `flush` stacks independently!), writes immutable `models/perception/<run_name>/eval_report_<split>.json` (never mutating `manifest.json`), and exports annotated failure overlays under `models/perception/<run_name>/eval_failures/*.png`.
- **CLIs:** `scripts/perception/train_yolo_seg.py` and `scripts/perception/eval_yolo_seg.py`.

---

### 3.7 Dependencies, Pyright Config & `.gitignore`
- **`pyproject.toml`:**
  - Add `[project.optional-dependencies]`:
    ```toml
    vision = [
        "opencv-python==4.11.0.86",
    ]
    perception-ml = [
        "ultralytics>=8.3.0",
        "pyyaml>=6.0",
        "pillow>=10.0",
    ]
    ```
    *(SAM 3.1 / SAM 2.1 packages stay isolated in a workstation-only install so runtime robot inference and CI stay lightweight.)*
  - Add all new Phase 1 modules under `src/rbe_501_so101/perception/` (`yolo_manifest.py`, `dataset_config.py`, `synthetic_scenarios.py`, `synthetic_renderer.py`, `witness_gt.py`, `mask_bootstrap.py`, `dataset_builder.py`, `yolo_trainer.py`, `yolo_eval.py`, `usb_camera.py`) to `[tool.pyright] include` so static type checking covers 100% of Phase 1 code.
- **`.gitignore`:**
  - Ignore `/data/datasets/`, `/data/raw_captures/`, `/models/perception/*/weights/*.pt`, and `/runs/` so large binary datasets and raw `.pt` weights never bloat Git, while permitting lightweight `manifest.json` and `eval_report_*.json` summaries to be tracked when desired.

---

## 4. TDD Slices, Verification Gates & Alternatives Considered

### 4.1 TDD Execution Order (5 Vertical Slices)

Write failing tests first for every slice, verify they fail, implement, and verify green:

| Slice | Tests Written First | Modules Implemented |
| :---: | :--- | :--- |
| **1-1: Manifest, Configs & V4L2 Lock Enforcement** | `tests/test_phase1_manifest_and_configs.py` (manifest JSON round-trip, fail-closed `YoloManifestError` on tampered weights hash / wrong `undistorted` / wrong `class_names` / mismatched `YoloRoiRecipe` / excessive ROI drift, config range validation, `UsbCamera` WB setting + warmup draining + `verify_camera_locks` fail-closed test) | `perception/yolo_manifest.py`, `perception/dataset_config.py`, `perception/usb_camera.py`, `config.py`, `pyproject.toml` |
| **1-2: Synthetic Scenarios, Body-ID Distortion-Matched Renderer & Polygon Export** | `tests/test_phase1_synthetic_generator.py` (scenario non-overlap & gravity-support invariants, flush-stack `|dx|,|dy|<=1.5 mm` & `|dyaw|<=3°` distribution, pose-locked real-bg compositing math, full-frame `P=K` forward distortion remap identity + non-zero test, body-ID segmentation including bevel geoms, polygon-to-mask round-trip IoU `>= 0.98`, MuJoCo-vs-`cv2.projectPoints` `<1.0 px` projection invariant test skipped cleanly only if headless GL unavailable) | `perception/synthetic_scenarios.py`, `perception/synthetic_renderer.py`, `scripts/perception/generate_synthetic_cubes.py` |
| **1-3: Rear C920s Witness GT Solver & Dual-C920s Capture CLI** | `tests/test_phase1_witness_gt.py` (synthetic calibrated rear-C920s image projecting known back-face tags on tabletop + offset 2-cube + flush 3-cube stacks → asserts `solve_witness_cubes_world()` recovers `(cx, cy, z)` within `<0.5 mm` & `yaw_mod90` within `<0.5°`, survives IPPE planar flips by checking both candidates, handles `90°/180°/270°` taped tag roll, rejects single-anchor / `>4 mm` anchor inconsistency / `>1.5 px` joint anchor reproj / `<0.85` cross-camera mask IoU fail-closed, validates `WitnessGeometryChecks` and dual-camera wireframe rendering) | `perception/witness_gt.py`, `scripts/perception/capture_dataset.py` |
| **1-4: Mask Bootstrapper & Session-Disjoint Dataset Validator** | `tests/test_phase1_dataset_builder.py` (mocked `MaskBootstrapper` priority-order overlap resolution & YOLO `.txt` export with disconnected-contour warning, fail-closed rejection of overlapping `train`/`val`/`test` sessions, duplicate paths in split `.txt`, `val`/`test` background plate leaked into synthetic `train`, unreviewed `val`/`test` real frames, violated `DatasetSplitFloors`, invalid polygons, deterministic `dataset_sha256`) | `perception/mask_bootstrap.py`, `perception/dataset_builder.py`, `scripts/perception/label_masks.py`, `scripts/perception/build_yolo_dataset.py` |
| **1-5: Stage-1/2 Trainer Wrapper, Stratified Gate Evaluator & Boundaries** | `tests/test_phase1_trainer_and_eval.py` (mocked Ultralytics trainer verifying `flipud=0.0`, `overlap_mask=False`, `imgsz=960`, `mask_ratio=2`, Stage-1 → Stage-2 handoff, pre-train validation hook, and immutable `manifest.json` output; stratified evaluator scoring offset vs. flush separation separately, boundary error px, empty+distractor FP gating, and non-mutation of `manifest.json`; `tests/test_architecture_boundaries.py` green) | `perception/yolo_trainer.py`, `perception/yolo_eval.py`, `scripts/perception/train_yolo_seg.py`, `scripts/perception/eval_yolo_seg.py`, `.gitignore` |

### 4.2 Phase 1 Verification Gates (All Must Pass Before Starting Phase 2)

1. **Automated code quality, architecture & unit test suite:**
   ```bash
   uv run pytest
   uv run pyright
   uv run ruff check src tests scripts
   uv run complexipy src/rbe_501_so101
   ```
2. **Synthetic visual & seam-realism sanity check (workstation RTX 5070 Ti):**
   ```bash
   uv run python scripts/perception/generate_synthetic_cubes.py \
     --num-samples 2000 \
     --real-bg-dir data/raw_captures/empty_desk \
     --train-sessions train_bg_01 \
     --real-flush-dir data/raw_captures/real_flush_sample \
     --out-dir data/datasets/synth_v1
   ```
   Visually inspect `samples_grid.png` and `seam_comparison_grid.png` to confirm crisp body-ID polygons, realistic table contact shadows, flush-stack seam contrast matching real blue cubes, and zero Level-2 ROI clipping.
3. **Real capture, Rear C920s Witness GT & leakage-free dataset validation:**
   - Calibrate rear C920s witness camera via `scripts/calibration/camera.py --device /dev/v4l/by-path/<rear> --intrinsics --focus 50 --out data/calibration/witness_c920s_calibration.json` (RMS `< 1.0 px`) and lock front + rear V4L2 focus/exposure/WB.
   - Capture bare-cube real C920s `train` + `val` frames across `>= 4` sessions meeting `DatasetSplitFloors` (including `>= 50` real empty-desk + hard-negative distractor frames and `>= 15` real flush-stack frames in `val`), plus ~20–30 paired dual-C920s Witness GT `test` frames.
   - Verify all `test` GT frames pass `<= 4 mm` anchor consistency, `<= 1.5 px` joint anchor & tag reprojection RMSE, and `>= 0.85` automated cross-camera front-mask IoU (plus visual overlay sign-off).
   - Bootstrap & review all real masks (`reviewed == True` on `val`/`test`) and run `scripts/perception/build_yolo_dataset.py` with zero validation errors.
4. **Local RTX 5070 Ti training, stratified held-out real `val` exit gate & paper findings log:**
   ```bash
   uv run python scripts/perception/train_yolo_seg.py --dataset data/datasets/cubes_yolo_seg_v1 --out-dir models/perception/yolo11s_seg_960_m2_v1
   uv run python scripts/perception/eval_yolo_seg.py --model-dir models/perception/yolo11s_seg_960_m2_v1 --dataset data/datasets/cubes_yolo_seg_v1 --split val
   ```
   Must pass all `YoloEvalGateConfig` thresholds on held-out real `val` sessions:
   - `mAP@50(M) >= 0.92`, `mAP@50-95(M) >= 0.72`, median matched mask IoU `>= 0.85`, median boundary error `<= 1.5 px`
   - Tabletop (isolated + touching) recall `>= 0.95` and precision `>= 0.95`
   - Offset-stack (2-/3-cube) separation rate `>= 0.90` AND flush-stack (2-/3-cube) separation rate `>= 0.80`
   - Empty-desk + hard-negative distractor false-positive rate `<= 0.02`
   - `validate_yolo_manifest_for_runtime()` passes cleanly on `models/perception/yolo11s_seg_960_m2_v1/`.
   - Record Phase 1 sim2real perception findings (synthetic-only vs. Stage-1 hybrid vs. Stage-2 real-FT lift, `mask_ratio=2` vs `4` / `imgsz=640` vs `960` ablation, and Rear C920s Witness GT calibration & cross-camera IoU stats) under `reports/findings/`.
   *(Frozen `test` Rear-C920s Witness GT split remains untouched during Phase 1 model selection and is evaluated once in Phase 2's offline perception ablation.)*

### 4.3 Alternatives Considered

#### A. Tagless Ground-Truth Protocol: Rear C920s Witness Camera vs. Smartphone Witness vs. Hand-Flipping Cubes
- **Hand-flipping tagged cubes upside down:** Rejected for 3D pose GT because lifting and flipping a 25.4 mm cube introduces `1–3 mm` XY and `2–5°` yaw human placement error (exceeding Phase 2's `<2.0 mm / <2.0°` metric), and a bottom tag alters stack height/friction.
- **Smartphone rear witness camera:** Rejected as primary metrology tool because smartphone voice-coil autofocus breathing (`1–3%` focal drift = `~8 mm` depth error at 40 cm), floating OIS principal-point shifts, computational HDR/EIS cropping, EXIF rotation quirks, and manual JPEG-transfer pairing add avoidable metrology risk and friction.
- **Selected — Second Identical Logitech C920s Rear Witness Camera:** Fixed V4L2 manual focus/exposure/WB (zero OIS or focus breathing), reuses existing `UsbCamera` and `scripts/calibration/camera.py` live ChArUco workflow directly, enables one-keypress sequential Front+Rear paired capture with instant fail-closed GT feedback, stays strictly out of live runtime perception (preserving our monocular benchmark), and remains mounted through Phases 2–5 for synchronized second-angle failure analysis and live trial evaluation.

#### B. Raw Distorted Pixels (`undistorted: false`) vs. Live Undistortion (`undistorted: true`)
- **Alternative:** Undistort every live C920s frame before ROI cropping and zero `dist_coeffs`.
- **Why rejected:** Adds resampling blur to real 1-inch cube edges, risks silent double-undistortion bugs across `TagDetector` and `cube_cv.py::_CameraProjection` (which already handle `dist_coeffs` natively), and gives zero benefit when `camera_calibration.json` already has `dist_coeffs = [0, 0, 0, 0, 0]`. Applying full-frame forward distortion remap (`P=K`) to synthetic renders before ROI cropping keeps live frames untouched and stays distortion-consistent if a future calibration has non-zero distortion.

#### C. ROI Crop at `imgsz=960, mask_ratio=2` vs. Full-Frame `640` or `mask_ratio=4`
- **Alternative:** Train on full `1920×1080` at `imgsz=640`, or ROI-cropped with default `mask_ratio=4`.
- **Why rejected:** Full-frame `640` collapses a 25.4 mm cube to `~5.5–7.0` stride-4 prototype mask pixels; even ROI `960` with `mask_ratio=4` yields only `~13–17` prototype pixels, where bilinear upsampling (`retina_masks=True`) cannot recover a 1–2 px flush-stack seam smoothed out in prototype space. ROI `960` + `mask_ratio=2` (`~26–34` prototype pixels per cube) gives sharp silhouette edges for Phase 2's 3D fitter while fitting comfortably on the 16 GB RTX 5070 Ti.
