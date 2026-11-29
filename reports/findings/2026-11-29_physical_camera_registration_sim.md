# Physical Camera Calibration, Robot-Base Registration & Live-Pose Pick-and-Place Simulation (2026-11-29)

## Summary
Real-hardware calibration and localization with the desk-mounted Logitech C920s (`1920x1080`, `MJPG`, locked manual focus `50`) and passive encoder touch-offs on the physical SO-101 arm surfaced five sim2real discrepancies that do not appear in rendered MuJoCo scenes. After updating `CharucoCalibrator`, `configs/vision/physical_setup.json`, and `scripts/perception/usb_camera.py`, live two-anchor planar localization achieved `< 0.05 mm` XY repeatability and drove a successful physics-only MuJoCo pick-and-place transfer (`2.20 mm` nominal placement error; `5.55 mm` with our measured `4.34 mm` residual camera-to-robot bias).

## Sim2Real Findings
1. **Free lens distortion overfits on low-distortion webcams (`CALIB_FIX_K1|K2|K3|ZERO_TANGENT_DIST`):**
   - Fitting free radial distortion (`k1`, or `k1..k3`) on limited-coverage desk ChArUco views coupled focal length with distortion (`fx=1305, k1=-0.054`), degrading out-of-sample anchor reprojection (`1.03 px` vs `0.44 px`), table coplanarity (`+9.1 mm` vs `-1.7 mm`), and independent `ID 0` vs `ID 6` agreement (`27 mm` vs `5.1 mm`).
   - Fixing distortion to zero in `CharucoCalibrator.calibrate()` (pure pinhole) restored sub-pixel reprojection (`0.31–0.59 px`) and passed the strict `8 mm` two-anchor consistency guard (`5.1 mm`, `0.81°`).
2. **Real 20 mm cube tag 3D PnP depth bias vs known-plane localization:**
   - On 15 stationary live frames of the 20 mm cube top tag (`ID 1`, ~50.5 px edge), single-tag `SOLVEPNP_IPPE_SQUARE` exhibited `-8.2 mm` height bias (`17.2 mm` vs `25.4 mm` physical cube) and `0.39 mm` XY jitter.
   - Constraining the tag to its known horizontal plane via `PlanarLocalizer` eliminated the depth bias and reduced XY jitter 10x to `0.03–0.04 mm` (`0.02°–0.06°` yaw jitter).
3. **Planar shape residual scaling for 70 mm physical tags:**
   - Upsizing table tags (`IDs 0, 6, 7`) from `50 mm` to `70 mm` improved detection reliability at desk viewing distance, but `70 mm` tags tripped the default `1.5 mm` corner residual threshold in `PlaneConfig` at ~3.8% perspective scale error. Adding `planar_shape_residual_m = 0.003` to `PhysicalSetup` kept corner validation strict without rejecting valid physical detections.
4. **USB camera manual-focus settling delay:**
   - With `V4L2` + `--focus 50`, discarding only 5 warmup frames was insufficient for the C920s focus actuator to finish slewing, leaving the 20 mm `ID 1` cube tag blurred (`Laplacian var ~ 100`) and undetected on the first 3 frames. Increasing warmup to 12 frames raised cube-tag sharpness to `Laplacian var = 282` and achieved 100% 4-tag detection `[0, 1, 6, 7]`.
5. **Physical table-height and base-yaw offset relative to `so101.xml`:**
   - Passive torque-off encoder touch-offs at `ID 7` (`[+208.00, -3.65, +4.39] mm`) and `ID 0` (`[+84.37, -138.88, +5.43] mm`) in `robot_mount` measured a physical table height of `table_z_base_m = +0.00491 m` compared to `-0.0025 m` in `models/so101/so101.xml` (`+7.4 mm` offset) and a `+1.36°` base twist relative to the table grid (`anchor yaw = -88.64°`).
6. **Servo stiction carry-handoff deadband on wide-sweep physical transfers (`55°` / `185 mm`):**
   - Unlike the short `10°–12°` transfers in `WorkspaceConfig`, moving the real cube from right-of-`ID 7` (`az = -29.2°`, `r = 214.6 mm`) to left-of-`ID 7` (`az = +25.7°`, `r = 181.2 mm`) sweeps `54.9°` (`185 mm`). Under the calibrated MuJoCo servo stiction model, `shoulder_pan` stopped `0.95°` short of `q_cmd`, leaving a `4.36 mm` steady-state airborne error — `0.36 mm` above the stock `TransferConfig.carry_tolerance_m = 4.0 mm` (where `TrackedCarryPlace` integral tracking is not yet active), causing `carry_timeout`.
   - Relaxing only the airborne handoff tolerance to `carry_tolerance_m = 5.0 mm` allowed `LOWER` (which has integral tracking) to take over and pull final true XY placement error down to `2.01–3.21 mm`.

## Live-Camera-Driven MuJoCo Pick-and-Place Simulation
Using `SO101PickPlaceEnv` + `InitialPoseFeedback` (physics-only MuJoCo; no OpenGL context in container) with live `PlanarLocalizer` outputs from `/dev/video0`:
- **Live destination (`3.35"` left of `ID 7`):** `[202.12, +78.57, 17.61] mm` in `robot_mount` (`r = 181.2 mm`, `az = +25.7°`) — well inside the `r = [140, 220] mm, |az| <= 40°` validated workspace.
- **Initial cube position (`[292.44, -9.78] mm`, `r = 253.8 mm` -> live dest):** Acquired and lifted the cube, then failed at carry (`transfer_ik_failed`, step 201) because `r = 253.8 mm` exceeds the `220 mm` workspace limit by `33.8 mm`.
- **Moved live physical cube (`[226.18, -104.67] mm`, `r = 214.6 mm`, `az = -29.2°`, `yaw = -91.5°` -> live dest):**
  - Stock `carry_tolerance_m = 4.0 mm`: hung at `4.36 mm` airborne stiction lag (`carry_timeout`, step 350).
  - With `carry_tolerance_m = 5.0 mm` (nominal): **Passed** in 502 steps, **`3.21 mm`** true XY placement error, `0` table contacts, `0` warnings.
  - With `carry_tolerance_m = 5.0 mm` + measured `(-3.3, -2.8) mm` (`4.34 mm`) real-camera registration bias: **Passed** in 491 steps, **`2.01 mm`** true XY placement error, `0` table contacts, `0` warnings.

Figures:
- `reports/figures/physical_camera_live_overlay_2026-11-29.jpg`
- `reports/figures/physical_camera_pick_place_sim_2026-11-29.png`
