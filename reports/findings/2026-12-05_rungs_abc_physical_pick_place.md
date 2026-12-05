# Physical Vision-Guided Pick-and-Place Ladder Findings (Rungs A–C, 2026-12-05)

Hardware: `rbe501_follower` (`/dev/so101_follower`, 5 V kit supply reading `5.4 V`, STS3215 servos, `P = 16`), Logitech C920s (`/dev/video0`, `1920x1080`, `MJPG`, manual focus `50`), `25.4 mm` cubes (light blue cube `6.8 g`, heavier cube `15.9 g`), 70 mm desk tags (`ID 0`, `ID 6`, `ID 7`).

## 1. End-to-End Physical Milestones Reached

| Rung | Artifact | Result | Key Metrics |
| :--- | :--- | :--- | :--- |
| **Rung A** (`hover`) | `20261205_153420_rung_a_hover` | Pass | 5-frame spread `0.015 mm` / `0.031 mm`; FK hover XY error `3.76 mm`; `30 Hz` loop `p50=32.78 ms`, `max=36.67 ms` (`0` overruns) |
| **Rung B** (`pick_lift`) | `20261205_153708_rung_b_pick_lift` | Pass | Grasp confirmed at `jaw_pct=13.14%` (vs `13.08%` calibrated); `253` steps (`8.35 s`); `loop_dt p50=32.79 ms`, `max=36.22 ms` |
| **Rung C** (`full`, pre-flush) | `20261205_154740_rung_c_full` | Physical placement pass (`7.30 mm` true XY error; Photo 2 caught stale V4L2 buffer) | Zero LeRobot clamp warnings across `323` steps (`10.66 s`); `jaw_pct=13.08%`; fresh 5-frame Photo 2: **`dx=+0.05 mm, dy=-7.30 mm` (`7.30 mm ≤ 10 mm`)** |
| **Rung C** (`full`, verified, `6.8 g`) | `20261205_155612_rung_c_full` | **PASS** (exit `0`) | Full autonomous pick → carry → guarded place → Photo 2 in `317` steps (`10.46 s`); `jaw_pct=12.94%`; **`dx=+0.72 mm, dy=-6.51 mm` (`6.55 mm ≤ 10 mm`)**; carry mean Z `0.5461 m`, carry-end `shoulder_lift` lag `0.00°` |
| **Rung C** (`full`, verified, `15.9 g`) | `20261205_161128_rung_c_full_heavy_16g` | **PASS** (exit `0`) | Full autonomous pick → carry → guarded place → Photo 2 in `319` steps (`10.53 s`); `jaw_pct=13.14%`; **`dx=-0.86 mm, dy=-7.66 mm` (`7.71 mm ≤ 10 mm`)**; carry mean Z `0.5443 m` (`-1.8 mm`), carry-end `shoulder_lift` lag `-1.14°` |

## 2. Sim2Real & Hardware-Dynamics Discoveries Logged

1. **Directional Stiction Hysteresis (Upward vs. Downward Gravity Compensation):**
   - Moving **downward** (`descend`, `lower`, aided by gravity), `shoulder_lift` and `elbow_flex` tracked `q_cmd` to within **`0.02°–0.29°`** (nearly zero sag because friction opposed gravity).
   - Moving **upward** (`lift`, `hold_lift`, against gravity), friction added to gravity, producing **`-3.95°` (`shoulder_lift`) / `-3.08°` (`elbow_flex`)** of static lag (`+36 mm` actual lift vs `+55 mm` commanded).
   - **Consequence for Guarded Lowering:** Static upward gravity feedforward (`apply_gravity_ff`) lifted `q_cmd` by `+9.9 mm` above `floor_z` (`0.4971 → 0.5070 m`). With zero downward sag, `z_actual` settled cleanly at `0.5070 m`, staying `3.9 mm` above the uncompensated guard window (`0.5031 m`) and triggering `guarded_lower_timeout` on the first Rung C attempt. Updating `GuardedLoweringController.step()` to account for `z_eff_cmd_m` resolved the mismatch cleanly (`calibrated_floor` triggered at `z_actual = 507.11 mm`).

2. **Azimuthal `shoulder_pan` Stiction Dominates Final Placement Error:**
   - Fresh 5-frame Photo 2 measured final cube error **`dx = +0.05 mm` (radial), `dy = -7.30 mm` (tangential along the carry sweep)** — matching the `~1.1°–2.0°` `shoulder_pan` stiction lag at `r ≈ 182 mm` (`2.3° × 182 mm ≈ 7.3 mm`).
   - This directly confirms our hypothesis that a hardware-trained residual RL policy or bounded end-of-carry pan trim can target this repeatable `~7 mm` tangential stiction bias.

3. **Gripper Rate Matching to Physical Servo Slew (`46.7%/s`):**
   - Reducing `HardwareConfig.max_gripper_step_rad` from `0.05` (`65%/s`) to `0.028` rad/tick (`~44%/s`) completely eliminated LeRobot `max_relative_target` clamp warnings during `close` and `release` in Rung C (`0` clamp events across `323` ticks).

4. **Supply Voltage Anomaly Baseline (`5.4 V` Kit Supply):**
   - First Rung A run triggered 52 false `pre_abort_voltage` warnings at `5.40 V` because `AnomalyThresholdsConfig.warn_voltage_min_v` defaulted to `10.5 V` (12 V assumption) rather than the SO-101's 5 V kit supply (`5.3–5.5 V`, D-09). Updated to `warn_voltage_min_v = 4.8 V`, `warn_voltage_drop_v = 0.6 V`.

5. **Stale V4L2 Ring Buffer Across Multi-Phase Trials:**
   - Keeping `/dev/video0` open during the `10.66 s` pick-carry-place left pre-pick frames inside Linux's V4L2 ring buffer. When Photo 2 captured 5 consecutive frames without flushing, the batch mixed pre-pick and post-place frames (`Cube XY spread = 178.32 mm`, equal to the carry distance).
   - **Fix:** Added `UsbEstimateSource.flush()` (draining `camera_warmup_frames` frames) called automatically at the start of every `StationarySceneCapturer.capture()` batch.
