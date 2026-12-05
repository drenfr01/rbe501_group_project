# Rung 0 Physical Gripper Calibration Findings (2026-12-05)

Hardware: `rbe501_follower` (`/dev/so101_follower`), Feetech STS3215 servos at `P_Coefficient = 16`, `max_relative_target = 10.0`, `25.4 mm` cube.
Artifact: `data/calibration/gripper_calibration.json`.

## 1. Passive Jaw Geometry (`Torque OFF`)

| Landmark | Measured Gap (mm) | Encoder (`gripper.pos`, %) | Local Slope (mm / %) |
| :--- | ---: | ---: | ---: |
| `empty_closed` | 0.0 | 0.20 | — |
| `cube_touch` | 25.4 | 14.21 | 1.81 |
| `open_mid` | 57.0 | 26.88 | 2.49 |
| `full_open` | 100.0 | 60.91 | 1.26 |

**Sim2Real note:** Unlike MuJoCo's idealized jaw calibration, physical jaw opening vs. LeRobot `0–100%` is noticeably nonlinear (`1.26–2.49 mm/%`) and `cube_touch` for a `25.4 mm` cube sits low in the stroke (`14.21%`).

## 2. Unloaded Gripper Slew Rate & `max_relative_target` Interaction

- Under LeRobot's default `P = 16`, the unloaded physical gripper servo slews at **`~46.7%/s`** (`~2.33%` per `50 ms`).
- Two early calibration runs exposed a direct sim2real control gap:
  1. Sending an un-ramped jump from `full_open` (`96.9%`) to `open_cmd` (`29.3%`) hit LeRobot's `max_relative_target = 10.0` (which applies to `gripper` in percent units), locking the jaw at `86.9%`.
  2. Ramping at `4.0% / 50 ms` (`80%/s`) still outran the physical `46.7%/s` servo speed, accumulating `> 10%` following error and re-triggering LeRobot's clamp (`45.0%` actual vs `29.7%` commanded).
- **Fix:** Slowed calibration ramps to `2.0% / 60 ms` (`33.3%/s < 46.7%/s`) with a clamped-ramp completion loop (`_finish_clamped_ramp`), eliminating all clamp events (`cmd = 29.2%` → `meas = 29.8%`).

## 3. Stiction Deadband, Finger Compliance, and Grasp Observability

| Step | `cmd_pct` | `measured_pct` | Squeeze (`meas - cmd`) | Load (mean / max) | Tug Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Touch | 14.21% | 14.81% | 0.60% | 6% / 6% | No |
| First firm | 12.21% | 14.01% | 1.80% | 17% / 17% | Yes |
| Deeper 1 | 10.21% | 13.54% | 3.33% | 25% / 31% | Yes (auto) |
| **Chosen** | **8.21%** | **13.08%** | **4.87%** | **31% / 45%** | **Yes (auto)** |
| Empty close | 8.21% | 8.87% | 0.66% | — | — |

- **Unloaded stiction deadband:** Consistently **`+0.60%` to `+0.66%`** under `P = 16` (`29.8%` vs `29.2%` open; `8.87%` vs `8.21%` empty close).
- **Firmness ≠ proprioceptive observability (key sim2real insight):** The cube was already held firmly on a gentle tug at `cmd = 12.21%` (`1.8%` squeeze, `17%` load). Stopping there in an earlier run yielded only **`0.60%` separation** between held cube (`14.27%`) and empty close (`13.68%`), failing the `2.0%` separation guard because the servo's stiction deadband consumed most of the `1.8%` squeeze.
- **3D-printed jaw compliance:** Closing `6.0%` past `cube_touch` (`14.21% → 8.21%`) deflected the jaws inward by `1.13%` (`14.21% → 13.08%`, `~0.19%` deflection per `%` of squeeze) while building `31%` mean / `45%` peak load.
- **Final calibrated window:** `open_cmd = 29.21%`, `grasp_cmd = 8.21%`, `held_cube = 13.08%`, `empty_at_grasp = 8.87%` (**`4.21%` separation**), `jaw_cube_window = [11.08%, 16.21%]` (`≥ 2.0%` margin on both sides, peak hold load `45% < 60%` limit).
