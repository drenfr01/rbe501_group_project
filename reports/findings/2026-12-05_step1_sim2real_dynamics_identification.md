# Step 1: Real-Hardware Dynamics Identification & Sim2Real Replay Validation (2026-12-05)

## 1. Objective
Identify a MuJoCo + servo dynamics model for `SO101PickPlaceReal-v0` directly from our 10 physical Phase 1 Rung C trials (`5` light `6.8 g` + `5` heavy `15.9 g`) so that Residual RL trains against the exact real-world failure modes observed on `rbe501_follower`.

## 2. Open-Loop Trajectory Replay Results (`7` Clean Unclamped Trials, `1,951` Real 30 Hz Steps)

Replaying recorded real `q_cmd[t]` traces through MuJoCo + `ServoEffectsBackend` (directional Dahl hysteresis + load-dependent stiction band + LeRobot `10°` relative clip) + `PerturbedBackend` (12-bit STS3215 quantization + whole-step command delay):

| Sim Configuration | Overall RMSE | `shoulder_pan` | `shoulder_lift` | `elbow_flex` | `wrist_flex` | `wrist_roll` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Vanilla MuJoCo (no stiction, no cal, `d=0`) | `1.853°` | `1.56°` | `2.29°` | `2.21°` | `1.99°` | `0.81°` |
| **Identified Nominal (`kp=1.15×`, `stic=1.15×`, `d=2`, `tr=0.15`)** | **`0.474°`** | **`0.31°`** | **`0.76°`** | **`0.41°`** | **`0.51°`** | **`0.13°`** |

- **3.9× reduction in sim-to-real joint error** (`1.853° → 0.474°`).
- **Per-phase signed bias `(sim - real)` during `carry`:** `(+0.25°, -0.02°, -0.17°, +0.06°, +0.05°)` — sub-quarter-degree agreement across all 5 joints.

## 3. Closed-Loop Physical Failure Mode Reproduction

Running the Phase 1 classical controller inside `RealisticPickPlaceBackend` (shifted physical tabletop `z_world = 0.48241 m`) reproduces all three real-robot error signatures quantitatively:

1. **Downward `descend` gravity-FF overshoot:** `(+14.8 to +19.0 mm Z, 7.7–10.8 mm XY)` vs. real hardware `(+8.4 to +19.4 mm Z, 6.6–11.1 mm XY)`.
2. **Elevated release height (`lower`):** `+12.6 to +14.5 mm` above rest Z vs. real hardware `+12.4 mm`.
3. **Directional `shoulder_pan` stiction trailing carry sweep:** even when downward gravity FF is zeroed, carry from `az = -37°` lands at `dy = -7.41 to -7.56 mm` (vs. real `-6.5` to `-8.5 mm`), and carry from `az = +40°` reverses sign to `dy = +6.06 mm`.

## 4. Domain Randomization Bounds (`RealPickPlaceDynamicsConfig`)

Centered directly on the identified nominal hardware parameters (`src/rbe_501_so101/config.py`, `src/rbe_501_so101/envs/real_pick_place_backend.py`):
- `kp_scale_range = (0.85, 1.35)` (nominal `1.15`)
- `stiction_scale_range = (0.75, 1.55)` (nominal `1.15`, `stiction_transition_ratio = 0.15`)
- `delay_steps_range = (1, 2)` ticks (`33–66 ms`, nominal `2`)
- `cube_mass_range_kg = (0.005, 0.025)` (spans `6.8 g`, `15.9 g`, and `25 g` OOD)
- `table_z_jitter_m = 0.003` (`±3 mm` tabletop height / tilt uncertainty)
