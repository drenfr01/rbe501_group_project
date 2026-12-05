# Classical Baseline Limits & Motivation for Residual RL

*Date: 2026-12-05 — Based on live SO-101 hardware trials (`rbe501_follower`, 5 V kit supply, Rungs A–C).*

## Why Classical Control Works Well on the Nominal Cube

Our physical pick-and-place baseline uses **no RL policy**: it combines 5-frame planar AprilTag localization, pre-planned sequential `JawIKSolver` waypoints with cylindrical `(r, θ, z)` carry arcs, minimum-jerk time-scaling, calibrated static gravity feedforward (`Δq_ff = g(q) / k_p`), and a guarded lowering controller.

On a nominal lightweight 1-inch (`25.4 mm`) cube on a flat desk, this classical pipeline already lands within **`7.30 mm`** of the target because:

- **Quasi-static motion:** Smooth, slow trajectories keep inertial (`M(q)q̈`) and Coriolis (`C(q, q̇)q̇`) terms small.
- **Analytical gravity compensation:** With a light cube, link weight dominates and calibrated `g(q) / k_p` removes most static droop.
- **Clean calibration:** Measured tabletop height (`+7.41 mm` vs. `so101.xml`), low-jitter vision (`0.02 mm` spread), and empirically calibrated gripper grasp/open targets remove fixed geometric bugs up front.

## Where the Cracks Are Already Showing

Even on this easy nominal setup, live hardware telemetry already exposes four real-world dynamics limits that static analytical control cannot solve:

1. **Sticky base joint misses the target by ~7 mm:**
   During the lateral carry sweep, gear friction stops `shoulder_pan` short of its commanded angle. In Rung C (`20261205_154740_rung_c_full`), radial placement error was only **`+0.05 mm`**, while tangential error along the carry arc was **`-7.30 mm`** — just `2.7 mm` shy of failing the `10 mm` spec (and already failing a `5 mm` spec).
2. **Going up vs. going down behaves differently (directional stiction hysteresis):**
   Friction opposes gravity on the way *down* (`descend` / `lower` tracked `q_cmd` within `0.02°–0.29°`), but adds to gravity on the way *up* (`lift` / `hold_lift` lagged by **`-3.95°`** on `shoulder_lift` and **`-3.08°`** on `elbow_flex`, lifting only `+36 mm` instead of the commanded `+55 mm`). A static position-only formula `g(q) / k_p` cannot compensate for both directions at once.
3. **It assumes every cube weighs almost nothing:**
   Analytical gravity feedforward only models the plastic arm itself. Carrying a heavier, unknown-mass cube on the 5 V STS3215 servos causes severe under-compensation — sagging into the desk during carry, stalling on lift, or missing the drop target by `15–25+ mm`.
4. **It assumes a flat desk and slow motion:**
   Fixed floor heights and open-loop feedforward degrade when the drop surface is uneven or shimmed (e.g., tilted or raised by a few millimeters) or when trajectories speed up enough for dynamic lag and inertia to matter.

## Role of Residual RL (`q_cmd = q_ref + g_ff + Δq_RL`)

Fixed kinematics and dynamics handle geometry cleanly, but cannot adapt on the fly to sticky gears, unknown payload weights, or uneven surfaces. Layering a lightweight **Residual RL policy** over this classical baseline — observing only hardware-available encoder history `(q, q̇, q_cmd − q)` — lets the policy focus strictly on canceling these unmodeled real-world dynamics without re-learning kinematics from scratch.
