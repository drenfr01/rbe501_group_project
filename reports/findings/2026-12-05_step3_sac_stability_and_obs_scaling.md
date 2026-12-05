# Step 3 Findings: Off-Policy SAC Stability, Fixed Physical Scaling & Joint+3D Tracking Reward

Date: 2026-12-05
Branch: `duncan/real-pick-place-rl`

## 1. Training Instability Observed in Initial `sac_100k_s0` Run
Running SAC with live `VecNormalize(norm_obs=True)`, `gradient_steps=4` (`n_envs=8`), and additive XY/Z tracking (`w_action_delta=0.10`) degraded rapidly between steps 10k–30k:
- `smooth` (mean tick-to-tick residual jump) exploded from `1.32° → 3.09° → 3.38°` (exceeding our `2.0°` servo-safety limit).
- `dr_succ` fell from `35% → 15%`, `xy` hovered at `12.9–14.6 mm`, and return dropped from `+156.9 → +52.8`.

Diagnostic rollouts revealed three compounding causes:
1. **Off-policy replay-buffer normalization drift:** `VecNormalize` continually shifted observation mean/variance while older transitions in SAC's replay buffer remained normalized under stale statistics; high early update frequency (`gradient_steps=4`) caused the critic to overfit to this drift and saturate actions against the `±8°` bounds.
2. **XY-vs-Z tradeoff & unconstrained wrist joints:** Separate additive XY/Z tracking terms without direct joint-space tracking allowed the policy to push `shoulder_lift`/`elbow_flex` downward (`desc_z = -6 mm`) while drifting `20–28 mm` in XY and twisting `wrist_flex`/`wrist_roll`.
3. **Soft smoothness penalty:** `w_action_delta = 0.10` was too weak relative to `+2.0/step` tracking rewards to suppress 30 Hz chatter.

## 2. Clean Fixes Applied (TDD Verified, 11/11 Tests Pass)
1. **Stationary `O(1)` physical scaling (`139D` obs, `norm_obs=False` default):** Replaced live `VecNormalize` with fixed physical scaling constants in `RealPickPlaceObservationBuilder` (`qpos/2.0`, `qvel/2.0`, `lag/0.15`, `res/0.15`, `(q_ref-qpos)/0.20`, `g_ff/0.15`, plus hardware-observable 3D pinch FK error `(p_ref-p_act)/0.02`), eliminating replay-buffer drift entirely and simplifying hardware inference (no `vecnormalize.pkl` needed).
2. **Decoupled joint + 3D Cartesian tracking reward:** Replaced additive XY/Z tracking with `exp(-||qpos - q_ref|| / 0.05) + exp(-||p_act - p_ref||_3D / 0.012)` so all 5 joints (including `wrist_flex`/`wrist_roll`) stay aligned to the exact IK reference without trading XY for Z.
3. **Stronger smoothness regularization & balanced UTD:** Raised `w_action_delta` from `0.10 → 0.50` (`w_action_norm = 0.05`), defaulted `--gradient-steps 2`, and ranked `[BEST]` checkpoints on combined nominal + DR success rate (tie-broken by lower DR XY error and higher return).

## 3. 20k-Step Verification (`models/real_pick_place/pilot_20k_v2`)
On a fast 3-minute 20k-step CPU check (`n_envs=8, gradient_steps=2`), learning became strictly monotonic and chatter-free:
- Return climbed monotonically every checkpoint: **`+34.9 → +57.0 → +66.5 → +92.0`**.
- `dr_grasp` climbed **`20% → 60% → 100% → 100%`** (vs. `20%` classical baseline).
- Step-20k gate evaluation (`N = 10` paired seeds):
  - Nominal grasp/success: **`90% / 70%`** (vs. `0% / 0%` classical baseline)
  - DR grasp: **`90%`** (vs. `20%` classical baseline)
  - `|desc_z|`: **`4.75 mm`** (vs. `15.6 mm` baseline — **PASSES `<= 5.0 mm` gate**)
  - `smooth`: **`1.05 deg`** (down from `3.38 deg` — **PASSES `<= 2.0 deg` gate**)
- Ready for full `100k`-step CPU training (`~12–14 min`) to tighten placement XY error (`12.4 mm → < 5 mm`) and lift DR success above `80–90%`.
