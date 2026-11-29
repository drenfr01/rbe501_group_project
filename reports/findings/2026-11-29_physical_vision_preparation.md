# Physical vision preparation and perception PR validation

Review PR: [#12](https://github.com/drenfr01/rbe501_group_project/pull/12), draft
and intentionally unmerged.

## Status

The optional simulated camera/stationary-vision implementation is prepared for
team review, with a self-contained hardware handoff at
[`docs/physical_vision_handoff.md`](../../docs/physical_vision_handoff.md).
**Physical USB capture, camera calibration, robot-frame localization and physical
vision pick/place remain unvalidated. No physical camera or motor bus was opened.**

Added camera-only discovery/preview, selection/backend/resolution/FPS controls,
raw lossless calibration-image capture, calibrated tag-pose display, measured
physical setup loading and shared stationary planar localization. Before
intrinsics, the preview decodes IDs/corners without inventing metric poses.
Missing cameras/frames/calibration/survey/tags fail explicitly. Configuration
templates contain no fabricated camera matrix or anchor coordinates.

The ChArUco utility now accepts actual measured square/marker lengths and
reports clear file/board errors. Camera-matrix/RMS validation was tightened.
Physical tag sizes feed the existing joint-anchor/planar geometry calculations;
default 50/20 mm simulation values and all equations are unchanged. No physical
grasp, support or load-based contact classifier was implemented.

## Verified evidence and compatibility

Historical source summaries confirm 40/40 fresh stationary localizations,
0.319 mm mean / 0.379 mm p95 XY and 0.053-degree mean yaw; reaching 1+8 successes;
full task 1+16 successes; random placement 2.95 mm mean / 4.56 mm max XY.
Compact copies, representative images and plots are committed under
`reports/evidence/2026-11-29_perception/`. Large raw directories/checkpoints are
not part of the PR.

After measured-size parameterization, re-ran the A-F/held-out gate in
`experiments/2026-11-29_hardware_prep_simcheck/`. **All 712 paired development
records retain exactly the original success/pose-error values** with default
sizes. New held-out seeds 629000-629039 produce **40/40**, mean XY **0.324 mm**,
p95 XY **0.370 mm**, mean yaw **0.086 degrees**, and all essential-image erasure
controls reject correctly. These fresh-seed differences are not evidence of a
new algorithm benefit.

Rechecked scripted full vision task: **1/1 fixed +16/16 randomized**, using the
new independent gate. The old result directories are preserved; repeats are not
pooled as independent successes. Mock tests also cover unequal measured tag
sizes, USB BGR-to-RGB, camera cleanup, invalid frames, raw image capture,
template rejection, measured configuration parsing and missing essential tags.
An offline CLI test decoded IDs 0/7/1 in an existing rendered raw image while
correctly leaving metric localization disabled without calibration.

## Final executed checks

- Full regression after merging current main: **522 passed, 1 skipped in 55.21 s**.
  Command: `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider`, with
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` for the existing Windows cleanup issue.
  JUnit XML is local under `experiments/2026-11-29_hardware_prep_final_tests.xml`.
- Skip: existing optional real LeRobot configuration compatibility test; the
  real motor library/hardware was not installed/operated by this task.
- `usb_camera --help`, `calibrate_camera --help`, `camera_demo --help` executed.
- Camera discovery/capture tested through mocks; no real USB enumeration or
  physical frame-rate/focus/calibration claims.
- CUDA: PyTorch **2.14.1+cu130**, runtime **13.0**, available on **NVIDIA GeForce
  RTX 5070**. Actual CUDA tensor sum of arange(100) returned **4950**.
- Portable dependency lock resolved with pinned OpenCV **4.11.0.86**, adding
  only the vision package to main's existing resolution. A fresh portable/CPU
  environment installation was not performed; the local working CUDA environment
  remains separate and unchanged.

## Git/dependency scope and preservation

Incorporated latest main at `57fa6ca` without conflicts. Main had already
untracked historical experiment outputs; **491 local files were backed up,
restored and retained** while adopting its ignore rule. They are not deleted
from the development machine or reintroduced into the PR.

Portable optional-vision `pyproject.toml`/`uv.lock` were generated in an isolated
checkout and staged without overwriting the user's existing Windows CUDA
sources/lock. Both working dependency files stayed byte-for-byte identical
through the merge; their CUDA-only differences remain unstaged. No force push,
history rewrite, checkpoint overwrite, controller/dynamics/model edit, gain or
torque-limit change occurred. Raw camera capture directory/board preview are
ignored to avoid accidentally publishing generated images.

The PR difference against current main contains perception sources/scripts/tests,
optional dependency metadata, current docs/reports, compact evidence and narrow
ignore/readme updates. Existing model, control/env/hardware source, configuration
gains and RL checkpoints have no diff against main. The PR must remain unmerged
for team review.

The handoff specifies eight gated milestones, required independent measurements,
temporary workspace expansion, the existing real-backend limitations and a
ready-to-copy Codex prompt. It explicitly notes that real backend reset/close
can move the robot, motor load is not calibrated force/torque, the current
simulation still uses privileged contact/velocity guards, and the vision CLI
does not implement physical robot motion.
