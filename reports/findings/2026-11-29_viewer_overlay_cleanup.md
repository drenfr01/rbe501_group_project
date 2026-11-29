# Viewer overlay clarification (visualization only)

The restricted-workspace drawing is now independent of restricted scene
sampling. It is hidden by default; `camera_demo --show-workspace` enables a cyan
outline labeled "WORKSPACE (table plane) - not a tag". Detected boundaries remain
green. A yellow crosshair projects the estimated physical cube center, with no
substitution of the true cube position. IDs, residuals, pixel sizes and coordinate
readouts use high-contrast panels; validation errors remain explicitly labeled.

The workspace uses the configured table Z directly instead of subtracting a
hardcoded 12.5 mm from cube-center height. Existing XY sampling boundaries are
unchanged. Optional `WorkspaceConfig` input allows the display to use a supplied
region; the temporary restriction is not a new permanent task boundary.

Changed only `perception/visualization.py`, `scripts/perception/camera_demo.py`,
viewer documentation and focused visualization tests. No localization,
camera parameters, scene physics, controller, RL or checkpoint changes. Source
hash validation against the successful stationary experiment still passes.
No new sim2real accuracy conclusion is implied by these display changes.

TDD: three new checks failed before implementation, then passed. Final focused
regression: **44 passed in 3.01 seconds**, covering perception, planar geometry,
calibration, scene invariance, vision feedback and overlays. Tests verify the
opt-in flag, yellow center projection, input-image preservation and use of table
height independently of configured cube-center height. Headless hidden/shown
examples were rendered and visually checked; the interactive GUI was not opened.
New images are under `experiments/2026-11-29_overlay_final_hidden/` and
`experiments/2026-11-29_overlay_final_shown/`. Existing results were not replaced.

```powershell
uv run --locked --extra vision python -m scripts.perception.camera_demo --top-tag-only --restricted-workspace --observation-pose --localization planar --second-anchor --anchor-fit joint --out experiments/stationary_clean_view_1
```

Append `--show-workspace` to enable the labeled cyan region. Use a new output
directory for each invocation.
