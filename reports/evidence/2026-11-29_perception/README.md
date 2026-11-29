# Compact perception evidence

These are copies of saved run summaries, protocols, control episode outcomes
and representative figures. They are not newly inferred results. Large raw
traces, generated MJCF/textures and checkpoints stay out of the PR.

- `original_3d_summary.json`, `top_only_summary.json`: matching 108-case broad
  sweeps, including multiple mounts and lifted cubes.
- `stationary_*`: historical paired stationary ablation and fresh 40-case
  localization result (0.319 mm mean / 0.379 mm p95 XY).
- `reach_*`, `pick_*`: original fixed/random camera-driven simulation outcomes.
- `hardware_check_*`: revalidation after adding measured-size configuration;
  defaults preserve all 712 paired development success/pose-error records exactly.
  The new 40-scene set uses seed 629000 onward and remains below the engineering
  targets. This is not physical camera validation.
- PNGs: compact A-F comparison, workspace map and representative annotated view.

The historical viewer image's processing time is a single frame, not a sustained
camera FPS claim. Repeated static anchor measurements are not independent
physical noise samples. Planar Z is imposed by configured geometry.

`hardware_check_provenance.json` records the run's source hashes and uncommitted
working-tree status. Some preparation-only files evolved afterwards; the camera/
estimator source hashes checked by the simulation gate remain authoritative for
that run. Regenerate a full validation directory with the documented command
before running `vision_sequence`; these prefixed archived files are review
evidence, not a directory to pass directly to its `--validation` argument.

See [physical handoff](../../../docs/physical_vision_handoff.md) for reproduction,
limitations and the next hardware milestones.
