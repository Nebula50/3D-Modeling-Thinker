# 3D Modeling Thinker 0.16.6

## Full control for an agent (ChatGPT or another client)

- `python -m recon3d template` prints a complete job with defaults and notes on what to replace.
- `python -m recon3d validate PROJECT.json` checks a project before a run. It reports:
  - errors: missing photo, mask, confidence or depth files; `max_image_side` outside 96–1200;
    `colors` outside 1–16; negative `iterations`; non-positive `time_budget_s`; no geometry source
    (bounds, calibrated depth, two-view matches or a seed mesh);
  - warnings: unknown keys (the run ignores them silently, so a typo changes nothing), a view without
    camera, `K` or EXIF focal (the 55° field is assumed), no `size_mm`, `global_fit` off,
    `iterations` 0.
  The exit code is 1 when there is an error. The validator does not run the reconstruction.
- `python -m recon3d summary OUTPUT` condenses report.json: best objective, local improvement in
  percent over the baseline after the global fit, number of accepted local iterations, global fit
  result, silhouette IoU per view, geometry checks, provenance, per-iteration objective with
  protected and changed vertices, and a list of warnings (`clean` is true when there are none).
  Warnings cover a failed global fit, no accepted local correction, improvement under 1 %, IoU under
  0.95, a non-closed mesh, degenerate faces, a missing 3MF, and a model where every face is estimated.
- SKILL.md section "Full control over model creation" describes the loop: template, validate, run
  into a new directory, summary, one change per revision, keep the best.

## Unchanged

- `run` still refuses an existing output directory, so every revision is kept.
- No change to the reconstruction, the optimizer, the export or the CAD operations.

## Tests

- `tests/test_control.py`: 8 tests for the template, validation rules, summary warnings and the
  provenance warning.
