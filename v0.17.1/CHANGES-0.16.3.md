# 3D Modeling Thinker 0.16.3

## Global silhouette fit before local correction

- New `optimize.global_fit`: fits a per-axis scale (x, y, z, bounded 0.5–2) and a translation
  to the photo evidence with Nelder–Mead, using the same objective as `refine()`.
  It is kept only if it lowers the objective; otherwise the input geometry is returned.
- `run_job` runs it before local refinement when the whole model is editable (no
  `editable_parts`, no `editable_vertices`, no seed). Seeded or locally edited models are not
  moved globally, so correct parts are preserved. Disable with `"global_fit": false`.
- Moved faces are marked ESTIMATED (not RECONSTRUCTED) unless they were PRESERVED.
- The result is reported as `global_fit` in the run report (scale, translation, objective before/after, evaluations).

## Why

Local refinement stalled on a 13 % too-wide model: the width stayed at 83.7 mm (target 75 mm),
because the editable band was too narrow (246 vertices) and the top-view silhouette could not
see the width at the limb with perspective. Widening the band by two rings reached 78.1 mm but
still stopped. Finer line-search steps did not help. A global fit removes this basin problem.

## Measured (synthetic, plugin API)

- Width case (side + top silhouettes, 360x240, fov 20): width 84.86 -> 74.88 mm (target 75.0),
  objective 0.0672 -> 0.00037, 221 evaluations, about 11 s on a 1458-vertex mesh.
- Localized bulge case (15 % lower-front-right bulge, visible in the side silhouette):
  mean surface distance 1.65 -> 0.62 after global fit -> 0.57 after local refinement;
  max distance 5.05 -> 4.77.

## Known limits

- Local refinement recovers only a fraction of a localized bulge (max error 4.8 units of 5.0).
  The silhouette objective with the Laplacian regularizer smooths detail away. This is the next open step.
- A global fit assumes the whole shape is a scaled/shifted version of the model. It does not
  replace detail reconstruction.
- Silhouettes alone cannot see interior detail (for example a bulge on the top surface).
  Shading, depth, or more views are required for that.
- Costs about 50 ms per objective evaluation on the test mesh; the fit is capped by the time budget (min 30 s, 25 % of `time_budget_s`).
