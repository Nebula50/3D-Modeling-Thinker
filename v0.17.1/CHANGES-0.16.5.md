# 3D Modeling Thinker 0.16.5

## Local protection of folding triangles (the "no geometry change" bug)

- Before: if a candidate step folded any triangle, the whole candidate was rejected. Two
  degenerate triangles therefore blocked every step, even 1 % of the correction (synthetic run,
  iteration 6: 0 candidates evaluated).
- Now: the vertices of folding triangles are frozen for that candidate (up to 3 rounds), and the
  rest of the step is kept. The candidate is still accepted only if the objective decreases.
- `iterations[].protected_vertices` in report.json shows how many vertices were frozen.

## Measured (synthetic two-view job through the CLI)

- Iteration 6 is now accepted (24 protected vertices).
- Objective 0.000726 -> 0.000523 (about -28 % from the global-fit state; 0.000647 with 0.16.4).
- Silhouette IoU 0.9997 / 0.9997, closed edge-manifold mesh, 0 degenerate faces.

## Tests

- `tests/test_line_search.py`: the fold test now checks that the accepted result has no folded
  triangle, that the step was kept (most vertices moved), and that protection was used.
- Full suite: 37 tests OK, 3 skipped.

## Known limits

- Verified only on the synthetic case; the BMW run is not reproduced here.
- Iterations 1-3 (coarse phase) are still rejected by the objective, not by folding.
