# 3D Modeling Thinker 0.16.4

## Fine line-search steps (fixes "no geometry change" on real models)

- The local line search tried only steps 100 %, 45 % and 20 % of the correction. On a BMW run
  every candidate was rejected by the triangle-fold protection, so the geometry never changed,
  even at 187 820 triangles. Per-step counts of problematic triangles in that run: 151 at 100 %,
  50 at 45 %, 21 at 20 %, 10 at 10 %, 3 at 5 %, 0 at 1 %.
- New step list `LINE_SEARCH_SHRINKS = (1, .45, .2, .1, .05, .02, .01)`. A candidate is still
  accepted only if the objective decreases and no triangle folds.
- Tests: `tests/test_line_search.py` (2 tests). The fold-accept test fails with the old steps and passes now.
  Full suite: 37 tests OK, 3 skipped (unchanged).

## Notes

- On the synthetic width case, global fit + refinement gives the same result as 0.16.3 (74.88 mm).
  Refinement alone still stops at 83.7 mm, because the detected editable band is narrow.
  This is a separate limit (see 0.16.3 notes), not a fold-protection problem.
- The BMW effect is not verified here; the change is based on the histogram from that run.
- More candidates per iteration cost more evaluations; the time budget still bounds the run.
