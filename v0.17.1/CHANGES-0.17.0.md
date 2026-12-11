# 0.17.0 — optional AI evidence and CAD verification

Independent implementation on top of 0.16.6; not recovered Codex work.
- Optional local SAM2 prompt inference, confidence-ranked masks, and overlap reports.
- Optional local Depth Anything V2 inference and least-squares anchor calibration; estimated depth is never marked measured.
- Kabsch rigid alignment of corresponding landmarks, multi-part geometry placement and AABB overlap screening.
- Conservative mesh repair with optional small-hole closure, before/after quality reports and 3MF re-import.
- CadQuery STEP round-trip solid validity, bounding box and volume comparison.
- Existing CPU pipeline retained; additional skill, CLI and tests. No weights or dependencies bundled. Actual SAM2 and Depth Anything inference unverified in the build environment. Assembly does not perform boolean union or semantic matching.
