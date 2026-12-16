# Changelog

## 0.21.0

* Added a local production queue, content checks, repeatable job manifests and 30 distinct CadQuery, parametric mesh and implicit designs. Reuses the existing CAD operations, RECON3D, joinery, calibrated cameras, 3MF and color exporters.
* Added explicit routes for a single image relief, calibrated multiple views with optional depth, filled 2D profiles, DXF and existing projects. Added an optional DirectML provider for ONNX image models and CPU fallback in the new pipeline.
* Added CGAL self-intersection checks, vertex-link tests, opposing-wall rays, contact and orientation ranking, radial fit measurements, conservative mesh repair, retry and rejection. Added clearance-checked central splitting with two automatically positioned dowels.
* Added Bambu Studio CLI integration with flattened P1S settings, independent per-part slicing, measured import checks and G-code metrics. Missing or failed slicing cannot produce a publishing draft.
* Added assembly and print coordinates, STEP reimport with adaptive volume integration, PNG views from reopened 3MF, bilingual manual-review drafts, a documented internal score and regression tests.
* Fixed Manifold 4 cylinder arguments while keeping the legacy interface callable. Brought the installed 0.20.2 photo launcher improvements forward from the skill, including explicit photo batches and progress. Pinned the revised engine separately and retained verified 0.20 archive support.
* Kept older version directories and the native Fusion entry. The photo ZIP launcher still runs separately from the extracted production environment.

See [the production guide](skills/parametric-3d-modeling/references/p1s.md) for limitations, calculation methods and commands. The historical CHANGES files describe previous releases.
