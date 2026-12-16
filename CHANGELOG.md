# Changelog

## 0.22.0

* Generate fresh CAD triangulations with absolute deflection, local UV refinement, dimension and volume checks, sampled surface distances, bounded retries and a triangle budget. Added direct single-solid STEP jobs and automatic fine quality. A macro option increases detail.
* Validate local vertex displacement after STL and OBJ reload. Share angle-weighted normals across smooth regions and retain hard edges in OBJ and previews. Added physical detail framing and supersampling. Fixed shadow wrap at cropped image borders.
* Increased resolution for implicit sculpture, turned flutes, depth relief and calibrated volume reconstruction. Added adaptive panel sampling and optional bounded noise reduction for designated organic meshes.
* Added a dimensioned phone study, OpenSCAD helpers and nine automated regression tests. Retained the older verified photo engines and mobile launch tests. The standalone downloader now targets the 0.22.0 tag and isolates engines by verified content.

## 0.21.0

* Added a local production queue, content checks, repeatable job manifests and 30 distinct CadQuery, parametric mesh and implicit designs. Reuses the existing CAD operations, RECON3D, joinery, calibrated cameras, 3MF and color exporters.
* Added explicit routes for a single image relief, calibrated multiple views with optional depth, filled 2D profiles, DXF and existing projects. Added an optional DirectML provider for ONNX image models and CPU fallback in the new pipeline.
* Added CGAL self-intersection checks, vertex-link tests, opposing-wall rays, contact and orientation ranking, radial fit measurements, conservative mesh repair, retry and rejection. Added clearance-checked central splitting with two automatically positioned dowels.
* Added Bambu Studio CLI integration with flattened P1S settings, independent per-part slicing, measured import checks and G-code metrics. Missing or failed slicing cannot produce a publishing draft.
* Added assembly and print coordinates, STEP reimport with adaptive volume integration, PNG views from reopened 3MF, bilingual manual-review drafts, a documented internal score and regression tests.
* Fixed Manifold 4 cylinder arguments while keeping the legacy interface callable. Brought the installed 0.20.2 photo launcher improvements forward from the skill, including explicit photo batches and progress. Pinned the revised engine separately and retained verified 0.20 archive support.
* Kept older version directories and the native Fusion entry. The photo ZIP launcher still runs separately from the extracted production environment.

See [the production guide](v0.21.0/skills/parametric-3d-modeling/references/p1s.md) for limitations, calculation methods and commands. The historical CHANGES files describe previous releases.
