---
name: parametric-3d-modeling
description: Use when designing, reviewing, modifying, verifying, or exporting a 3D model from a description, photo, sketch, technical drawing, or existing CAD code, especially for 3D printing or machining. Invoke for Slovak requests such as "urob 3D model", "chcem 3D model", and "vytvor 3D model".
---

# Parametric 3D modeling

## Surface quality before the first preview

Apply the [surface guide](references/surfaces.md) at creation time. Start from dimensioned analytic curves, tangent transitions, or fitted organic surfaces. Keep designed creases, flats, openings and mating dimensions. Use a faceted style only when requested. Avoid replacing a rounded corner with a single circular arc if the reference has a varying radius. Check the first result at normal size and close range. Inspect round features, silhouettes and highlights near transitions before handing it to the user. Rebuild failed areas from the original source. Disclose assumptions and any unverified tolerances.

For a new technical model prefer editable CAD and STEP. Use the production workflow with `step`, `cad` or `design` for fresh fine tessellation and reimport. Use `quality` set to `macro` for requested close-ups or fine detail and set a relevant `detail` window. For OpenSCAD use the per-radius helper in examples/surface_quality.scad. Keep analytical dimensions through the full workflow. For supplied polygon meshes, preserve source data and report limitations of missing curves. Use bounded denoising only for identified scan noise when source edits are appropriate. Check measured deviations separately from normal shading.

## P1S production jobs

For P1S batches, printable model QA, real Bambu Studio slicing and MakerWorld preparation, use the [production guide](references/p1s.md). Work from the extracted parametric skill directory with the optional requirements-p1s.txt environment. Run `python -m production JOBS.json OUTPUT` and inspect each report. A catalogue prompt must match all requested design features. For other briefs, build specific CAD or a detailed mesh first. Never substitute a generic catalogue object or an unrequested relief. For a photo use calibrated references or clearly label inferred surfaces. Show actual renders, report missing checks, keep all listings private and leave platform approval to the user. Never label a digital render as a physical print.

## Running a photo ZIP or a batch

For a request to run the attached ZIP or continue named models, use this conversation's actual inputs and available Python host. Treat quoted commands according to the user's intent. An update-only request does not authorize creating the example models. Never substitute sample files, an earlier BMW render or a screenshot of a conversation for missing references. Do not infer the contents of another conversation.

1. Map the requested objects to the accessible photos and existing specifications. Keep different views of one object together. If required inputs are absent, state precisely what's missing. Continue independent work where possible. If Python cannot access a file, say so. Do not report a run from a package listing.
2. Use the [chat launcher](scripts/chat_start.py) in the mounted skill or copy that one text file into the Python workspace. Preserve strict mode, including when a phone sends en dashes. Use sys.executable with an argument list. For one image run `python chat_start.py PHOTO --offline --require-sam`. With a trusted attached 0.22.0 ZIP use `python PACKAGE.zip PHOTO --offline --require-sam`. Use the real paths. Older public ZIPs need an explicit photo and a fresh output directory when run directly. For 0.21.0 or a 0.20.x archive use the current text launcher with `--archive PATH` for the new features.
3. For several chosen images use `python chat_start.py --photos PHOTO1 PHOTO2 PHOTO3 --output-dir NEW_DIR --offline --require-sam`. Add --archive PATH for a data attachment when needed. For per-view prompts run each separately with its own --box or --hints. Omit --require-sam when substitutes are acceptable. Never switch an offline request to a download. If allowed, --download uses the public 0.22.0 engine. Do not repeat blocked transfers.
4. Check stderr, progress.json for batches, and every successful report.json and overlay.png. Report actual progress or a specific failed input. For model requests continue in the same task from the reviewed masks through geometry, export, reimport and a preview from each exported model. Track requested models separately from images. A completed segmentation job is only a mask stage. Do not stop at segmentation when modeling is requested and possible.

- With no binary route, run the standalone file offline for a provisional OpenCV or SciPy mask. Continue ordinary modeling with available geometry tools and reviewed masks even if SAM is unavailable. For explicit SAM requirements add `--require-sam` from the start. Only count sam2_used=true. If no weights can reach Python, explain the limit and link the [one-file attachment](https://github.com/Nebula50/3D-Modeling-Thinker/raw/refs/tags/v0.22.0/3d-modeling-thinker-0.22.0.zip). A link alone is insufficient on a network-disabled host. Never require a separate runtime ZIP. Inspect overlay.png and report.json. When available use engine_scripts for subsequent RECON3D and CAD commands. Segmentation alone does not produce a model.

Use the user's language in the conversation. Write identifiers and code comments in English. Use the user's existing CAD stack and conventions when editing an existing project.

## Regular chat with a photo

Use the [chat entry point](references/chat.md) first for ordinary photo modeling, including Slovak requests. Run `python scripts/chat_start.py PHOTO NEW_OUTPUT_DIR --offline` from this skill directory or use the absolute script path. Select a box or part prompts from the image. SAM 2.1 Tiny itself can use the CPU. Review the overlay, pass the resulting mask to RECON3D and continue through export and reimport. Do not pause a general modeling job for an optional accelerator. Verify the backend from report.json. If the user requires SAM, use --require-sam. Skip resegmentation for an existing reviewed mask.

## Work on the user's own computer

For requests to work on the user's PC or Mac, use the local project selected in
ChatGPT Desktop or a project on a host paired through ChatGPT Connections. Read
[Local workstation setup](references/local-workstation.md) for pairing, a project
check and the first local Blender render.

Confirm the active project's actual path and run the bundled `local_workstation.py`
doctor command there. A Cloud shell verifies only the Cloud machine. When the
user requests their own computer and the active session is Cloud, identify host
pairing and project selection as the unfinished step. Claim a local file or
application operation only after it succeeds on the selected host.

Use the bundled helper for Blender previews from supported project files. Use the
`native-fusion-modeling` skill and its configured localhost MCP server for native
Autodesk Fusion work. Existing CAD and RECON3D workflows can run on the chosen
host when their dependencies are present.

## Photo reconstruction and local correction

Read the [camera, panel and audit guide](references/reconstruction-audit.md) for the combined workflow.
Prefer `PYTHONPATH=scripts python -m recon3d pipeline PROJECT.json NEW_DIRECTORY` for preflight, execution
and summary. For failed registration, use reviewed masks and explicit camera priors only where supported.
For panel assemblies, use `python -m recon3d panels ASSEMBLY.json NEW_DIRECTORY` and inspect the seam report.
Separate view-dependent measurements from physical accuracy. Preserve correct components by locking
the edit region. Keep nominal scaling separate from geometry optimization.

Before designating any output as ready, inspect that exact reopened file. Use
`python scripts/audit_geometry.py inspect FILE --purpose print` for print meshes, adding
`--assume-mm` only for confirmed mm inputs. For a single fused printable solid use
`python scripts/audit_geometry.py export-stl SOURCE.step NEW.stl`. A blocked, failed or
incomplete check cannot establish printability. Use the Blender audit for GLB and OBJ appearance.
Include a preview rendered from each exported deliverable. Check corrections on both the full object and relevant parts.


For a fender, wheel arch or body-panel correction, run the dedicated
[per-panel fender workflow](references/fender.md). Identify the same panel in each
photo, measure the wheel opening, fit its independent surface and compare
same-camera renders with the references. Use verified panel seams and crease
observations to constrain the control points. Check the interior depth error and
confidence alongside the silhouette before integrating the panel with the body.

For geometry from photos or comparison of an existing mesh against photos, use the bundled
RECON3D CPU workflow before making manual geometric estimates. Use the user's scale, color
count, supplied calibration, existing model, part names and any verified matching landmarks.
Review masks, reflections, occlusion and overlap. Automatic pose needs matching textured
areas across views. When matching fails, use supplied landmarks, a registered camera,
aligned depth or an existing model with camera references as applicable.

Run `PYTHONPATH=scripts python -m recon3d run PROJECT.json OUTPUT_DIRECTORY` from the skill folder.
For a first photo inspection use `python -m recon3d analyze` with the same `PYTHONPATH`.
See [the RECON3D guide](references/recon3d.md) for project fields, examples, reports and prerequisites.
See [the development specification](references/recon3d-development.md) for the BMW problem and
the status of each requested area. Follow [the reconstruction rules](references/recon3d-rules.md) for geometric fidelity,
measurement provenance, required iteration metrics, tests and development backups.

For local correction set `editable_parts` or `editable_vertices` from verified mismatches. Reuse
the original coordinate system and scale unless the user asks for rescaling. Inspect per-view
and per-part measurements, the confidence maps, clipping, and the best accepted revision.
Explain which surfaces the images constrain and which rely on assumptions. Deliver the populated
output directory with the render taken from the reopened 3MF or editable mesh and the JSON report.

## Full control over model creation

You run the whole creation loop yourself; the user does not have to script it. From the skill folder, with `PYTHONPATH=scripts`:

1. `python -m recon3d template` prints a starter project. Start from it.
2. Write the project with real photo and mask paths, then `python -m recon3d validate PROJECT.json`. Fix every error before running. Read the warnings: an unknown key is ignored by the run, so it is usually a typo.
3. `python -m recon3d run PROJECT.json OUTPUT_NEW` always writes to a NEW output directory (`out_01`, `out_02`, ...). The run refuses to overwrite; keep every earlier revision.
4. `python -m recon3d summary OUTPUT_NEW` reads `best_objective`, `local_improvement_percent`, `local_accepted`, `global_fit`, `view_iou`, `geometry`, `provenance` and `warnings`.
5. Change one thing per revision and rerun into a new directory. Typical responses to warnings:
   - silhouette IoU below 0.95: check the masks first (overlay them on the photo), then raise `max_image_side`;
   - global fit did not lower the objective: check the masks and the camera (`K` or EXIF); do not force it;
   - no local correction accepted: check `editable_parts` and `editable_vertices`, try `iterations` 12 and `time_budget_s` up to 180;
   - no camera, `K` or EXIF focal: supply `K` (horizontal focal in pixels) or `camera` when known; otherwise say that the 55° assumption dominates the shape error;
   - no `size_mm`: add it for a printable output.
   - every face estimated: the shape comes from silhouettes alone; say so to the user and suggest more photos or depth maps before claiming a reconstruction.
6. Stop when the warnings are resolved, when the local improvement is under 1 % in two revisions in a row, or when the user is satisfied. Name the best revision directory.

Rules for this loop:
- Keep every revision. Tell the user which directory is best and why.
- Do not claim real-world accuracy from silhouettes. They show only the outline; interior and surface detail are not measured. Report `provenance`: which surfaces are reconstructed and which are estimated.
- Give the user a short table of revisions (directory, `best_objective`, warnings) in their language.
- Deliver `model.3mf`, `preview.png`, `report.json` and the summary of the best revision.

## Slovak chat shortcuts

Start this workflow when the user asks to model something using “urob 3D model”, “chcem 3D model”, “vytvor 3D model”, or a natural variant such as “sprav 3D model” or “namodeluj mi”. Interpret phrases regardless of case, punctuation, or whether the user continues with the name of the object in the same sentence. A phrase merely quoted or discussed as an example is not itself a modeling request.

- Use the description, dimensions, references, and attachments from the current conversation. If the shortcut is the whole message and no object was established, ask one concise question in Slovak for the object and its intended use. Do not invent a model or require the user to repeat inputs already given.
- If the user names the object or attaches enough information, start the normal workflow. Use available reference lookup, reach the modeling checkpoints, and show actual progress and previews in chat where supported. For a revision, use the existing model and its parameters when available.

## Work through evidence and checkpoints

Make progress visible in the conversation while a multi-stage model is being built. Send short user-facing progress messages even when the host also offers a task list. Use the user's language. For a small fully specified edit, combine stages that can be handled together.

- Before beginning tool work, say which concrete stage or part you are starting. During longer operations, post updates at meaningful transitions or whenever a finding or blocker changes the next step. A useful update identifies the current part or operation and a verified result, an actual issue, or the next action.
- When a search or check completes, report the relevant finding. Mark a milestone complete only after doing its work. Link actual previews, reports, and model files once available and useful. If a render or export is still underway, describe its actual status without claiming it is ready.
- For longer jobs, close with a compact record of completed stages and remaining checks. Use host-provided activity controls when available. Describe actions and evidence in plain language and avoid inventing activity events or claiming control of a native activity panel.

Example progress messages, only when they reflect actual work: “I found the drawing for the requested revision. I’m now testing the opening in a single cross-section.” “The test STL reopened correctly and the opening measures 10 mm. I’m applying the same profile to the remaining sections.” “The final STL and preview are ready. I’m checking the exported dimensions.”

1. **Identify the job.** Confirm the intended object, variant, purpose, scale, deliverable, and what must fit. Read supplied files and identify dimensions, visual features, and unknowns that could change the geometry or fabrication.
2. **Research the unknowns that matter.** When information is missing and tools are available, look it up before relying on an assumption. For a named object, start with the manufacturer and exact model, year or revision. Use the user's measured mating geometry, drawings, and official specifications for dimensions. Use pictures from different angles for the silhouette and details. Confirm that specifications and pictures refer to the same variant. Record the source and page or dimension callout when available. Resolve conflicts that affect fit or shape, or label them and measure or ask only where needed. Revisit sources later when an affected detail is still uncertain. For examples and evidence labels, see [Worked planning examples](references/planning-examples.md).
3. **Check the actual tools.** Verify that the needed backend, exporter, and inspection tools can run in the current environment. Try a small export and reopen it when the format or backend is uncertain. If a capability is missing, choose an available path that preserves the user's key requirements. State any tradeoff and keep unavailable checks pending. Use an existing CAD or mesh workflow where practical. Consider a small NumPy mesher only when controlled geometry and available tooling make it appropriate.
4. **Plan the geometry and decide whether to build.** Establish the coordinate system, proportions and key interfaces, then outline an ordered feature tree. For complex curved work, study the side/top/front silhouettes and place cross-sections at meaningful transitions. Plan cutouts, supports, connections, and material or color regions where required. Proceed to full modeling when the critical inputs are sourced, measured, or usable within explicitly stated assumptions, the representation is chosen, and the export and key checks have a feasible path. When an unknown blocks a reliable functional result, ask a focused question and continue independent work or a clearly labeled preview. A fully specified task can proceed directly once the relevant conditions hold.
5. **Build and check in stages.** For a risky model, first generate a coarse base or prototype the most uncertain operation, such as a wheel arch, a joined section, a thin wall, or a tight fit. Check it against a real dimension, a view, or a geometry test. Build primary volume, transitions, cutouts, and interfaces before applying repeated detail and presentation features. Save a working checkpoint before a fragile operation. If a check fails, isolate the failed feature, fix the geometry or revisit its source, and rerun affected checks. Keep valid stages available for recovery.
6. **Inspect and deliver.** Reopen the exported model where possible. Measure critical dimensions and render front, top, side, or isometric views as useful. Compare those views to the references and check that expected parts connect, that clearances exist, and that intended openings remain open. Report the source-backed dimensions, assumptions, tests, and remaining gaps with the files.

## Define the part

1. Identify the purpose, manufacturing process or target application, and mating parts. Separate critical dimensions such as mounting patterns, interfaces, fits, and minimum walls from cosmetic dimensions. Ask up to three short questions when a missing critical dimension prevents a reliable functional model. If a preliminary design can proceed, label its assumed dimensions and make them easy to change.
2. Default to millimeters, a right-handed coordinate system, and Z up. Put the origin at a meaningful datum, such as the center of the mounting face or the bottom center. State the conventions when delivering a technical model.
3. For a named object, use manufacturer drawings or datasheets where available. Cite reference dimensions and distinguish specified, measured, and estimated dimensions. Use photos for shape and proportions. A known dimension can establish approximate scale, but perspective and hidden surfaces limit accuracy. For a user sketch, repeat the critical dimensions read from it and flag ambiguous callouts.
4. Outline the features before writing code. Identify the primary body, additions, cuts and repeated features. Use a simple extrusion, revolution, or mirror where it describes the geometry cleanly. Include a small diagram when it helps establish the layout.

## Use Autodesk Fusion commands in this plugin

For a request that names a Fusion command or asks for a Fusion-style workflow, read [Fusion command integration](references/fusion-integration.md). Resolve ambiguous names by workspace and intent, for example Solid Loft versus Surface Loft. Use the included catalogue to look up the proper command and its available execution route. For a supported CAD job, use the bundled runner to perform real geometry operations and verify the exported STEP. Continue using the existing modeling, precision, color, print, and preview workflows where they meet the requested result.

For a native Autodesk-only command, provide its actual workspace, inputs, and the next step or needed file. Use a connected native environment only if the host offers one and it is authorized. Do not report a Fusion history, simulation, CNC program, or PCB operation as executed based on a CAD approximation or a catalogue match. A STEP handoff preserves supported solid geometry; the editable operation sequence for the local runner remains in the source JSON.

## Find a modeling library for the task

Choose the capability the job needs. From the skill directory use `python scripts/cad_operations.py --tools TASK` for fast detection. Supported tasks are `step`, `mesh-check`, `self-intersection`, `preview`, `color-3mf`, and `scad-stl`. Check only the relevant tasks. Use `--verify` to exercise the preferred candidate when a working backend is uncertain. Reuse a verified selection for the current environment and task, and recheck when the environment changes or an operation fails. A successful real operation already verifies its own path.

For an exact package or import name, use `--library NAME`. Use `--online` for an explicit lookup of a public PyPI project when local information is insufficient. Report the installed version, discovery, and the actual operation verified when relevant. If the task requires a technique outside the registry, consult its official documentation and verify a representative operation. Use the existing export, precision, color, preview, and FDM workflows normally after selection.

The JSON CAD runner uses CadQuery. If the STEP probe selects build123d instead, create the requested geometry with its Python API and reimport the result using that backend. See [Fusion integration and repeatable exercises](references/fusion-integration.md).

## Choose a tool and build

- For OpenSCAD print designs, use per-feature segment counts from the surface guide. Put named parameters at the top and group interface dimensions, cosmetic dimensions, and tolerances. Derive related values from these inputs. Use modules for meaningful parts or features and choose tessellation for the required accuracy.
- Use CadQuery or build123d for solid CAD and STEP when appropriate. Use Blender Python for complex meshes or visualization and Three.js for an interactive browser preview when requested.
- Build the primary body first and then add features, cuts, rounds, and chamfers. In OpenSCAD, extend through-cutters beyond the faces and give joined solids a small overlap where needed to avoid coincident faces and zero-thickness geometry.
- Choose tolerances for the actual process, fit type, material, and equipment. State whether clearances apply per side or across the whole feature. Positive clearance and interference have different purposes. For FDM, consider wall thickness, print orientation, overhangs, and support. For CNC, consider tool radius, access, and hole depth. For laser cutting or sheet metal, include kerf or bend allowance when relevant. Treat generic manufacturing values as starting points and prefer real part specifications.
- For assemblies, model distinct parts separately. Add an assembly view and a print layout when useful. Preserve shared mating parameters so the parts stay aligned when dimensions change.

## Shape rounded edges and continuous joints

- Clarify whether the user wants rounded exposed corners, a local blend along a joint, or a more sculpted form. Preserve the relevant mounting datums, mating faces, openings, wall thicknesses, and envelope. For material intended to become one physical part, create connected geometry and verify the expected number of solids. For separately moving pieces or distinct material regions, preserve the required interfaces. Use flush shared boundaries or compatible named bodies where the target format and manufacturing method require them.
- For a mechanical joint, fuse the connecting features first and apply a fillet to the actual seam on the resulting solid. Use a concave blend at the foot of a boss or rib and convex rounds on relevant outside edges. Select edges by the geometry or stable references and check the selection before applying. Use a named radius scaled to the part and available material. A bevel may be appropriate where requested for production, but has a different visual result.
- For a sculpted joint or a large change in section, shape the transition across the overall body. Use fitted cross-sections, lofts, sweeps, or a surface blend with appropriate tangent or curvature constraints when the backend supports them. Match section orientation and feature correspondence, inspect silhouette and section views, and use real geometry for smoothness. Shading normals alone cannot smooth the exported shape. Avoid placing separate primitives with a sharp intersection when the intended form is continuous.
- Keep a working checkpoint before a fragile fillet or loft. If a blend fails, isolate affected edges, review short edges, available radius and profile order, and retry with a documented valid radius or rebuild the transition with suitable profiles. Preserve functional tolerances and note a change to an explicitly requested radius. Reopen the output, check the intended solid count and validity, and remeasure affected features after blending. Use matching before and after views if the change is important to the user.
- The [CadQuery example](examples/blended_support.py) generates a sharp joint, a fused part with a filleted joint, and a continuous loft, then reopens and checks the STEP solids and bore dimensions. Run it with an output directory and optionally `--bore-mm` or `--fillet-mm`.

## Plan precision and compute for demanding models

Use **0.001 mm absolute dimensional precision** as the default digital modeling and export target
unless the user specifies another value. Use millimeters for metric jobs. Keep full precision throughout
calculations. Measure critical dimensions and curved-surface approximation on the digital result.
Read [the dimensional precision guide](references/dimensional-precision.md) for CAD, tessellation,
export checks and the evidence required to confirm a physical dimension.

- Estimate the exported bounds in the file's actual coordinates and units. Identify the smallest functional detail and the allowed absolute error for critical measurements. Use the default target when the job supplies no other tolerance. Clarify or report any necessary assumption about units. STL has no unit metadata, so state the units used on export.
- For binary STL, run `python3 scripts/stl_precision.py --max-coordinate-mm MAX_ABS --min-feature-mm FEATURE --tolerance-mm TOL` using the script beside this skill. Provide the largest absolute coordinate across the exported axes in millimeters, including placement. For an STL exported in another unit, calculate with those numeric coordinate, feature, and tolerance values using the script's generic option names. The result estimates the float32 spacing and a conservative rounding bound for a difference between two axis coordinates. It does not account for tessellation, kernel tolerances, or manufacturing error. For millimeter jobs, use `--tolerance-mm 0.001` unless the job specifies another value.
- If the format's resolution is insufficient or close to the requirements, prefer STEP for analytic solids when the consumer supports it. For a required STL, consider placing individual parts near their local origins and recording the assembly placements separately. A very large individual part can still exceed the precision budget after centering. Reimport the chosen export and measure the critical features in the intended units. If tolerances are missed, report the measured discrepancy and keep the result marked as unverified for that use.
- For dense meshes, complex Booleans, scans, or large patterns, check the available backend and resource budget. Run a small representative trial of the heaviest operation, then increase fidelity and measure time and memory as appropriate. Do not assign a fixed triangle limit. Consider input topology, overlapping surfaces, the size of intermediate results, and available RAM. Keep the high-resolution source and use a separate simplified preview if it helps. Use simplified geometry for final export only when the required surface and feature tolerances still hold.
- Use Blender for dense or organic meshes, and a solid CAD kernel for precise parametric solids. For mesh Booleans, try a supported Manifold backend on suitable manifold operands; check the backend and version rather than assuming it is available. Blender's Exact solver is useful for overlapping operands, with a higher compute cost. Repair invalid input on a copy or select a suitable tool, compare against the original, and rerun checks after changes.

## FDM checks for small parts and textured surfaces

- When the user specifies structural fineness by feature count, state how that count maps to the design, such as discrete relief elements on a fixed surface. Count the actual features separately from tessellation triangles. Keep part size, active surface, and relief height fixed when comparing densities, unless the user specifies otherwise. Report pitch, narrowest feature width, gap, and relief height measured from the exported geometry when possible.
- Use the supplied print profile for nozzle, extrusion width, line count or minimum wall, independent gap, layer height, and fit allowance. If testing without a supplied profile, label the illustrative values and the conclusions as estimates. Compare measured wall or feature widths and gaps to their individual thresholds. On arbitrary input meshes, use a suitable wall-thickness method or label the thickness check as pending. Report measurements from known CAD surfaces when available.
- For geometry designed to slide, snap, or fit after printing, express fit clearance in named parameters and specify whether the value is per side or across the whole feature. Check actual mating dimensions and clearance in the intended assembly position. A passing clearance measurement is distinct from a slicer check or physical fit test.
- For a closed binary STL in millimeters with outward face winding, run `python3 scripts/fdm_overhangs.py MODEL.stl --angle 45` using the script beside this skill and NumPy. Substitute the profile's limit in degrees from vertical. The script compares the six axis-aligned orientations, measures downward-facing area above the limit, excludes facets on the build plane, and reports degenerate triangles. Treat this as a geometry check. For choosing an orientation, also consider bed contact, bridges, support placement, surface quality, and strength in the slicer.
- For comparisons, include a top view or detail close-up with a consistent scale and mark areas that exceed the chosen profile. Report whether the result was measured, sliced, or physically printed.

## Use one color or several

- Recognize plain-language requests such as “jednofarebne”, “jednoliato”, “jedna farba”, “viacfarebne”, and “každá časť inou farbou”. Use one shared color in uniform mode. In multicolor mode assign named palette entries to explicit parts or regions. Reuse user-provided colors. Use a labeled editable palette when the user requests multiple colors without specifying shades. Preserve the existing geometry on color-only changes.
- For a flush inlay or printable joined shape, design adjacent closed material volumes in the same model coordinates with properly matched shared boundaries. Check intended contacts and overlaps in the source CAD. For a uniform printable model, fuse into one solid when the design requires it and the geometry supports it; a uniform display color alone does not change solid count. Preserve separately moving parts and any required material interfaces.
- Choose a format that supports the target workflow: 3MF for named printable color or material regions, GLB materials for a visual model, or a colored CAD assembly in STEP when the chosen tools support it. Standard STL carries no portable color assignment. If it is requested for multicolor printing, deliver named, aligned STL files plus a color mapping for the regions. A 3MF display color does not assign physical filament slots in every slicer. Report what the printer or slicer workflow actually confirms.
- For aligned, closed binary STL regions in millimeters, the bundled `scripts/export_color_3mf.py` supports both modes with NumPy and lib3mf:

```bash
python scripts/export_color_3mf.py colors.json model.3mf --mode multi
```

Use `--mode uniform` for one shared color. The JSON input uses `uniform_color` and a `parts` array with `name`, `stl` (relative to the JSON file or absolute), and `color` in `#RRGGBB` format. Example:

```json
{
  "uniform_color": "#4CB9B0",
  "parts": [
    {"name": "Base", "stl": "base.stl", "color": "#244876"},
    {"name": "Inlay", "stl": "inlay.stl", "color": "#F9CE69"}
  ]
}
```

The exporter groups the regions in one assembly without moving them and reopens the 3MF to check region names, colors, and mesh counts. Independently validate geometry and assembly fit as appropriate. For a preview, use the actual saved colors and geometry when possible. Keep visual colors distinct from manufacturing material specifications.

## Show the evolving model in the conversation

When the user asks for an ongoing visual preview, render the actual geometry and share each useful checkpoint as soon as it is ready. For a substantial model, aim for a first coarse silhouette, a view after the major shape or joining operation, and a final view from the delivered geometry. Add a closer or sectional view for a critical interface, clearance, or visible defect when it helps. Combine stages for simple parts. Post a short note with what changed and link the actual PNG or use the host's supported image display. Keep intermediate images under distinct filenames so earlier chat links continue showing the correct stage.

Use the same view, scale, and framing across comparisons when feasible. For an STL with Blender available, run the bundled script from this skill directory:

```bash
blender -b --factory-startup --threads 2 --python-exit-code 1 \
  --python scripts/render_checkpoint.py -- stage-01.stl stage-01.png --view iso \
  --bounds -16 -12 -2 16 12 26
```

Replace the example bounds with the shared envelope in the model's actual coordinates. The script supports isometric, front, side, and top views and requires Blender with `bpy.ops.wm.stl_import` and a working Workbench renderer. A native CAD, OpenSCAD, or another verified renderer is appropriate where already available. For a slow mesh use a lighter copy derived from the same geometry for preview, label it accordingly, and separately validate the full export. Label intentional approximations and distinguish visible observations from computed clearance or geometry checks. Treat the previews as discrete checkpoints and report an unavailable renderer honestly.

## Check the complete workflow before delivery

Prioritize correct geometry, working code, and reliable assembly fit over returning the first runnable version. Scale verification to the model's complexity and consequences.

- Keep critical dimensions, fit allowances, datum positions, and units explicit. Derive shared interface dimensions from a common named parameter where practical. Define per-side clearances distinctly from total gaps and check the permitted parameter range. If a valid parameter change would break a dependent feature, update the dependency or surface a clear error.
- Run the actual entry point with its expected inputs and dependencies. For a parametrized model, run the nominal configuration and at least one valid change that exercises a significant dependency when feasible. For an assembly, check critical mating faces, screw patterns, clearances or intended contact, and interference in the relevant assembly or movement positions. Verify that changing a shared parameter is reflected in every affected part. A numerical fit check and a physical fit test are separate results.
- Run generation, export, and reimport from the same source and settings. Verify the files and references the user will actually receive, and measure critical dimensions or interfaces after reopening. If a check fails, diagnose and repair the source, regenerate dependent outputs, and repeat affected checks. State the actual limits of the validation, including checks that required a tool or physical sample that was unavailable.
- Keep the handoff reproducible. State the entry command or normal opening procedure, prerequisites, and key parameters when needed. Use descriptive names and preserve existing interfaces when revising a working project.

## Verify and deliver

- For every delivered 3D model, render the actual exported geometry and include the view with the model files. Reopen or import the export first. Use the existing mesh renderer for supported formats or a CAD renderer for STEP and other solids. When an export or renderer is blocked, report the missing preview and the concrete blocker.
- Check the generated geometry where tools are available. Compare the bounding box and critical dimensions to the brief. Check applicable clearances, minimum walls, edge distances, fastener and tool access, and part collisions. For print meshes, check closure and edge and vertex manifoldness where applicable. Check self-intersections and zero-area triangles separately; paired edges alone cannot detect those defects. Use a suitable mesh validator, such as Open3D or CGAL, when available. For STEP solids, run a validity check using the CAD kernel after reimport. Record the checks performed, their results, and any checks still pending. Inspect useful views if a renderer is available. Report computed checks with values and identify estimates and checks still pending.
- Provide the editable source and, when requested and feasible, export the generated model as STL or 3MF for printing, STEP for solid CAD exchange, or OBJ or GLB for mesh workflows. Export from the same model that produced the source so they agree. Verify that the export exists and can be reopened when the environment supports it. If the required backend is unavailable, provide runnable source and identify the export or verification that remains pending.
- Keep the handoff brief. Include the files or complete runnable code, the key parameters, and relevant assumptions. On revisions, inspect the existing model, update the affected features, preserve unrelated behavior, and rerun checks affected by the change.
