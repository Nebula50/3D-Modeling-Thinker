# 3D Modeling Thinker

An AI-assisted 3D modeling toolkit for students, engineers, hobbyists and 3D printing enthusiasts.

## Install 3D Modeling Thinker 0.22.0

[Plugin ZIP](./3d-modeling-thinker-0.22.0.zip) · [TAR.GZ](./3d-modeling-thinker-0.22.0.tar.gz) · [Source](./v0.22.0/) · [Checksums](./SHA256SUMS) · [Changelog](./CHANGELOG.md) · [Results and limits](./verification/surfaces/REPORT.md)

Use the extracted plugin with your local plugin host. In Codex CLI with plugin support, add this checkout as a local marketplace using its absolute path and install the plugin.

```bash
codex plugin marketplace add /absolute/path/to/3D-Modeling-Thinker
codex plugin add 3d-modeling-thinker@nebula50
```

### Surface quality at creation time

The default fine profile generates a fresh triangulation, locally refines curved patches and checks sampled deviation from the CAD surface before export. Use the macro profile for closer inspection. The [surface guide](./v0.22.0/skills/parametric-3d-modeling/references/surfaces.md) covers single-solid STEP input, detail framing, optional scan denoising and the [OpenSCAD helper](./v0.22.0/skills/parametric-3d-modeling/examples/surface_quality.scad). Sharp design edges have independent shading normals in OBJ and digital views.

With the production environment below, run the private reference study from the parametric skill directory.

```bash
python examples/phone_fidelity.py phone-study
python -m production phone-study/jobs.json phone-study/out --workers 1
```

[Measured comparison on the same handset CAD](./verification/surfaces/REPORT.md) · [Local installation in Slovak](./INSTALL-0.22.0.md)

### P1S production

The optional Python workflow adds a resumable local queue for 30 job IDs per UTC day. Each printable part gets a geometry 3MF, STL, OBJ and, for analytic bodies, a verified STEP. Bambu Studio CLI opens the actual print 3MF. Each successful job has six or seven digital views and a private bilingual MakerWorld draft. No uploads or print commands are implemented.

```bash
cd v0.22.0/skills/parametric-3d-modeling
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-p1s.txt
export BAMBU_STUDIO=/opt/BambuStudio/bin/bambu-studio
export BBL_PROFILES=/opt/BambuStudio/resources/profiles/BBL
python -m production examples/p1s-30.json ./spool --workers 2
```

Set the paths for your installation. Read [the Slovak production guide](./v0.22.0/skills/parametric-3d-modeling/references/p1s.md) for setup, parameter ranges, queue recovery, validation and scoring. The catalogue accepts constrained Slovak and English briefs. Arbitrary designs require agent-authored CAD, supplied meshes or a reconstruction project. Single photographs support a deliberate relief with optional SAM and separately installed depth weights. Full photographic reconstruction needs calibrated evidence. Drawing support covers closed planar profiles.

Use the individual plate files in Bambu Studio with the profile recorded in the report. Status `review` means technical checks passed. No physical print, legal clearance or MakerWorld policy approval is implied. Missing slicing is marked `not_run`, and the CLI returns a nonzero exit code for incomplete work.

### Regular chat with Python

If the chat can read the plugin instructions but Python cannot open the bundled weights, **attach the [runnable ZIP](./3d-modeling-thinker-0.22.0.zip) with your photos**. Choose the file itself in the chat. A pasted link requires network access. The automatic GitHub source ZIP contains the whole repository and has a different layout. Only execute trusted release archives. See the [Slovak guide](./v0.22.0/skills/parametric-3d-modeling/references/chat.md).

The ZIP can run directly. From this repository root the following example uses a BMW render, a prompt box and a new output directory.

```bash
python 3d-modeling-thinker-0.22.0.zip examples/bmw/BMW-render.png bmw-check --box 48 185 1152 730 --offline --require-sam
```

Open `bmw-check/overlay.png` and inspect `bmw-check/report.json`. Check `transport`, `sam2_used`, `runtime_source` and `runtime_cache_hit`. The output field `engine_scripts` points to the staged Python scripts. The first run verifies the engine and prepares a local cache. Reuse its location with a different output directory for each subsequent photo. Keep bytecode disabled when importing from the verified cache.

The [standalone text launcher](./v0.22.0/skills/parametric-3d-modeling/scripts/chat_start.py) works with the mounted plugin, a verified release archive via `--archive PATH`, or a permitted GitHub fetch via `--download`. With only the script, no archive and no network, it can estimate a provisional foreground mask with OpenCV or SciPy. Strict `--require-sam` refuses substitutes. Review the overlay before modeling. SAM needs its actual binary data and a working runtime.

The ZIP includes ONNX Runtime for standard CPython 3.11–3.13 on Linux x86_64 with glibc 2.27+. The host needs NumPy, Pillow, SciPy, writable working space and permission to load native libraries. The chat needs Python access to the attached file. The launcher cannot change host permissions.

## BMW reference example

[![BMW revision 6 rendered in Blender from the exported GLB](./examples/bmw/BMW-render.png)](./examples/bmw/)

| Hand-traced reference | Projected model | Revision comparison |
|---|---|---|
| ![Reference silhouette](./examples/bmw/reference-mask.png) | ![Model silhouette](./examples/bmw/model-mask.png) | [![Comparison of revisions 5 and 6](./examples/bmw/BMW-porovnanie.png)](./examples/bmw/BMW-porovnanie.png) |

[Segment both wheels on CPU](./examples/bmw/#isolate-the-two-visible-wheels-with-sam-on-cpu) · [Open the illustrated comparison](./examples/bmw/) · [PDF in Slovak](./examples/bmw/BMW.pdf) · [Reference coordinates](./examples/bmw/reference.json)

The mean contour distance fell from **5.79 to 4.39 pixels** in one fitted view. Silhouette overlap rose from **95.92% to 96.89%**. The hand-traced reference was also used for fitting. These figures describe image agreement only. Physical dimensions and occluded surfaces need independent measurements.

## Verification

Run the optional suite with `python -m pytest` in the parametric skill directory. See [the measured 0.21.0 comparison](./verification/p1s/REPORT.md) for dependencies and test inputs. Create release archives from the repository root with `python build_plugin.py`.

### Historical 0.20.1 verification

- [105 tests passed](./verification/v0.20.1-tests.txt) on Linux with Python 3.12 and the optional test dependencies, models and stereo fixtures available.
- [ZIP and text-only checks](./verification/v0.20.1-sam.json) on Linux with CPython 3.13.5, glibc 2.41 and Python network calls blocked. CPU inference reproduced the [saved mask](./examples/bmw/sam-render-mask.png) and processed two more images with the verified cache. The [previous runtime check](./verification/v0.20.0-sam.json) covers all three Python versions of the unchanged engine.
- Run `python examples/bmw/recheck.py` with NumPy, SciPy and Pillow to verify the recorded contour measurements.
- Native Fusion, GPU execution and other chat environments were outside this test. Validate models before manufacturing.

Previous releases remain available in [v0.21.0](./v0.21.0/), [v0.20.1](./v0.20.1/), [v0.20.0](./v0.20.0/), [v0.19.0](./v0.19.0/), [v0.17.1](./v0.17.1/) and [v0.16.6](./v0.16.6/).

## About the project

My goal is to make advanced 3D modeling more accessible without depending on expensive external AI generation services.

The project gives AI specialized modeling procedures, geometry tools, mathematical calculations and verification methods to create and improve real 3D models.

## Main features

- Parametric 3D modeling and CAD operations.
- 3D reconstruction from reference photographs.
- Dimensional precision checks.
- Geometry inspection and verification.
- Automatic rendering of generated models.
- FDM 3D printing optimization.
- Multicolor 3MF export.
- Autodesk Fusion MCP integration in supported desktop sessions.
- Python scripts, examples and automated tests.

## How it works

The user provides reference photographs, approximate dimensions and specific requirements. The AI uses specialized modeling procedures and algorithms to generate, inspect and refine the 3D geometry.

## Applications

- 3D printing
- Engineering
- Prototyping
- Education
- Product design
- CAD automation

## Open work

More CAD families, calibrated photo validation with independent measurements, further print trials and testing on AMD hardware remain open.

## Author

**Radovan Müller (Nebula50)**

Founder, creator and developer of 3D Modeling Thinker.

Independent technical student and developer from Slovakia with an interest in engineering, electronics, astronomy, artificial intelligence and 3D printing.

## Contributions

Feedback, bug reports and improvements are welcome.

## License

MIT License

Copyright (c) 2026 Nebula50

Third-party components retain their own licenses. Each [ONNX Runtime wheel](./v0.22.0/skills/parametric-3d-modeling/assets/runtime/SOURCE.md) includes the Microsoft license and third-party notices. The [SAM 2.1 Tiny ONNX files](./v0.22.0/skills/parametric-3d-modeling/assets/models/SOURCE.md) are distributed under [Apache 2.0](./v0.22.0/skills/parametric-3d-modeling/assets/models/LICENSE.txt).
