# 3D Modeling Thinker

An AI-assisted 3D modeling toolkit for students, engineers, hobbyists and 3D printing enthusiasts.

## Install 3D Modeling Thinker 0.20.0

**[Download the plugin ZIP](https://github.com/Nebula50/3D-Modeling-Thinker/raw/refs/heads/main/3d-modeling-thinker-0.20.0.zip)** · [TAR.GZ](https://github.com/Nebula50/3D-Modeling-Thinker/raw/refs/heads/main/3d-modeling-thinker-0.20.0.tar.gz) · [Source](./v0.20.0/) · [Checksums](./SHA256SUMS) · [Changes](./v0.20.0/CHANGES-0.20.0.md)

Each plugin archive contains 107 files including both manifests, four skills, the pinned SAM 2.1 Tiny weights and three CPU runtime wheels. The green GitHub **Code** button downloads the full repository with older releases. Use the plugin ZIP above for just this version.

In a Codex CLI with plugin support, run these commands to install from this repository.

```bash
codex plugin marketplace add Nebula50/3D-Modeling-Thinker
codex plugin add 3d-modeling-thinker@nebula50
```

For regular chat, see the [Slovak photo guide](./v0.20.0/skills/parametric-3d-modeling/references/chat.md). The host needs Python execution and access to the plugin files. Photo analysis uses NumPy, Pillow and SciPy. SAM runs on CPU through ONNX Runtime. For standard CPython 3.11–3.13 on Linux x86_64 with glibc 2.27+, the plugin includes its own runtime. The offline photo command requires a writable working directory and permission to load native libraries. Other hosts can use a compatible installed runtime or the existing offline kit where applicable. OpenCV and SciPy fallback methods are available for general requests. Use `--require-sam` when only SAM is acceptable.

### Check SAM on CPU

From the repository root, use a fresh output directory for each photo. This example uses the BMW render, a box in pixels and a shared writable cache.

```bash
python v0.20.0/skills/parametric-3d-modeling/scripts/cloud_photo.py auto examples/bmw/BMW-render.png bmw-check --box 48 185 1152 730 --offline --require-sam
```

Open `bmw-check/overlay.png` and inspect `bmw-check/report.json`. Check `sam2_used`, `runtime_source` and `runtime_cache_hit`. The plugin first tries an installed ONNX Runtime. If unavailable, it checks the matching wheel and its cached files before loading them in a separate process. A system import check alone cannot establish whether the bundled runtime works.

## BMW reference example

[![BMW revision 6 rendered in Blender from the exported GLB](./examples/bmw/BMW-render.png)](./examples/bmw/)

| Hand-traced reference | Projected model | Revision comparison |
|---|---|---|
| ![Reference silhouette](./examples/bmw/reference-mask.png) | ![Model silhouette](./examples/bmw/model-mask.png) | [![Comparison of revisions 5 and 6](./examples/bmw/BMW-porovnanie.png)](./examples/bmw/BMW-porovnanie.png) |

[Segment both wheels on CPU](./examples/bmw/#isolate-the-two-visible-wheels-with-sam-on-cpu) · [Open the illustrated comparison](./examples/bmw/) · [PDF in Slovak](./examples/bmw/BMW.pdf) · [Reference coordinates](./examples/bmw/reference.json)

The mean contour distance fell from **5.79 to 4.39 pixels** in one fitted view. Silhouette overlap rose from **95.92% to 96.89%**. The hand-traced reference was also used for fitting. These figures describe image agreement only. Physical dimensions and occluded surfaces need independent measurements.

## Verification

- [101 tests passed](./verification/v0.20.0-tests.txt) on Linux with Python 3.12 and the optional test dependencies, models and stereo fixtures available.
- [Offline SAM inference](./verification/v0.20.0-sam.json) reproduced the [saved mask](./examples/bmw/sam-render-mask.png) with all three bundled CPU runtimes in clean tests with Python socket calls blocked. The separate GitHub installation check used CPython 3.12.
- Run `python examples/bmw/recheck.py` with NumPy, SciPy and Pillow to verify the recorded contour measurements.
- Native Fusion, GPU execution and other chat environments were outside this test. Validate models before manufacturing.

Previous releases remain available in [v0.19.0](./v0.19.0/), [v0.17.1](./v0.17.1/) and [v0.16.6](./v0.16.6/).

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

## Future development

- More accurate 3D reconstruction.
- Automatic geometry correction.
- Improved Autodesk Fusion and Blender integration.
- Advanced multicolor printing optimization.
- Improved engineering calculations and automated verification.

## Author

**Radovan Müller (Nebula50)**

Founder, creator and developer of 3D Modeling Thinker.

Independent technical student and developer from Slovakia with an interest in engineering, electronics, astronomy, artificial intelligence and 3D printing.

## Contributions

Feedback, bug reports and improvements are welcome.

## License

MIT License

Copyright (c) 2026 Nebula50

Third-party components retain their own licenses. Each [ONNX Runtime wheel](./v0.20.0/skills/parametric-3d-modeling/assets/runtime/SOURCE.md) includes the Microsoft license and third-party notices. The [SAM 2.1 Tiny ONNX files](./v0.20.0/skills/parametric-3d-modeling/assets/models/SOURCE.md) are distributed under [Apache 2.0](./v0.20.0/skills/parametric-3d-modeling/assets/models/LICENSE.txt).
