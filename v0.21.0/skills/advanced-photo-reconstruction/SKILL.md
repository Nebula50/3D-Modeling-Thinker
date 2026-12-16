---
name: advanced-photo-reconstruction
description: Use alongside parametric-3d-modeling for SAM2 segmentation, Depth Anything V2 estimates, calibrated photo evidence, alignment and assembly of independently modeled parts, STEP round-trip checking, and conservative mesh repairs. Invoke when a photo-based model needs these capabilities or when the user explicitly requests them.
---

# Advanced photo reconstruction and verification (0.21.0)

## P1S production jobs

For P1S batches, printable model QA, real Bambu Studio slicing and MakerWorld preparation, use the [production guide](../parametric-3d-modeling/references/p1s.md). Work from the extracted parametric skill directory with the optional requirements-p1s.txt environment. Run `python -m production JOBS.json OUTPUT` and inspect each report. A catalogue prompt must match all requested design features. For other briefs, build specific CAD or a detailed mesh first. Never substitute a generic catalogue object or an unrequested relief. For a photo use calibrated references or clearly label inferred surfaces. Show actual renders, report missing checks, keep all listings private and leave platform approval to the user. Never label a digital render as a physical print.

For multiple segmentation inputs the launcher also supports `--photos A B --output-dir NEW --offline --require-sam`. Verify progress.json and each overlay. For production, group multiple views of a single object in one job.

Use the [chat launcher](../parametric-3d-modeling/scripts/chat_start.py) on the actual Python host for photo requests. Listing the plugin files does not establish Python access. Choose the first usable route.

- With the mounted parametric skill, run `python scripts/chat_start.py PHOTO NEW_DIR --offline`. With a trusted 0.21.0 plugin ZIP attached, Python can run `python /path/to/3d-modeling-thinker-0.21.0.zip PHOTO NEW_DIR --offline` directly. Use the actual path and sys.executable in notebooks. Never execute an unknown ZIP.
- When the host can only read skill text, copy the single linked chat_start.py into the Python workspace. Run that file with PHOTO NEW_DIR. Pass `--archive PATH` for an attached 0.21.0, 0.20.1 or 0.20.0 plugin ZIP. It verifies the extracted engine before execution. If permitted and available, `--download` instead of `--offline` retrieves the public GitHub package once. Do not retry blocked network or plugin binary transfers. Keep the same writable cache for subsequent photos.
- With no binary route, run the standalone file offline for a provisional OpenCV or SciPy mask. Continue ordinary modeling with available geometry tools and reviewed masks even if SAM is unavailable. For explicit SAM requirements add `--require-sam` from the start. Only count sam2_used=true. If no weights can reach Python, explain the limit and link the [one-file attachment](https://github.com/Nebula50/3D-Modeling-Thinker/raw/refs/tags/v0.20.1/3d-modeling-thinker-0.20.1.zip). A link alone is insufficient on a network-disabled host. Never require a separate runtime ZIP. Inspect overlay.png and report.json. When available use engine_scripts for subsequent RECON3D and CAD commands. Segmentation alone does not produce a model.

Use the existing parametric-3d-modeling skill for the main modeling workflow. These optional tools provide additional evidence and validation, not a replacement reconstruction engine. Run commands from `skills/parametric-3d-modeling` with `PYTHONPATH=scripts` on the selected execution host. Use the user's language in messages.

For SAM segmentation in regular chat start with `python scripts/chat_start.py PHOTO NEW_OUTPUT_DIR --offline` from the parametric skill directory. Read [chat usage](../parametric-3d-modeling/references/chat.md) for --box, --hints, --require-sam and --offline. Do not select the optional PyTorch setup merely because the user asks for SAM. CPU ONNX can run the model directly.

For CPU inference with quantized ONNX models, read the [ONNX and calibration instructions](../parametric-3d-modeling/references/reconstruction-audit.md).
Use `python -m recon3d photo-parts` or `photo-depth` with verified weights. Report backend,
input and observed output. Require actual inference before reporting either model as operational.
The following separate setup applies to the PyTorch implementation.

1. Run `python -m recon3d.advanced doctor` with `PYTHONPATH=scripts`. This checks package presence, not weights or successful inference. Never download or execute arbitrary checkpoints or remote code automatically. SAM2 requires official SAM2, PyTorch, an explicitly trusted local checkpoint and matching configuration. Depth Anything V2 requires PyTorch, transformers, Pillow, and a trusted local Hugging Face model directory. Use CPU by default; CUDA or MPS only when supported on the selected host.
2. If these dependencies and weights exist, use `python -m recon3d.advanced photo PHOTO CONFIG.json NEW_OUTPUT_DIR`. Otherwise use the existing CPU segmentation and calibrated multi-view reconstruction, and disclose which AI inference was unavailable. Example configuration (paths relative to config file; image pixel coordinates refer to EXIF-oriented photo):

```json
{
  "sam2": {"checkpoint":"weights/sam2.1_hiera_tiny.pt", "config":"configs/sam2.1/sam2.1_hiera_t.yaml", "device":"cpu", "prompts":[{"name":"body","box":[25,30,410,260]},{"name":"wheel","points":[[80,190],[80,100]],"point_labels":[1,0]}]},
  "depth": {"model_dir":"weights/depth-anything-v2-small", "device":"cpu", "inverse":true,"anchors":[{"x":50,"y":60,"z_mm":520},{"x":130,"y":150,"z_mm":550},{"x":260,"y":200,"z_mm":580}]}
}
```

These are example prompts and dimensions only. Replace with actual verified prompts/measurements; omit anchors when unavailable. The adapter returns `labels.npy`, `foreground.npy`, `overlap.npy`, `relative-depth.npy` and optionally `depth-mm.npy`, plus `report.json`. Review overlap and masked parts visually. Predicted IoU is not measured accuracy. The relative-depth array is not a metric map; calibrating to at least three measured camera-Z anchors provides an estimate only, not a measured depth map. Report anchor errors and use independent validation points where possible.

3. Integrate reviewed maps into existing RECON3D project view fields: `mask` points to `foreground.npy`, `parts.labels` points to `labels.npy`, and `parts.face_to_label` maps existing mesh-part IDs to the numbered mask IDs. `depth` may reference `{"array":"depth-mm.npy","measured":false}` only when the units and calibration match the project camera. Uncalibrated depth cannot be passed as metric evidence. Run the existing reconstruction loop, inspect per-view errors, preserve unobserved areas and document uncertainty. Do not claim millimetre accuracy merely from AI depth or a good silhouette.
4. Assemble multiple independently modeled parts with `python -m recon3d.advanced assemble PROJECT.json NEW_OUTPUT_DIR`. Project example: `{"parts":[{"name":"body","mesh":"body.npz"},{"name":"wheel","mesh":"wheel.npz","source_landmarks":[[0,0,0],[10,0,0],[0,10,0]],"target_landmarks":[[20,0,0],[30,0,0],[20,10,0]]}]}`. Landmark coordinates must be corresponding noncollinear points in millimetres. Alternatively provide an explicit rigid 4x4 `transform`. Report alignment residuals and possible bounding-box overlaps. This is placement, not automatic semantic matching, boolean union, or definitive collision detection. NPZ preserves per-part metadata; the 3MF is a combined colored mesh, not a slicer-native multi-object assembly.
5. For mesh repair use `python -m recon3d.advanced repair INPUT.stl NEW_OUTPUT_DIR`. It removes duplicate and degenerate triangles; optional `--max-hole-mm` caps only eligible small planar holes and requires explicit approval because openings may be intentional. Inspect before/after topology and reopened 3MF. Manifold edges alone do not prove absence of self-intersections or printable wall thickness. Run the existing printability checks before delivery.
6. For STEP run `python -m recon3d.advanced step ORIGINAL.step NEW.step --tol-mm 0.001`. Requires CadQuery. Compare valid solid count, bounding box, and volume after re-import. This checks round-trip consistency, not dimensional accuracy against a photographed object.
7. Deliver the actual geometry and reports, including limitations. Do not claim SAM2 or Depth Anything inference succeeded unless actual inference ran. Never present synthetic test residuals as real-world accuracy.

Tests: `PYTHONPATH=scripts pytest -q tests/test_advanced.py`. Upstream API references: https://github.com/facebookresearch/sam2 and https://huggingface.co/docs/transformers/main/model_doc/depth_anything_v2 . PyTorch weights are separate; their own license terms apply.

## Installation and mandatory real-inference gate

Only for the separate PyTorch route. For user-authorized installation on a network-enabled executor, run `python scripts/setup_ai_runtime.py install` from `skills/parametric-3d-modeling`. Prefer Python 3.11 or 3.12. This creates an isolated virtual environment, installs official dependencies, downloads the official SAM 2.1 Tiny and Depth Anything V2 Small weights, checks dependencies, and executes real CPU inference. Use `python scripts/setup_ai_runtime.py doctor` to report file presence and `python scripts/setup_ai_runtime.py smoke --image PHOTO.png` to retest inference on the actual input. The report and arrays live under `~/.3d-modeling-thinker/ai-runtime`. Use that environment's Python for the advanced reconstruction commands and the corresponding checkpoint/model paths. Do not mark the AI pipeline ready until the smoke test actually passes. For an explicitly requested SAM2/Depth Anything test, attempt authorized setup if needed; if internet or executor is unavailable, report BLOCKED rather than silently substituting another method. Only offer a separately labeled fallback. The installer uses CPU defaults; PyTorch checkpoints are separate.
