# BMW · Single-view comparison

This example compares two revisions of the same model against a fixed, hand-traced reference at 1179 × 876 pixels. The camera, image size and target points stayed fixed. The original photograph is not included. The reference mask and [75 outline points and eight landmarks](reference.json) preserve the annotation used for fitting.

| Reference silhouette | Projected geometry, revision 6 |
|---|---|
| ![Hand-traced foreground](reference-mask.png) | ![Silhouette from the exported GLB](model-mask.png) |

## Render from the reopened GLB

![Revision 6 rendered in Blender](BMW-render.png)

| Measurement | Revision 5 | Revision 6 |
|---|---:|---:|
| Silhouette intersection over union | 95.92% | 96.89% |
| Mean bidirectional contour distance | 5.79 px | 4.39 px |
| 95th percentile contour distance | 20.22 px | 19.65 px |
| Near front hub centre residual | 10.78 px | 0.02 px |
| Rear wheel region overlap | 93.05% | 92.93% |

![Silhouette differences for revisions 5 and 6](BMW-porovnanie.png)

Dark areas show overlap. Red marks missing coverage and blue shows excess coverage. Yellow points mark reference wheel centres and white points show the projections. The far front wheel remains a visible mismatch. The same view and wheel landmarks informed the fit, so subpixel residuals cannot establish independent physical accuracy. The report covers the visible silhouette only.

[Slovak PDF summary](BMW.pdf) · [Camera and recorded measurements](BMW-overenie.json) · [SAM 2.1 mask of the render](sam-render-mask.png)

## Reproduce the contour check

With Python, NumPy, SciPy and Pillow installed, run this from the repository root.

    python examples/bmw/recheck.py

The checker extracts inner boundary pixels using a four-connected neighbourhood, pools nearest-edge distances in both directions and checks the mean, 95th percentile and overlap. The saved masks let you repeat the calculation without the source photograph or a GPU. The SAM mask above comes from a separate CPU inference test on the render and does not enter the contour metrics.

If you have the original revision 6 GLB, install Trimesh and use the following command on Linux or macOS to also repeat the projection with RECON3D. The geometry is external to this example.

    PYTHONPATH=v0.20.0/skills/parametric-3d-modeling/scripts python examples/bmw/recheck.py --glb /path/to/BMW.glb


## Isolate the two visible wheels with SAM on CPU

![Wheel masks on the BMW render](wheels-sam.png)

The [prompts](wheels.json) supply a box, a point on the wheel and a point off the wheel for each part. The names come from these prompts. SAM generated two independent masks. The example verifies part selection on the render. It cannot measure the hidden wheel surfaces or establish agreement with the original car.

From the repository root, choose a new output directory and run

```bash
python v0.20.0/skills/parametric-3d-modeling/scripts/cloud_photo.py auto examples/bmw/BMW-render.png bmw-wheels --hints examples/bmw/wheels.json --offline --require-sam
```

Open `bmw-wheels/overlay.png` and inspect the numbers in `bmw-wheels/report.json`. The two masks are saved in `part-1.png` and `part-2.png`.
