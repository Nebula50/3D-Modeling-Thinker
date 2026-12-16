# 3D Modeling Thinker 0.16.2

## Focal length for uncalibrated photos (calibration step 1-2)

- A view without `K`, `camera` or 3D landmarks used a fixed 55° horizontal field.
  Photos that carry the EXIF 35 mm equivalent tag (most phone and camera photos) now use
  `f_px = f35 * diagonal_px / 43.27` at the working resolution. Explicit `K` and `camera` still win.
- The source of each view's intrinsics is reported in the run stats (`intrinsics`):
  `supplied`, `supplied camera`, `fitted from 3D landmarks`, `EXIF 35 mm equivalent`,
  or `assumed 55° horizontal field`.
- Measured on synthetic two-view data (600 points, 0.5 px noise, 35° baseline, scene
  ±150 at distance 500): true focal gives rotation error 0.04–0.07° and shape RMS 0.8–1.5;
  the assumed 55° gives rotation error about 10° and shape RMS 21–38 for both 40° and 70° true fields.

## Known limits

- The focal length cannot be recovered reliably from two views alone in the tested geometries:
  the epipolar residual and the singular-value criterion of E = Kᵀ F K stay almost flat over 25°–100°,
  so no focal is estimated from the image data. The source is reported instead.
- EXIF focal is approximate for cropped or panorama photos.
- An ellipsoid-like object that fills only a thin band of the image is refused by the two-view
  check ("Insufficient reliable parallax"); this is a degenerate configuration, not a numerical bug.
  `_essential` was checked against an independent 8-point solution and cv2.findEssentialMat:
  it is equal or better on noisy data.
