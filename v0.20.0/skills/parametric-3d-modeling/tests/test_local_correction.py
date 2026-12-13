"""Regression tests for automatic local correction (0.16.1).

Before 0.16.1 the editable-vertex selection dropped every outline vertex, so a
globally too-wide model produced "0 changed vertices". These tests cover that
case and the localized case (correct regions must not move).
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recon3d.camera import Camera  # noqa: E402
from recon3d.mesh import Mesh  # noqa: E402
from recon3d.optimize import View, detect_editable_vertices, evaluate, refine  # noqa: E402
from recon3d.render import rasterize  # noqa: E402


def ellipsoid(rx, ry, rz, nlat=28, nlon=56):
    la = np.linspace(0, np.pi, nlat)[1:-1]
    lo = np.linspace(0, 2 * np.pi, nlon, endpoint=False)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    pts = np.stack([rx * np.sin(LA) * np.cos(LO), ry * np.sin(LA) * np.sin(LO), rz * np.cos(LA)], -1).reshape(-1, 3)
    v = np.vstack([[0, 0, rz], pts, [0, 0, -rz]])
    idx = lambda i, j: 1 + i * nlon + (j % nlon)  # noqa: E731
    f = [(0, idx(0, j), idx(0, j + 1)) for j in range(nlon)]
    for i in range(nlat - 3):
        for j in range(nlon):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            f += [(a, b, c), (a, c, d)]
    last = len(v) - 1
    f += [(last, idx(nlat - 3, j + 1), idx(nlat - 3, j)) for j in range(nlon)]
    return Mesh(v, np.array(f))


def cameras():
    side = Camera.look_at((0, -400, 0), (0, 0, 0), up=(0, 0, 1), fov_deg=20, size=(360, 240))
    top = Camera.look_at((0, 0, 400), (0, 0, 0), up=(0, 1, 0), fov_deg=20, size=(360, 240))
    return side, top


class LocalCorrectionTests(unittest.TestCase):
    def test_global_width_error_is_corrected_not_skipped(self):
        target = ellipsoid(100, 37.5, 30)
        model = ellipsoid(100, 42.5, 30)
        views = [View(c, rasterize(target, c).mask, None) for c in cameras()]
        before = evaluate(model, views)["objective"]
        ed = detect_editable_vertices(model, views, tolerance_px=2.0)
        self.assertGreater(len(ed), 50, "selection must include the outline, not only interior vertices")
        out, log, _ = refine(model, views, iterations=6, editable_vertices=ed, time_budget=60)
        self.assertGreater(int(np.any(out.v != model.v, axis=1).sum()), 50)
        self.assertLess(evaluate(out, views)["objective"], before)

    def test_localized_error_leaves_correct_region_untouched(self):
        target = ellipsoid(100, 37.5, 30)
        model = ellipsoid(100, 37.5, 30)
        x, z = model.v[:, 0], model.v[:, 2]
        bump = np.clip((x - 60) / 30, 0, 1) ** 2
        model.set_vertices(model.v + np.stack([np.zeros_like(x), np.zeros_like(x), 7.5 * bump * (z > 0)], 1))
        views = [View(c, rasterize(target, c).mask, None) for c in cameras()]
        ed = detect_editable_vertices(model, views, tolerance_px=2.0)
        out, _, _ = refine(model, views, iterations=12, editable_vertices=ed, time_budget=120)
        moved = np.linalg.norm(out.v - model.v, axis=1)
        self.assertEqual(float(moved[x < 0].max()), 0.0)
        self.assertLess(evaluate(out, views)["objective"], evaluate(model, views)["objective"])


if __name__ == "__main__":
    unittest.main()
