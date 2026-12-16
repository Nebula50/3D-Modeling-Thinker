"""Global silhouette fit (0.16.3).

A model that is too wide in one axis, and shifted, is recovered from two silhouettes by a
six-parameter fit. Local refinement alone stalled at 11 % width error on the same case.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recon3d.camera import Camera  # noqa: E402
from recon3d.mesh import Mesh  # noqa: E402
from recon3d.optimize import View, evaluate, global_fit  # noqa: E402
from recon3d.render import rasterize  # noqa: E402


def ellipsoid(rx, ry, rz, nlat=28, nlon=56):
    la = np.linspace(0, np.pi, nlat)[1:-1]
    lo = np.linspace(0, 2 * np.pi, nlon, endpoint=False)
    LA, LO = np.meshgrid(la, lo, indexing="ij")
    pts = np.stack([rx * np.sin(LA) * np.cos(LO), ry * np.sin(LA) * np.sin(LO), rz * np.cos(LA)], -1).reshape(-1, 3)
    v = np.vstack([[0, 0, rz], pts, [0, 0, -rz]])
    idx = lambda i, j: 1 + i * nlon + (j % nlon)
    f = [(0, idx(0, j), idx(0, j + 1)) for j in range(nlon)]
    for i in range(nlat - 3):
        for j in range(nlon):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            f += [(a, b, c), (a, c, d)]
    last = len(v) - 1
    f += [(last, idx(nlat - 3, j + 1), idx(nlat - 3, j)) for j in range(nlon)]
    return Mesh(v, np.array(f))


def side_and_top_views(target):
    side = Camera.look_at((0, -400, 0), (0, 0, 0), up=(0, 0, 1), fov_deg=20, size=(360, 240))
    top = Camera.look_at((0, 0, 400), (0, 0, 0), up=(0, 1, 0), fov_deg=20, size=(360, 240))
    return [View(c, rasterize(target, c).mask, None) for c in (side, top)]


class GlobalFitTests(unittest.TestCase):
    def test_recovers_axis_scale_and_translation(self):
        shift = np.array([6.0, -4.0, 3.0])
        base = ellipsoid(100, 37.5, 30)
        target = Mesh(base.v + shift, base.f.copy())
        model = ellipsoid(100, 42.5, 30)
        views = side_and_top_views(target)
        fitted, entry = global_fit(model, views, max_evaluations=250)
        self.assertTrue(entry["accepted"])
        self.assertLess(entry["objective_after"], entry["objective_before"])
        self.assertAlmostEqual(entry["scale"][1], 37.5 / 42.5, delta=0.02)
        self.assertTrue(np.allclose(entry["translation_scene_units"], shift, atol=1.0))
        width = fitted.bounds[1][1] - fitted.bounds[0][1]
        self.assertAlmostEqual(width, 75.0, delta=1.5)

    def test_keeps_geometry_when_nothing_improves(self):
        model = ellipsoid(100, 37.5, 30)
        views = side_and_top_views(model)
        fitted, entry = global_fit(model, views, max_evaluations=120)
        self.assertFalse(entry["accepted"])
        self.assertTrue(np.array_equal(fitted.v, model.v))
        self.assertEqual(entry["objective_after"], entry["objective_before"])

    def test_scale_stays_within_bounds(self):
        model = ellipsoid(100, 42.5, 30)
        target = ellipsoid(100, 37.5, 30)
        fitted, entry = global_fit(model, side_and_top_views(target), max_evaluations=80)
        self.assertTrue(all(0.5 <= s <= 2.0 for s in entry["scale"]))

    def test_rejects_invalid_input(self):
        model = ellipsoid(100, 42.5, 30)
        with self.assertRaises(ValueError):
            global_fit(model, [])
        with self.assertRaises(ValueError):
            global_fit(model, side_and_top_views(model), time_budget=0)


if __name__ == "__main__":
    unittest.main()
