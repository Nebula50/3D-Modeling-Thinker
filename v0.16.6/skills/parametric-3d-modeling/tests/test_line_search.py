"""Line-search step sizes (0.16.4).

On a BMW run every candidate of the 0.16.3 line search (steps 100 %, 45 %, 20 %) was rejected
by the triangle-fold protection, so the geometry never changed. Fine steps fix this.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recon3d import optimize  # noqa: E402
from recon3d.camera import Camera  # noqa: E402
from recon3d.mesh import Mesh  # noqa: E402
from recon3d.optimize import View, refine  # noqa: E402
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


class LineSearchTests(unittest.TestCase):
    def test_step_list_reaches_fine_fractions(self):
        steps = optimize.LINE_SEARCH_SHRINKS
        self.assertEqual(steps[0], 1.0)
        self.assertTrue(all(a > b for a, b in zip(steps, steps[1:])))
        self.assertTrue(any(0 < s <= 0.05 for s in steps))

    def test_local_protection_keeps_step_when_full_step_folds_triangles(self):
        model = ellipsoid(100, 42.5, 30)
        target = ellipsoid(100, 37.5, 30)
        side = Camera.look_at((0, -400, 0), (0, 0, 0), up=(0, 0, 1), fov_deg=20, size=(360, 240))
        top = Camera.look_at((0, 0, 400), (0, 0, 0), up=(0, 1, 0), fov_deg=20, size=(360, 240))
        views = [View(c, rasterize(target, c).mask, None) for c in (side, top)]
        # Correct direction (shrink y to the target width) plus a jitter that folds faces at full size.
        ideal = np.zeros_like(model.v)
        ideal[:, 1] = model.v[:, 1] * (37.5 / 42.5 - 1)
        edge = np.linalg.norm(model.v[model.f[:, 0]] - model.v[model.f[:, 1]], axis=1).mean()
        jitter = np.random.default_rng(0).normal(size=model.v.shape)
        jitter *= 0.8 * edge / np.linalg.norm(jitter, axis=1).max()
        delta = 4 * ideal + jitter

        # Precondition: the full step is rejected by the fold protection (as in the BMW run).
        full = model.copy()
        full.set_vertices(model.v + delta)
        before, after = model.face_vectors(), full.face_vectors()
        old_length = np.linalg.norm(before, axis=1)
        flipped = (after * before).sum(axis=1) <= old_length ** 2 * .07
        self.assertTrue(np.any(flipped & (old_length > 1e-15)))

        with mock.patch.object(optimize, "_delta", lambda *a, **k: delta.copy()):
            out, log, _ = refine(model, views, iterations=1, time_budget=120)
        self.assertTrue(log[1]["accepted"])
        self.assertGreater(log[1]["protected_vertices"], 0)
        # The accepted result has no folded triangle, and most vertices still moved (the step was kept).
        before, after = model.face_vectors(), out.face_vectors()
        old_length = np.linalg.norm(before, axis=1)
        self.assertFalse(np.any(((after * before).sum(axis=1) <= old_length ** 2 * .07) & (old_length > 1e-15)))
        moved = np.any(out.v != model.v, axis=1)
        self.assertGreater(moved.sum(), 0.5 * model.n_vertices)


if __name__ == "__main__":
    unittest.main()
