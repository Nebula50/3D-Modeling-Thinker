"""Regression cases for joint calibration and its camera and scale invariants."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from recon3d.bundle import bundle_adjust, shared_tracks
from recon3d.camera import Camera
from recon3d.optimize import View
from recon3d.workflow import _calibrate


def scene(noise=0., radial=False):
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-1.65, -1.3, -1.2], [1.65, 1.3, 1.2], (90, 3))
    eyes = ([-2.3, -4.5, 1.25], [.85, -4.5, 1.1], [3.8, -3.3, 1.3])
    truth = [Camera.look_at(eye, [0, 0, 0], size=(500 + 100*i, 420), focal_px=f, name=str(i))
             for i, (eye, f) in enumerate(zip(eyes, (490, 520, 615)))]
    if radial:
        cam = truth[1]
        truth[1] = Camera(cam.K, cam.R, cam.t, cam.size, name=cam.name, dist=[-.08, 0, 0, 0])
    observed = np.stack([cam.project(xyz)[0] for cam in truth], axis=1)
    observed += rng.normal(0, noise, observed.shape)
    return truth, xyz, observed


class BundleTests(unittest.TestCase):
    def test_refines_individual_focals_radial_and_pose_while_fixing_scale(self):
        truth, xyz, pixels = scene(noise=.15, radial=True)
        initial = []
        for i, cam in enumerate(truth):
            K = cam.K.copy()
            K[:2, :2] *= [1.05, .95, 1.07][i]
            R = Rotation.from_rotvec(np.array([.018, -.012, .025]) * i).as_matrix() @ cam.R
            eye = cam.eye + (np.array([.025, .01, -.035]) if i == 2 else 0)
            initial.append(Camera(K, R, -R @ eye, cam.size, name=cam.name))
        # Include missing observations to exercise the shared-track layout.
        pixels[:10, 2] = np.nan
        approx = xyz + np.random.default_rng(17).normal(0, .025, xyz.shape)
        final, points, report = bundle_adjust(initial, approx, pixels, refine_focal=[True]*3,
                                               refine_radial=[False, True, False], max_nfev=65)
        self.assertTrue(report["accepted"], report)
        self.assertLess(report["reprojection_px"], .30)
        self.assertLess(report["reprojection_px"], report["reprojection_before_px"] / 10.)
        self.assertEqual(report["observations"], 260)
        self.assertLess(np.max(np.abs(points - xyz)), .045)
        np.testing.assert_allclose(final[0].R, initial[0].R, atol=1e-12)
        np.testing.assert_allclose(final[0].eye, initial[0].eye, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(final[1].eye - final[0].eye),
                               np.linalg.norm(initial[1].eye - initial[0].eye), places=11)
        np.testing.assert_allclose([c.K[0, 0] for c in final], [490, 520, 615], atol=6.)
        self.assertAlmostEqual(final[1].dist[0], -.08, delta=.025)
        self.assertIsNone(final[0].dist)

    def test_preserves_exact_solution_and_rejects_degenerate_geometry(self):
        cameras, xyz, pixels = scene()
        reviewed, points, report = bundle_adjust(cameras, xyz, pixels)
        self.assertFalse(report["accepted"])
        self.assertLess(report["reprojection_px"], 1e-8)
        self.assertTrue(all(a is b for a, b in zip(cameras, reviewed)))
        np.testing.assert_array_equal(points, xyz)
        flat = xyz.copy()
        flat[:, 2] = 0.
        with self.assertRaisesRegex(ValueError, "non-coplanar"):
            bundle_adjust(cameras, flat, pixels)

    def test_caps_tracks_while_retaining_view_coverage(self):
        cameras, xyz, pixels = scene()
        pairs = [(pixels[:55, 0], pixels[:55, 1]), (pixels[25:, 0], pixels[25:, 2])]
        points, tracks = shared_tracks(cameras, pairs, max_tracks=36)
        self.assertEqual(points.shape, (36, 3))
        self.assertEqual(tracks.shape, (36, 3, 2))
        self.assertTrue(np.all(np.isfinite(tracks).all(axis=2).sum(axis=0) >= 12))

    def test_workflow_uses_all_three_individually_sized_views(self):
        cameras, xyz, pixels = scene(noise=.25)
        views = []
        priors = []
        items = []
        for cam in cameras:
            K = cam.K.copy()
            width, height = cam.size
            view = Camera(K, size=cam.size, name=cam.name)
            views.append(View(view, np.ones((height, width), bool)))
            priors.append(view)
            items.append({"K": K.tolist()})
        settings = {"views": items, "matches": {"tracks": pixels.tolist(),
                    "baseline": float(np.linalg.norm(cameras[1].eye - cameras[0].eye))}}
        cloud, calibration, supports = _calibrate(views, [False] * 3, priors, settings, None)
        report = calibration["bundle_adjustment"]
        self.assertTrue(report["accepted"], report)
        self.assertEqual(calibration["scale"], "known baseline")
        self.assertEqual(len(calibration["additional_views"]), 1)
        self.assertEqual(len(calibration["cameras"]), 3)
        self.assertTrue(np.isfinite(cloud).all())
        self.assertEqual({(p.source, p.target) for p in supports}, {(0, 1), (1, 0), (0, 2), (2, 0)})
        for actual, expected in zip(views, cameras):
            np.testing.assert_array_equal(actual.camera.K, expected.K)
        self.assertLess(report["reprojection_px"], .5)


if __name__ == "__main__":
    unittest.main()
