"""The low-overlap route estimates only poses constrained by explicit priors."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull

from recon3d.camera import Camera
from recon3d.mesh import Mesh
from recon3d.optimize import View
from recon3d.render import rasterize
from recon3d.silhouette_calibration import fit_silhouette_camera
from recon3d.workflow import _calibrate


def seed_mesh():
    vertices = np.array([
        [-1.4, -.6, 0], [1.4, -.6, 0], [-1.4, .6, 0], [1.4, .6, 0],
        [-1.1, -.6, .8], [.9, -.6, .65], [-1.1, .6, .8], [.9, .6, .65],
        [-.7, -.42, 1.15], [.37, -.42, 1.01], [-.7, .42, 1.15], [.37, .42, 1.01],
    ])
    return Mesh(vertices, ConvexHull(vertices).simplices)


class SilhouetteCalibrationTests(unittest.TestCase):
    size = (172, 132)
    target = (0, 0, .45)
    focal = 180.

    def camera(self, eye):
        return Camera.look_at(eye, self.target, size=self.size, focal_px=self.focal)

    def test_seed_fitting_reduces_the_projected_outline_error(self):
        mesh = seed_mesh()
        true = self.camera((3.0, -5., 2.))
        prior = self.camera((3.5, -5.7, 2.65))
        reference = rasterize(mesh, true).mask
        view = View(prior, reference)
        fitted, result = fit_silhouette_camera(mesh, view, prior)
        self.assertTrue(result["accepted"])
        self.assertGreater(result["silhouette_iou"], result["initial_iou"] + .10)
        self.assertGreater(result["silhouette_iou"], .92)
        self.assertIs(view.camera, prior)
        np.testing.assert_array_equal(fitted.K, prior.K)

    def test_failed_epipolar_geometry_can_use_bounded_explicit_priors(self):
        mesh = seed_mesh()
        eyes = [(3., -5., 2.), (-4., -2., 2.)]
        origins = [self.camera(eye) for eye in eyes]
        views = [View(cam, rasterize(mesh, cam).mask.copy()) for cam in origins]
        settings = {"bounds": [[-1.6, -.8, -.1], [1.6, .8, 1.35]],
                    "views": [{"camera_prior": {"eye": eye, "target": self.target}}
                              for eye in eyes]}
        with patch("recon3d.workflow._matches", return_value=(np.empty((0, 2)), np.empty((0, 2)))):
            points, report, tracks = _calibrate(views, [False, False], origins, settings, None)
        self.assertIsNone(points)
        self.assertEqual(tracks, ())
        self.assertTrue(report["silhouette_only"])
        self.assertIn("matching points", report["rejected_stereo_reason"])
        self.assertGreater(report["view_axis_spread_deg"], 20)
        self.assertEqual(report["cameras"][0]["visual_hull_bounds_coverage"], 1.)
        np.testing.assert_allclose(views[1].camera.eye, eyes[1], atol=1e-8)

    def test_no_geometry_invented_when_views_lack_shared_evidence(self):
        mesh = seed_mesh()
        camera = self.camera((3., -5., 2.))
        view = View(camera, rasterize(mesh, camera).mask)
        settings = {"views": [{}, {}]}
        with patch("recon3d.workflow._matches", return_value=(np.empty((0, 2)), np.empty((0, 2)))):
            with self.assertRaisesRegex(ValueError, "registered cameras or camera_prior"):
                _calibrate([view, view], [False, False], [camera, camera], settings, None)
        self.assertIs(view.camera, camera)

    def test_failed_prior_does_not_change_earlier_views(self):
        mesh = seed_mesh()
        old = self.camera((3.4, -5.3, 2.25))
        true = self.camera((3., -5., 2.))
        view = View(old, rasterize(mesh, true).mask)
        views = [view, View(old, view.mask)]
        settings = {"views": [
            {"camera_prior": {"eye": true.eye.tolist(), "target": self.target}},
            {"camera_prior": {"eye": [0., 0., 0.1], "target": [0., 0., -1.]}},
        ]}
        with self.assertRaises(ValueError):
            _calibrate(views, [False, False], [old, old], settings, mesh)
        for item in views:
            self.assertIs(item.camera, old)
