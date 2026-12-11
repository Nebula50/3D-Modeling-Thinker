"""Numerical, end-to-end and real-photograph tests for the plugin workflow."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from recon3d import features, segment, util
from recon3d.backends import resize
from recon3d.camera import Camera, fit_camera
from recon3d.joinery import split_for_bed, split_with_dowels
from recon3d.mesh import Mesh, load_mesh, save_mesh, write_3mf
from recon3d.multiview import register_view, stereo_disparity, stereo_rectification, two_view_pose
from recon3d.optimize import PhotoTracks, SurfaceLandmarks, View, evaluate, refine
from recon3d.printing import (adaptive_subdivide, close_small_holes, print_report,
                             self_intersection_screen)
from recon3d.render import rasterize, shade, preview_camera
from recon3d.soft_render import edge_coverage, outline_observations
from recon3d.surfaces import continuity, fit_surface, join_surfaces
from recon3d.volume import fuse_clouds, reconstruct_volume
from recon3d.workflow import _export_precision, _reference_precision, run_job


def box():
    v = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0],
                  [0, 0, 20], [20, 0, 20], [20, 20, 20], [0, 20, 20]])
    f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
         [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return Mesh(v, f, face_rgb=np.tile([180, 95, 22], (12, 1)))


def pyramid():
    v = np.array([[-1., -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 1.3]])
    f = [[2, 1, 0], [3, 2, 0], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    ref = Mesh(v, f, face_part=[5, 5, 9, 9, 9, 9])
    cameras = [Camera.look_at(eye, [0, 0, .4], size=(110, 100), ortho_scale=33)
               for eye in ([0, -5, 2], [5, 0, 2])]
    v = v.copy()
    v[4] += [.3, -.17, -.37]
    return Mesh(v, f, face_part=ref.face_part), ref, cameras


class CameraTests(unittest.TestCase):
    def test_calibration_and_distortion(self):
        points = np.random.default_rng(42).normal(size=(20, 3))
        c = Camera.look_at([4, 3, 6], [0, 0, 0], size=(210, 170))
        pixels, z = c.project(points)
        fitted, error = fit_camera(points, pixels, c.size)
        self.assertLess(error, 1e-7)
        np.testing.assert_allclose(fitted.eye, c.eye, atol=1e-8)
        d = Camera(c.K, c.R, c.t, c.size, dist=[.10, -.01, .001, -.003])
        uv, z = d.project(points)
        np.testing.assert_allclose(d.unproject(*uv.T, z), points, atol=1e-7)

    def test_two_view_and_registration(self):
        rng = np.random.default_rng(4)
        world = rng.uniform(-1, 1, (100, 3))
        world[:, 2] += 6
        K = np.array([[300., 0, 160], [0, 300, 120], [0, 0, 1]])
        a = Camera(K, size=(320, 240))
        b = Camera(K, t=[-.8, .03, .01], size=a.size)
        c = Camera.look_at([1.5, .15, .12], [0, 0, 5], up=(0, -1, 0),
                           focal_px=300, size=a.size)
        pa, pb, pc = [cam.project(world)[0] for cam in (a, b, c)]
        corrupted = pb.copy()
        corrupted[-10:] = rng.uniform([0, 0], [320, 240], (10, 2))
        _, _, points, stats = two_view_pose(pa, corrupted, K, K, a.size, b.size,
                                           baseline=np.linalg.norm(b.t), trials=480)
        self.assertGreaterEqual(stats["inliers"], 88)
        self.assertLess(stats["reprojection_px"], .25)
        recovered, _, _ = register_view(a, pa, world, pa, pc, c.K, c.size)
        np.testing.assert_allclose(recovered.eye, c.eye, atol=1e-6)
        left, right = stereo_rectification(a, c)
        np.testing.assert_allclose(left.project(world)[0][:, 1], right.project(world)[0][:, 1],
                                   atol=1e-9)

    def test_stereo_known_shift(self):
        a = np.random.default_rng(40).random((64, 100))
        b = np.roll(a, -7, axis=1)
        disparity, confidence = stereo_disparity(a, b, (2, 14))
        self.assertGreater(np.isfinite(disparity).sum(), 2500)
        self.assertEqual(np.nanmedian(disparity), 7)
        self.assertTrue((confidence[~np.isfinite(disparity)] == 0).all())


class GeometryTests(unittest.TestCase):
    def test_render_pixel_centres_and_occlusion(self):
        cam = Camera([[40, 0, 25], [0, 40, 25], [0, 0, 1]], size=(50, 50))
        mesh = Mesh([[-1, -1, 3], [1, -1, 3], [0, 1, 3], [-1, -1, 4], [1, -1, 4], [0, 1, 4]],
                    [[3, 4, 5], [0, 1, 2]])
        image = rasterize(mesh, cam)
        self.assertEqual(image.face_id[25, 25], 1)
        self.assertAlmostEqual(image.depth[25, 25], 3)
        visible = image.face_id[image.mask]
        observed = (mesh.v[mesh.f[visible]] * image.bary[image.mask, :, None]).sum(axis=1)
        np.testing.assert_allclose(observed, image.points()[image.mask], atol=1e-6)

    def test_soft_silhouette_derivative_and_visible_samples(self):
        points = np.array([[.4, .6], [.6, -.4]])
        edges = np.array([[[0., 0.], [1, 1]], [[.3, -1.], [1.3, 1.]]])
        winding = np.array([1., -1.])
        _, analytic = edge_coverage(points, edges, winding, .9)
        for endpoint in range(2):
            for dim in range(2):
                step = np.zeros_like(edges)
                step[:, endpoint, dim] = 1e-6
                high = edge_coverage(points, edges + step, winding, .9)[0]
                low = edge_coverage(points, edges - step, winding, .9)[0]
                np.testing.assert_allclose(analytic[:, endpoint, dim], (high - low) / 2e-6,
                                           atol=1e-8)
        mesh, ref, cams = pyramid()
        samples = outline_observations(mesh, rasterize(mesh, cams[0]), rasterize(ref, cams[0]).mask,
                                       limit=120, sigma=.85)
        indices, jac, residual = samples
        self.assertGreater(len(indices), 20)
        self.assertLessEqual(len(indices), 120)
        self.assertTrue(np.all(np.isfinite(jac)))
        self.assertGreater(np.linalg.norm(residual), 0)

    def test_photo_track_reprojection_from_rendered_depth(self):
        shape = (100, 100)
        a = Camera.look_at([10, -70, 10], [10, 0, 10], size=shape, ortho_scale=3.)
        b = Camera.look_at([13, -70, 10], [13, 0, 10], size=shape, ortho_scale=3.)
        mesh = box()
        points = np.array([[5., 0., 5.], [10., 0., 10.], [15., 0., 15.]])
        p = a.project(points)[0]
        q = b.project(points)[0]
        views = [View(c, rasterize(mesh, c).mask) for c in (a, b)]
        good = evaluate(mesh, views, photo_tracks=[PhotoTracks(0, 1, p, q)])
        residual = good["photo_track_reprojection"][0]
        self.assertEqual(residual["supported_tracks"], 3)
        self.assertLess(residual["reprojection_rmse_px"], 1e-9)
        wrong = evaluate(mesh, views, photo_tracks=[PhotoTracks(0, 1, p, q + [3, 4])])
        self.assertAlmostEqual(wrong["photo_track_reprojection"][0]["reprojection_rmse_px"], 5.)

    def test_surface_reprojection_changes_with_geometry(self):
        seed, ref, cameras = pyramid()
        views = []
        for camera in cameras:
            data = rasterize(ref, camera)
            target = camera.project(ref.v[4:5])[0]
            markers = SurfaceLandmarks(np.array([2]), np.array([[0, 0, 1]]), target, np.ones(1))
            views.append(View(camera, data.mask, depth=np.where(data.mask, data.depth, np.nan),
                              surface_landmarks=markers))
        result, history, evidence = refine(seed, views, editable_parts=[9])
        np.testing.assert_array_equal(result.v[:4], seed.v[:4])
        first = history[0]["views"][0]["surface_reprojection_rmse_px"]
        end = history[-1]["views"][0]["surface_reprojection_rmse_px"]
        self.assertLess(end, .15 * first)
        self.assertAlmostEqual(history[-1]["geometric_change"]["edited_vertex_displacement_rmse_scene_units"],
                               np.linalg.norm(result.v[4] - seed.v[4]))
        self.assertTrue(all(step["iteration_s"] >= 0 for step in history))
        self.assertTrue(np.isfinite(evidence["depth_maps"][0]).any())
        self.assertTrue(np.isfinite(evidence["face_maps"]["depth_rmse_scene_units"]).any())

    def test_foreground_contours_and_confidence(self):
        m = np.zeros((80, 100), bool)
        m[20:60, 25:75] = True
        img = np.where(m[..., None], [132, 32, 45], [237, 237, 237]).astype(np.uint8)
        f = segment.foreground_mask(img, method="border")
        self.assertGreater(np.count_nonzero(m & f) / np.count_nonzero(m | f), .96)
        self.assertGreater(features.edges(img).sum(), 100)
        rings = features.contours(m)
        self.assertEqual(len(rings), 1)
        self.assertEqual(len(features.douglas_peucker(rings[0], .6)), 5)
        self.assertEqual(segment.symmetry_axis(m), (50., 1.))
        rgb = img.copy()
        rgb[33:36, 42:45] = 255
        confid = segment.reflection_confidence(rgb, m)
        self.assertLess(confid[34, 43], confid[29, 34])

    def test_visual_hull_and_depth(self):
        size = (80, 80)
        y, x = np.indices(size)
        mask = (x - 39.5)**2 + (y - 39.5)**2 < 24**2
        a, b = [Camera.look_at(e, [0, 0, 0], size=size, ortho_scale=24)
                for e in ([0, 5, 0], [5, 0, 0])]
        mesh = reconstruct_volume([a, b], [mask, mask], [[-1.3]*3, [1.3]*3], resolution=28)
        self.assertTrue(mesh.quality()["closed_edge_manifold"])
        np.testing.assert_allclose(np.ptp(mesh.bounds, axis=0), [2]*3, atol=.09)
        self.assertGreater(mesh.quality()["signed_volume"], 4)
        depth = np.where(mask, 5 - .6 * np.sqrt(np.clip(1 - ((x - 39.5)**2 + (y - 39.5)**2) / 576, 0, 1)), np.nan)
        fused = reconstruct_volume([a, b], [mask, mask], [[-1.3]*3, [1.3]*3],
                                   resolution=26, depths=[depth, None], metric_depth=[True, False])
        self.assertTrue(np.any(fused.face_prov == 3))
        cloud = fuse_clouds([[[1., 1, 1]], [[1.1, 1.1, 1.2], [4, 5, 7]]], .5)
        np.testing.assert_allclose(cloud[0], [1.05, 1.05, 1.1])

    def test_local_refinement_preserves_locked_vertices(self):
        seed, ref, cameras = pyramid()
        views = [View(c, rasterize(ref, c).mask) for c in cameras]
        result, history, evidence = refine(seed, views, editable_parts=[9])
        np.testing.assert_array_equal(result.v[:4], seed.v[:4])
        self.assertLess(history[-1]["objective"], history[0]["objective"] * .3)
        self.assertTrue(all(b["objective"] <= a["objective"] for a, b in zip(history, history[1:])))
        self.assertEqual(len(evidence["error_images"]), 2)

    def test_g2_join(self):
        u, v = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 12))
        uv = np.column_stack((u.ravel(), v.ravel()))
        x, y = uv.T
        left, err = fit_surface(uv, np.column_stack((x, y, .25*x*x)))
        right, _ = fit_surface(uv, np.column_stack((x+1, y, .25*(x+1)**2 + .12)))
        joined = join_surfaces(left, right, order=2)
        report = continuity(left, joined)
        self.assertLess(err, 1e-9)
        self.assertLess(report["g0_max_gap"], 1e-9)
        self.assertLess(report["g1_max_normal_deg"], 1e-5)
        self.assertLess(report["g2_max_curvature_difference"], 1e-9)

    def test_print_screen_repairs_and_mesh_remeshing(self):
        mesh = box()
        report = print_report(mesh, .4, .8, [21]*3, check_intersections=True)
        self.assertAlmostEqual(report["sampled_thickness_min_mm"], 20.)
        self.assertFalse(report["self_intersection"])
        smaller = Mesh(mesh.v, np.r_[mesh.f[:2], mesh.f[4:]])
        patch, count = close_small_holes(smaller, 31)
        self.assertEqual(count, 4)
        self.assertTrue(patch.quality()["closed_edge_manifold"])
        adaptive = adaptive_subdivide(mesh, 30, 18)
        self.assertGreater(adaptive.n_faces, mesh.n_faces)
        self.assertAlmostEqual(adaptive.quality()["signed_volume"], 8000)
        crossing = Mesh([[0, 0, 0], [3, 0, 0], [0, 3, 0], [1, .5, -1], [1, .5, 1], [1, 1, 1]],
                        [[0, 1, 2], [3, 4, 5]])
        self.assertTrue(self_intersection_screen(crossing))

    @unittest.skipUnless(util.optional("manifold3d") is not None, "optional manifold3d")
    def test_joinery_and_bed_fit(self):
        split = split_for_bed(box(), [11, 21, 21])
        self.assertEqual(len(split), 2)
        self.assertAlmostEqual(sum(i.quality()["signed_volume"] for i in split.values()), 8000)
        joint = split_with_dowels(box(), "x", 10, [[5, 10], [15, 10]])
        self.assertEqual(len(joint), 4)
        self.assertTrue(all(i.quality()["closed_edge_manifold"] for i in joint.values()))
        with self.assertRaisesRegex(ValueError, "external wall"):
            split_with_dowels(box(), "x", 10, [[.5, 1]])

    def test_mesh_round_trip(self):
        mesh = box()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.3mf"
            write_3mf(path, mesh)
            result = load_mesh(path)
            np.testing.assert_array_equal(result.v, mesh.v)
            np.testing.assert_array_equal(result.face_rgb, mesh.face_rgb)
            lib3mf = util.optional("lib3mf")
            if lib3mf is not None:
                model = lib3mf.get_wrapper().CreateModel()
                model.QueryReader("3mf").ReadFromFile(str(path))
                objects = model.GetMeshObjects()
                self.assertTrue(objects.MoveNext())
                self.assertEqual(objects.GetCurrentMeshObject().GetTriangleCount(), 12)


class PrecisionTests(unittest.TestCase):
    def test_numeric_mesh_target_on_requested_size(self):
        target = 0.001
        source = box().scaled_to(18.001)
        report = _export_precision(source, source.copy(), target, 18.001)
        self.assertEqual(report["status"], "within_target")
        self.assertLess(report["requested_size_abs_error_mm"], 1e-12)

        altered = source.copy()
        vertices = altered.v.copy()
        vertices[3, 0] += .0011
        altered.set_vertices(vertices)
        with self.assertRaisesRegex(ValueError, "0.001 mm"):
            _export_precision(source, altered, target)

    def test_measured_error_includes_uncertainty_without_global_claim(self):
        camera = Camera.look_at([10, -70, 10], [10, 0, 10], size=(2, 2), ortho_scale=3.)
        view = View(camera, np.ones((2, 2), bool), depth=np.full((2, 2), 70.0))
        errors = [np.array([[.0002, -.0003], [np.nan, .0001]])]
        result = _reference_precision([view], [True], [.0002], errors, 2., .001)
        chosen = result["metric_depth_views"][0]
        self.assertEqual(chosen["status"], "within_target_at_samples")
        self.assertEqual(chosen["compared_pixels"], 3)
        self.assertAlmostEqual(chosen["max_axial_error_plus_uncertainty_mm"], .001)
        self.assertEqual(result["whole_object_accuracy"], "unverified")
        uncertain = _reference_precision([view], [True], [.0004], errors, 2., .001)
        self.assertEqual(uncertain["metric_depth_views"][0]["status"], "target_not_verified")
        unsigned = _reference_precision([view], [True], [None], errors, 2., .001)
        self.assertEqual(unsigned["metric_depth_views"][0]["status"], "uncertainty_unspecified")
        photos = _reference_precision([view], [False], [None], errors, 2., .001)
        self.assertEqual(photos["metric_depth_views"], [])
        self.assertEqual(photos["whole_object_accuracy"], "unverified")

    @unittest.skipUnless(util.optional("cadquery") is not None, "optional CadQuery")
    def test_step_round_trip_and_nominal_dimension_rollback(self):
        from cad_operations import build

        config = {"steps": [{"name": "box", "operation": "box", "size": [10.001, 11.002, 12.003]}],
                  "result": "box", "expected_dimensions_mm": {"x": 10.001}}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            job, output = directory / "job.json", directory / "part.step"
            job.write_text(util.dumps(config))
            report = build(job, output)["precision"]
            self.assertEqual(report["target_mm"], .001)
            self.assertLess(report["nominal_dimensions"]["x"]["abs_error_mm"], 1e-9)
            content = output.read_bytes()
            config["expected_dimensions_mm"]["x"] = 10.003
            job.write_text(util.dumps(config))
            with self.assertRaisesRegex(ValueError, "nominal size"):
                build(job, output)
            self.assertEqual(output.read_bytes(), content)


class WorkflowTests(unittest.TestCase):
    def test_export_real_render_and_keep_previous_output(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            seed, reference, cameras = pyramid()
            save_mesh(parent / "seed.npz", seed)
            palette = np.array([[28, 62, 102], [224, 109, 45]])
            inputs = []
            for i, cam in enumerate(cameras):
                rendered = rasterize(reference, cam)
                img = np.full((*rendered.shape, 3), 245, np.uint8)
                img[rendered.mask] = palette[rendered.face_id[rendered.mask] % 2]
                np.save(parent / f"photo-{i}.npy", img)
                np.save(parent / f"mask-{i}.npy", rendered.mask)
                np.save(parent / f"depth-{i}.npy", np.where(rendered.mask, rendered.depth, np.nan))
                vertex = cam.project(reference.v[4:5])[0][0].tolist()
                inputs.append(dict(photo=f"photo-{i}.npy", mask=f"mask-{i}.npy", camera=cam.to_dict(),
                                   depth={"array": f"depth-{i}.npy", "measured": True},
                                   surface_landmarks=[{"face": 2, "bary": [0, 0, 1], "pixel": vertex}]))
            config = dict(views=inputs, mesh="seed.npz", size_mm=48, colors=2, editable_parts=[9])
            job = parent / "job.json"
            job.write_text(util.dumps(config))
            dest = parent / "revision"
            report = run_job(job, dest)
            self.assertLess(report["best"]["objective"], report["iterations"][0]["objective"] * .3)
            self.assertEqual(report["colors_used"], 2)
            self.assertEqual(report["precision"]["target_mm"], .001)
            self.assertEqual(report["precision"]["digital_export"]["status"], "within_target")
            self.assertEqual(report["precision"]["reference"]["whole_object_accuracy"], "unverified")
            result = load_mesh(dest / "model.3mf")
            self.assertAlmostEqual(np.ptp(result.bounds, axis=0).max(), 48)
            self.assertTrue((dest / "preview.png").read_bytes().startswith(b"\x89PNG"))
            if util.pil() is not None:
                source = shade(result, rasterize(result, preview_camera(result)))
                np.testing.assert_array_equal(util.load_image(dest / "preview.png"), source)
            self.assertTrue(np.isfinite(np.load(dest / "view-01-depth-error.npy")).any())
            self.assertLess(report["best"]["views"][0]["surface_reprojection_rmse_px"],
                            report["iterations"][0]["views"][0]["surface_reprojection_rmse_px"])
            with np.load(dest / "face-evidence.npz", allow_pickle=False) as data:
                self.assertEqual(len(data["confidence"]), result.n_faces)
            with self.assertRaisesRegex(ValueError, "new output directory"):
                run_job(job, dest)
            self.assertEqual(json.loads((dest / "report.json").read_text())["colors_used"], 2)

    @unittest.skipUnless(os.environ.get("RECON3D_REAL_STEREO"), "Aloe test image directory was not supplied")
    def test_real_aloe_reference_photos(self):
        root = Path(os.environ["RECON3D_REAL_STEREO"])
        images = []
        for name, sha in (
                ("aloeL.jpg", "cce5736808efe80d9f04b118dbb978c344d4345672b332718c3e039a3eeb8eee"),
                ("aloeR.jpg", "9b23100df31a846bc6e6a6545563b2b4120b948c9835c7d36cde00af77f4503e")):
            path = root / name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha)
            images.append(util.load_image(path))
        a, b = features.match_features(*(resize(im, (555, 642)) for im in images))
        self.assertGreater(len(a), 25)
        self.assertLess(np.median(np.abs(a[:, 1] - b[:, 1])), 2)
        disparity, _ = stereo_disparity(*(resize(im, (278, 321)) for im in images), (4, 50))
        self.assertGreater(np.isfinite(disparity).sum(), 24000)
        self.assertTrue(10 < np.nanmedian(disparity) < 44)


if __name__ == "__main__":
    unittest.main()
