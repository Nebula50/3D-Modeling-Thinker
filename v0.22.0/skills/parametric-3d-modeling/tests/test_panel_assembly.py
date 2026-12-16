"""Fit two independently observed adjacent panels through the assembly workflow."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from recon3d.camera import Camera
from recon3d.fender import load_patch
from recon3d.mesh import load_mesh
from recon3d.panel_assembly import run_panel_assembly
from recon3d.render import rasterize
from recon3d.surfaces import NurbsSurface, continuity


def fixture(root):
    root.mkdir(exist_ok=True)
    camera = Camera.look_at([1., -4., 7.], [1., 0., 0.], size=(144, 96), ortho_scale=33)
    u, v = np.meshgrid(np.linspace(0, 1, 5), np.linspace(-.5, .5, 5), indexing="ij")
    panels = root / "inputs"
    panels.mkdir()
    image = np.full((96, 144, 3), 215, np.uint8)
    jobs = []
    for index, name in enumerate(("hood", "fender")):
        x = index + u
        control = np.stack((x, v, .12 * v**2), axis=-1)
        truth = NurbsSurface(control)
        witness = rasterize(truth.tessellate((35, 35)), camera)
        image[witness.mask] = [55, 87, 124]
        seed = truth.control.copy()
        seed[..., 2] += .11 * index
        np.savez(panels / f"{name}.npz", control=seed, weights=truth.weights, degree=truth.degree,
                 knots_u=truth.knots[0], knots_v=truth.knots[1])
        np.save(panels / f"{name}-mask.npy", witness.mask)
        np.save(panels / f"{name}-depth.npy", np.where(witness.mask, witness.depth, np.nan))
        project = panels / f"{name}.json"
        project.write_text(json.dumps({
            "scene_units": "mm", "surface": f"{name}.npz", "iterations": 0,
            "views": [{"photo": "../combined-reference.npy", "camera": camera.to_dict(),
                       "mask": f"{name}-mask.npy", "depth": {"array": f"{name}-depth.npy"}}],
        }))
        jobs.append({"name": name, "project": str(project.relative_to(root))})
    np.save(root / "combined-reference.npy", image)
    return {
        "panels": jobs[::-1],
        "seams": [{"panel": "fender", "fixed_panel": "hood", "side": "start", "order": 2}],
    }


class PanelAssemblyTests(unittest.TestCase):
    def test_orders_panel_deps_preserves_parts_and_reopens_render(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            config = fixture(path)
            job = path / "assembly.json"
            job.write_text(json.dumps(config))
            output = path / "result"
            report = run_panel_assembly(job, output)
            self.assertEqual([x["name"] for x in report["panels"]], ["hood", "fender"])
            self.assertTrue(report["all_requested_seams_passed"])
            mesh = load_mesh(output / "panel-assembly.npz")
            self.assertEqual(mesh.part_names, {0: "hood", 1: "fender"})
            self.assertEqual(np.unique(mesh.face_part).tolist(), [0, 1])
            self.assertGreater(mesh.quality()["boundary_edges"], 0)
            self.assertTrue((output / "assembly-preview.png").stat().st_size)
            self.assertEqual(len(report["reference_views"]), 1)
            self.assertTrue((output / report["reference_views"][0]["file"]).stat().st_size)
            hood = load_patch(output / "panels/01/fender-surface.npz")
            fender = load_patch(output / "panels/02/fender-surface.npz")
            self.assertLess(continuity(hood, fender)["g2_max_curvature_difference"], 1e-8)
            self.assertEqual(report["physical_accuracy"], "unverified")
            with self.assertRaisesRegex(ValueError, "Choose a new"):
                run_panel_assembly(job, output)

    def test_cycle_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            config = fixture(path)
            config["seams"].append({"panel": "hood", "fixed_panel": "fender", "side": "start", "order": 1})
            job = path / "assembly.json"
            job.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "cycle"):
                run_panel_assembly(job, path / "result")
            self.assertFalse((path / "result").exists())

    @unittest.skipUnless(importlib.util.find_spec("cadquery"), "CadQuery/OCP is unavailable")
    def test_open_step_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            config = fixture(path)
            config["export_step"] = True
            job = path / "assembly.json"
            job.write_text(json.dumps(config))
            result = run_panel_assembly(job, path / "result")
            step = result["cad_step_roundtrip"]
            self.assertTrue(step["valid"])
            self.assertEqual((step["faces"], step["solids"]), (2, 0))
            self.assertLess(step["max_bounds_deviation_mm"], .001)
