from pathlib import Path
import tempfile
import unittest

import numpy as np

from audit_geometry import _cad_roundtrip, _test_plate, export_print_stl, inspect_geometry, regression
from recon3d.util import optional


class GeometryAuditTests(unittest.TestCase):
    def setUp(self):
        cleanup = tempfile.TemporaryDirectory()
        self.addCleanup(cleanup.cleanup)
        self.directory = Path(cleanup.name)

    def test_open_print_mesh_fails_and_requires_unit_confirmation(self):
        path = self.directory / "open.stl"
        path.write_text(
            "solid open\nfacet normal 0 0 1\nouter loop\n"
            "vertex 0 0 0\nvertex 20 0 0\nvertex 0 20 0\nendloop\nendfacet\nendsolid open\n"
        )
        report = inspect_geometry(path, purpose="print")
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["units"], "unspecified")
        self.assertEqual(report["geometry"]["boundary_edges"], 3)
        self.assertEqual(inspect_geometry(path)["status"], "passed")

    def test_legacy_npz_without_units_does_not_claim_metric(self):
        path = self.directory / "legacy.npz"
        np.savez(path, vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 1]], faces=[[0, 1, 2]])
        report = inspect_geometry(path, nominal_mm=[1, 1, 1])
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["units"], "unspecified")
        self.assertEqual(inspect_geometry(path, assume_mm=True, nominal_mm=[1, 1, 1])["status"], "passed")

    def test_step_roundtrip_and_parametric_width_edit(self):
        if optional("cadquery") is None:
            self.skipTest("CadQuery is unavailable")
        for width in (80, 100):
            shape, _, holes = _test_plate(width)
            path = self.directory / f"plate-{width}.step"
            report = _cad_roundtrip(shape, path, width, holes, tolerance=.001)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["source"]["component_names"], ["reference-plate"])
            self.assertEqual(report["source"]["surface_count"], report["reimport"]["surface_count"])
            self.assertEqual(report["reimport"]["bounds_mm"], [width, 50, 20])
            self.assertEqual(report["through_holes_x_y_diameter_mm"], holes)

    def test_disconnected_step_does_not_create_print_export(self):
        cq = optional("cadquery")
        if cq is None:
            self.skipTest("CadQuery is unavailable")
        block = cq.Workplane("XY").box(10, 10, 10).val()
        model = cq.Compound.makeCompound([block, block.translate(cq.Vector(20, 0, 0))])
        source = self.directory / "disconnected.step"
        cq.exporters.export(model, str(source))
        output = self.directory / "disconnected.stl"
        with self.assertRaisesRegex(ValueError, "connected printable solid"):
            export_print_stl(source, output)
        self.assertFalse(output.exists())

    def test_intersecting_closed_shell_fails_print_gate(self):
        cq = optional("cadquery")
        if cq is None or optional("open3d") is None:
            self.skipTest("Intersection test requires CadQuery and Open3D")
        from recon3d.mesh import Mesh, load_mesh, save_mesh
        source = self.directory / "box.stl"
        cq.Workplane("XY").box(10, 10, 10).val().exportStl(str(source))
        first = load_mesh(source)
        second = first.v + [3, 4, 5]
        mesh = Mesh(np.vstack((first.v, second)), np.vstack((first.f, first.f + first.n_vertices)))
        output = self.directory / "intersecting.npz"
        save_mesh(output, mesh)
        report = inspect_geometry(output, purpose="print")
        self.assertTrue(report["geometry"]["closed_edge_manifold"])
        self.assertTrue(report["geometry"]["self_intersection"])
        self.assertEqual(report["status"], "failed")

    def test_stl_union_and_colored_3mf_roundtrip(self):
        cq = optional("cadquery")
        if cq is None or optional("open3d") is None or optional("lib3mf") is None:
            self.skipTest("Print regression requires CadQuery, Open3D and lib3mf")
        block = cq.Workplane("XY").box(10, 10, 10).val()
        model = cq.Compound.makeCompound([block, block.translate(cq.Vector(5, 0, 0))])
        source = self.directory / "overlap.step"
        cq.exporters.export(model, str(source))
        output = self.directory / "union.stl"
        report = export_print_stl(source, output)
        self.assertEqual(report["union"], {"solids_before": 2, "solids_after": 1})
        self.assertEqual(report["geometry"]["dimensions"], [15, 10, 10])
        self.assertTrue(report["geometry"]["watertight"])
        with self.assertRaises(FileExistsError):
            export_print_stl(source, output)

        package = regression(self.directory / "run")
        self.assertEqual(package["status"], "passed")
        self.assertEqual(package["3mf"]["attribute_roundtrip"], "passed")
        self.assertEqual(package["3mf"]["geometry"]["dimensions"], [100, 115, 20])
