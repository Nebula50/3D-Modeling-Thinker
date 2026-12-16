import unittest

from recon3d.dimensions import audit_dimensions, dimension_spec, scale_target
from recon3d.mesh import Mesh
from recon3d.workflow import _print_validation


class DimensionalReferenceTests(unittest.TestCase):
    def test_scale_and_audit(self):
        points = [[0, 0, 0], [10, 4, 2], [2, 2, 1], [8, 2, 1]]
        mesh = Mesh(points, [[0, 1, 2], [1, 2, 3]], units="relative")
        spec = dimension_spec({"mesh": "seed.npz", "scale_from_dimensions": True,
                               "reference_dimensions_mm": {"length": 5000, "width": 2000, "wheelbase": 3000},
                               "axle_vertices": [2, 3]})
        expected = scale_target(mesh, spec)
        self.assertAlmostEqual(expected, 5000)
        audit = audit_dimensions(mesh.scaled_to(expected), spec, .001)
        self.assertTrue(all(result["within_target"] for result in audit["values"].values()))

    def test_print_gate_distinguishes_screen_from_full_validation(self):
        detail = dict(closed_edge_manifold=True, signed_volume=1, self_intersection=False,
                      vertex_manifold=None, self_intersection_method="cpu_nonadjacent_triangles")
        self.assertEqual(_print_validation(detail), "blocked_incomplete_geometry_check")
        detail.update(vertex_manifold=True, self_intersection_method="open3d")
        self.assertEqual(_print_validation(detail), "passed_geometry")
        detail["self_intersection"] = True
        self.assertEqual(_print_validation(detail), "failed_geometry")
