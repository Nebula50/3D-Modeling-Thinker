"""Agent controls (0.16.6): template, validate and summary."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recon3d import control  # noqa: E402


def _project(root, settings):
    path = Path(root) / "project.json"
    path.write_text(json.dumps(settings))
    return path


class TemplateTests(unittest.TestCase):
    def test_template_lists_views_and_defaults(self):
        body = control.template()
        self.assertEqual(len(body["template"]["views"]), 2)
        self.assertIn("iterations", body["template"])


class ValidateTests(unittest.TestCase):
    def test_flags_missing_photo_and_typo(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _project(tmp, {"views": [{"photo": "missing.jpg"}], "bounds": [[-1, -1, -1], [1, 1, 1]],
                                  "iteraitons": 6})
            result = control.validate(path)
            self.assertFalse(result["ok"])
            self.assertTrue(any("photo file not found" in e or "missing.jpg" in e for e in result["errors"]))
            self.assertTrue(any("iteraitons" in w for w in result["warnings"]))

    def test_passes_with_photo_and_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "photo.jpg").write_bytes(b"x")
            path = _project(tmp, {"views": [{"photo": "photo.jpg"}], "bounds": [[-1, -1, -1], [1, 1, 1]],
                                  "size_mm": 240})
            result = control.validate(path)
            self.assertTrue(result["ok"], result["errors"])
            self.assertTrue(any("55°" in w for w in result["warnings"]))

    def test_requires_a_geometry_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "photo.jpg").write_bytes(b"x")
            path = _project(tmp, {"views": [{"photo": "photo.jpg"}]})
            result = control.validate(path)
            self.assertFalse(result["ok"])
            self.assertTrue(any("bounds" in e for e in result["errors"]))

    def test_rejects_out_of_range_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "photo.jpg").write_bytes(b"x")
            path = _project(tmp, {"views": [{"photo": "photo.jpg"}], "bounds": [[-1, -1, -1], [1, 1, 1]],
                                  "max_image_side": 50, "colors": 40})
            result = control.validate(path)
            self.assertFalse(result["ok"])
            self.assertEqual(len(result["errors"]), 2)


class SummaryTests(unittest.TestCase):
    def test_warns_when_no_local_correction_was_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = {"iterations": [{"iteration": 0, "accepted": True, "objective": .01},
                                     {"iteration": 1, "accepted": False, "objective": .01}],
                      "best": {"objective": .01, "views": [{"silhouette_iou": .99}]},
                      "geometry": {"closed_edge_manifold": True, "degenerate_faces": 0}}
            (Path(tmp) / "report.json").write_text(json.dumps(report))
            result = control.summary(tmp)
            self.assertFalse(result["clean"])
            self.assertIn("no local correction was accepted", result["warnings"])
            self.assertEqual(result["local_accepted"], 0)

    def test_reports_improvement_and_iou(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = {"iterations": [{"iteration": 0, "accepted": True, "objective": .010},
                                     {"iteration": 1, "accepted": True, "objective": .008,
                                      "geometric_change": {"changed_vertices": 12}}],
                      "best": {"objective": .008, "views": [{"silhouette_iou": .97}]},
                      "geometry": {"closed_edge_manifold": True, "degenerate_faces": 0},
                      "provenance": {"reconstructed": 5, "estimated": 10}}
            (Path(tmp) / "report.json").write_text(json.dumps(report))
            (Path(tmp) / "model.3mf").write_bytes(b"x")
            result = control.summary(tmp)
            self.assertEqual(result["local_improvement_percent"], 20.0)
            self.assertEqual(result["iterations"][1]["changed_vertices"], 12)
            self.assertEqual(result["warnings"], [])


class ProvenanceTests(unittest.TestCase):
    def test_warns_when_every_face_is_estimated(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = {"iterations": [{"iteration": 0, "accepted": True, "objective": .01}],
                      "best": {"objective": .01, "views": [{"silhouette_iou": .99}]},
                      "geometry": {"closed_edge_manifold": True, "degenerate_faces": 0},
                      "provenance": {"estimated": 120}}
            (Path(tmp) / "report.json").write_text(json.dumps(report))
            (Path(tmp) / "model.3mf").write_bytes(b"x")
            result = control.summary(tmp)
            self.assertTrue(any("every face is estimated" in w for w in result["warnings"]))


if __name__ == "__main__":
    unittest.main()
