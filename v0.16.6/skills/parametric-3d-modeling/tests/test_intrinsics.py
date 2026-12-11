"""Focal-length source for views without calibration (0.16.2).

Before 0.16.2 every uncalibrated camera used a fixed 55 degree horizontal field.
Photos with the EXIF 35 mm equivalent tag now use that focal length instead;
explicit K and camera data still win, and the source is reported per view.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from recon3d import util, workflow  # noqa: E402


def _write_jpeg(path, size, focal35=None):
    from PIL import Image
    w, h = size
    img = Image.new("RGB", (w, h), (30, 30, 30))
    img.paste((220, 200, 40), (w // 4, h // 4, 3 * w // 4, 3 * h // 4))
    exif = Image.Exif()
    if focal35 is not None:
        exif.get_ifd(0x8769)[41989] = focal35
    img.save(path, "JPEG", exif=exif)


@unittest.skipUnless(util.pil(), "Pillow is needed to read EXIF")
class ExifFocalTests(unittest.TestCase):
    def test_35mm_equivalent_scales_with_working_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.jpg"
            _write_jpeg(path, (400, 300), focal35=50)
            expected = 50 * np.hypot(400, 300) / 43.2666
            self.assertAlmostEqual(util.exif_focal_px(path, (400, 300)), expected, places=3)
            self.assertAlmostEqual(util.exif_focal_px(path, (200, 150)), expected / 2, places=3)

    def test_missing_tag_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "photo.jpg"
            _write_jpeg(path, (64, 48))
            self.assertIsNone(util.exif_focal_px(path, (64, 48)))

    def test_prepared_view_reports_exif_source_and_uses_its_focal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_jpeg(root / "photo.jpg", (400, 300), focal35=50)
            mask = np.zeros((300, 400), bool)
            mask[75:225, 100:300] = True
            np.save(root / "mask.npy", mask)
            view, configured, _, tested = workflow._prepare_view(
                {"photo": "photo.jpg", "mask": "mask.npy"}, root, 560, 0)
            self.assertEqual(view.intrinsics, "EXIF 35 mm equivalent")
            self.assertFalse(configured)
            self.assertAlmostEqual(tested.K[0, 0], 50 * np.hypot(400, 300) / 43.2666, places=3)


class IntrinsicsFallbackTests(unittest.TestCase):
    def test_default_stays_55_degrees_without_hint(self):
        K = workflow._intrinsics(None, (640, 480))
        self.assertAlmostEqual(K[0, 0], .5 * 640 / np.tan(np.deg2rad(27.5)))

    def test_hint_replaces_default_but_explicit_K_wins(self):
        K = workflow._intrinsics(None, (640, 480), 800.0)
        self.assertEqual(K[0, 0], 800.0)
        self.assertEqual((K[0, 2], K[1, 2]), (320, 240))
        K = workflow._intrinsics([[700, 0, 300], [0, 700, 200], [0, 0, 1]], (640, 480), 800.0)
        self.assertEqual(K[0, 0], 700)


if __name__ == "__main__":
    unittest.main()
