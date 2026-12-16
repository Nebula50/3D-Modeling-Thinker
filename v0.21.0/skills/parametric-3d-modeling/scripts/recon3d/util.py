"""Shared helpers: optional-dependency detection, timing, JSON, image I/O.

Hard dependencies are only NumPy and SciPy. OpenCV and other processing backends are optional. Pillow reads and writes common
photo formats. Optional imports can be disabled with the environment variable
``RECON3D_DISABLE=cv2,skimage,PIL`` (comma separated).
"""
from __future__ import annotations

import importlib
import json
import os
import time
from pathlib import Path

import numpy as np

_DISABLED = {s.strip().lower() for s in os.environ.get("RECON3D_DISABLE", "").split(",") if s.strip()}
_CACHE: dict = {}


def optional(name: str):
    """Import an optional module, returning None if missing or disabled."""
    key = name.lower()
    if key in _DISABLED or key.split(".")[0] in _DISABLED:
        return None
    if name not in _CACHE:
        try:
            _CACHE[name] = importlib.import_module(name)
        except Exception:  # ImportError, but also broken binary wheels
            _CACHE[name] = None
    return _CACHE[name]


def cv2():
    return optional("cv2")


def skimage():
    return optional("skimage")


def pil():
    return optional("PIL.Image")


def disabled_modules():
    return sorted(_DISABLED)


def capability_table() -> dict:
    """Versions of all libraries the package can use (None when unavailable)."""
    out = {}
    for label, mod in (("numpy", "numpy"), ("scipy", "scipy"), ("cv2", "cv2"), ("skimage", "skimage"),
                       ("PIL", "PIL"), ("matplotlib", "matplotlib"), ("trimesh", "trimesh"),
                       ("torch", "torch"), ("onnxruntime", "onnxruntime"), ("sklearn", "sklearn"),
                       ("networkx", "networkx"), ("lib3mf", "lib3mf"), ("cadquery", "cadquery"),
                       ("shapely", "shapely"), ("open3d", "open3d")):
        m = optional(mod)
        out[label] = None if m is None else str(getattr(m, "__version__", "present"))
    return out


class Timer:
    def __init__(self, budget_s: float | None = None):
        self.t0 = time.monotonic()
        self.budget = budget_s

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def left(self) -> float:
        return float("inf") if self.budget is None else self.budget - self.elapsed()

    def expired(self) -> bool:
        return self.left() <= 0


class JsonEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            f = float(o)
            return f if np.isfinite(f) else None
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def dumps(obj, indent=2) -> str:
    return json.dumps(obj, cls=JsonEncoder, ensure_ascii=False, allow_nan=False, indent=indent)


def load_image(path):
    if Path(path).suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    img = pil()
    if img is None:
        raise ValueError("Install Pillow to read photos, or supply an RGB .npy array")
    from PIL import ImageOps
    with img.open(path) as source:
        return np.asarray(ImageOps.exif_transpose(source).convert("RGB"))


def save_image(path, pixels):
    if Path(path).suffix.lower() == ".npy":
        np.save(path, pixels)
        return
    img = pil()
    if img is not None:
        img.fromarray(np.ascontiguousarray(pixels, dtype=np.uint8)).save(path)
        return
    # PNG output for the CPU workflow without Pillow.
    import struct
    import zlib

    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    height, width = pixels.shape[:2]
    color = 0 if pixels.ndim == 2 else 2
    if Path(path).suffix.lower() != ".png" or (color == 2 and pixels.shape[2] != 3):
        raise ValueError("The built-in writer supports grayscale and RGB PNG")
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data)))
    raw = b"".join(b"\x00" + row.tobytes() for row in pixels)
    header = struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def grayscale(img):
    img = np.asarray(img, dtype=float)
    if img.ndim == 3 and img.shape[2] >= 3:
        img = img[..., :3] @ [0.2126, 0.7152, 0.0722]
    if img.ndim != 2 or not img.size or not np.isfinite(img).all():
        raise ValueError("Expected a finite nonempty grayscale or RGB image")
    return img


def exif_focal_px(path, size):
    """Focal length in pixels for an image of size (w, h) from the EXIF 35 mm equivalent.

    The 35 mm equivalent is defined on the full-frame diagonal (43.27 mm), so the result
    does not depend on photo orientation and scales with the working size.
    Returns None when the photo has no such tag or when it is not a readable photo.
    """
    img = pil()
    if img is None or Path(path).suffix.lower() == ".npy":
        return None
    try:
        with img.open(path) as source:
            exif = source.getexif()
            tag = exif.get_ifd(0x8769).get(41989) or exif.get(41989)
    except Exception:
        return None
    try:
        value = float(tag)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value) or value <= 0:
        return None
    w, h = size
    return value * (w * w + h * h) ** 0.5 / 43.2666
