"""Constrained image routes: measured profiles, depth relief and calibrated visual hull."""

import hashlib
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import find_contours
from shapely.geometry import Polygon
import trimesh as tm

from recon3d import photo_models as pm
from recon3d.backends import resize
from recon3d.camera import Camera
from recon3d.segment import foreground_mask
from recon3d.util import load_image, save_image
from recon3d.volume import reconstruct_volume
from . import SKILL
from .design import Part, solid
from .quality import triangle_mesh


def inference(func, *args):
    import onnxruntime as ort

    choices = {"CUDAExecutionProvider": "cuda", "DmlExecutionProvider": "dml"}
    for backend in ort.get_available_providers():
        if backend in choices:
            try:
                return func(*args, device=choices[backend]), backend
            except (ValueError, RuntimeError):
                pass
    return func(*args, device="cpu"), "CPUExecutionProvider"


def mask_for(image, spec, root, folder, i):
    if "mask" in spec:
        data = load_image(root / spec["mask"])
        mask = data > 0 if data.ndim == 2 else data[:, :, 0] > 127
        info = {"method": "provided"}
    elif "box" in spec:
        hint = dict(id=1, name="foreground", box=spec["box"])
        (_, masks, result), provider = inference(
            pm.segment_parts, image, {"regions": [hint]}, SKILL / "assets/models/sam2"
        )
        mask = masks[1]
        info = dict(method="SAM2.1 Tiny", provider=provider, metrics=result)
    else:
        mask = foreground_mask(image)
        info = dict(method="border/optional GrabCut")
    if mask.shape != image.shape[:2] or not mask.any() or mask.all():
        raise ValueError("Invalid foreground mask")
    if spec.get("fill_holes"):
        mask = ndi.binary_fill_holes(mask)
        info["holes_filled"] = True
    save_image(folder / f"mask-{i}.png", mask.astype(np.uint8) * 255)
    overlay = image.copy()
    overlay[mask] = 0.58 * overlay[mask] + np.array([13, 87, 72])
    save_image(folder / f"overlay-{i}.png", overlay)
    return mask, info


def drawing(path, params, quality="fine"):
    height = float(params["height_mm"])
    if not 0.8 <= height <= 256:
        raise ValueError("Invalid extrusion height")
    if path.suffix.lower() == ".dxf":
        import cadquery as cq
        import ezdxf

        doc = ezdxf.readfile(path)
        if doc.units != 4 or any(
            e.dxftype()
            not in (
                "LINE",
                "ARC",
                "CIRCLE",
                "LWPOLYLINE",
                "POLYLINE",
                "SPLINE",
                "ELLIPSE",
            )
            for e in doc.modelspace()
        ):
            raise ValueError("Require a millimetre DXF with closed profiles only")
        work = cq.importers.importDXF(str(path)).wires().toPending().extrude(height)
        return solid("profile", work, quality), dict(method="DXF extrusion", units="mm")
    width = float(params["width_mm"])
    dark = load_image(path).mean(axis=2) < 128
    loops = find_contours(np.pad(dark.astype(float), 1), 0.5)
    shapes = sorted(
        [Polygon(loop[:, ::-1] * [1, -1]) for loop in loops], key=lambda p: -p.area
    )
    if not shapes or any(not p.is_valid for p in shapes):
        raise ValueError("Invalid drawing contours")
    exterior = shapes[0]
    scale = width / (exterior.bounds[2] - exterior.bounds[0])
    if not 0 < width <= 256 or not all(exterior.contains(p) for p in shapes[1:]):
        raise ValueError("Require one black filled profile without annotations")
    profile = Polygon(exterior.exterior, [p.exterior for p in shapes[1:]])
    if not profile.is_valid:
        raise ValueError("Nested or intersecting drawing contours")
    profile = profile.simplify(0.65, preserve_topology=True)
    mesh = tm.creation.extrude_polygon(profile, height, engine="earcut")
    mesh.apply_scale([scale, scale, 1])
    mesh.apply_translation(-mesh.bounds[0])
    mesh.apply_scale([width / mesh.extents[0], 1, 1])
    return Part("profile", mesh), dict(
        method="raster extrusion", mm_per_pixel=scale, holes=len(shapes) - 1
    )


def relief(image, mask, params, root, folder, quality="fine"):
    """The back plane and relative-depth range are design choices, never measurements."""
    model = root / params["depth_model"]
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pm.ASSETS[0][-1]:
            raise ValueError("Expected pinned RECON3D Depth Anything V2 Small weights")
    depth, provider = inference(pm.depth_anything, image, model)
    lo, hi = np.percentile(depth[mask], [2, 98])
    if hi - lo < 1e-6:
        raise ValueError("No usable depth contrast")
    near = np.clip((depth - lo) / (hi - lo), 0, 1)
    save_image(folder / "inverse-depth.png", np.uint8(near * 255))
    width = float(params["width_mm"])
    rise = float(params.get("rise_mm", 7))
    if not 8 <= width <= 240 or not 1 <= rise <= 30:
        raise ValueError("Relief outside allowed size")
    # Retain foreground contours and gently ramp the background into a full backing.
    height = width * image.shape[0] / image.shape[1]
    limit = 240 if quality == "fine" else 360
    # Keep grid spacing isotropic. Do not invent detail above source resolution.
    ratio = height / width
    cols = min(limit, image.shape[1], int(limit * 1.56 / ratio))
    rows = int(round(cols * ratio))
    if min(rows, cols) < 12 or not 1 / 12 <= ratio <= 225 / 144:
        raise ValueError("Crop extreme aspect ratios before modeling")
    z = 2 + rise * ndi.gaussian_filter(
        resize(mask * (0.13 + 0.87 * near), (rows, cols)), 0.85
    )
    y, x = np.mgrid[0:rows, 0:cols]
    top = np.column_stack(
        (
            x.ravel() * width / (cols - 1),
            y.ravel() * height / (rows - 1),
            z[::-1].ravel(),
        )
    )
    # Side and back share perimeter indices with the sampled top.
    grid = np.arange(rows * cols).reshape(rows, cols)
    a = grid[:-1, :-1].ravel()
    # Split each height-field cell along its shorter 3D diagonal to avoid
    # streaks crossing depth steps. Winding stays outward in both cases.
    b, c, d = a + 1, a + cols + 1, a + cols
    h = top[:, 2]
    diagonal = (abs(h[a] - h[c]) < abs(h[b] - h[d]))[:, None]
    faces = np.vstack(
        [
            np.where(diagonal, np.c_[a, b, c], np.c_[a, b, d]),
            np.where(diagonal, np.c_[a, c, d], np.c_[b, c, d]),
        ]
    )
    rim = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    bottom = top[rim].copy()
    bottom[:, 2] = 0
    b = np.arange(len(bottom)) + len(top)
    c = np.roll(b, -1)
    d = np.roll(rim, -1)
    faces = np.vstack(
        [
            faces,
            np.column_stack((rim, b, c)),
            np.column_stack((rim, c, d)),
            np.column_stack((c, b, np.full(len(b), c.max() + 1))),
        ]
    )
    mesh = tm.Trimesh(
        np.vstack([top, bottom, [width / 2, height / 2, 0]]), faces, process=False
    )
    return Part("relief", mesh), dict(
        method="relative depth relief",
        model=pm.DEPTH,
        depth_provider=provider,
        ai=True,
        depth_is_metric=False,
        backing_mm=2,
        grid=[rows, cols],
    )


def reconstruct(key, value, params, root, folder, quality="fine"):
    if key == "drawing":
        return drawing(root / value, params, quality)
    views = value if key == "views" else [dict(params, photo=value)]
    if not 1 <= len(views) <= 16:
        raise ValueError("Supply 1–16 registered views")
    masks = []
    cameras = []
    depths = []
    evidence = []
    for i, view in enumerate(views):
        image = load_image(root / view["photo"])
        mask, info = mask_for(image, view, root, folder, i)
        if key == "photo":
            if params.get("mode") != "relief":
                raise ValueError(
                    "Select mode=relief explicitly or supply calibrated RECON3D geometry"
                )
            part, details = relief(image, mask, params, root, folder, quality)
            return part, dict(details, segmentation=info)
        masks.append(mask)
        cameras.append(Camera(**view["camera"]))
        depths.append(
            np.load(root / view["depth"], allow_pickle=False)
            if "depth" in view
            else None
        )
        evidence.append(info)
    model = reconstruct_volume(
        cameras,
        masks,
        params["bounds_mm"],
        params.get("resolution", 84 if quality == "fine" else 112),
        depths,
    )
    if model.meta["bounds_clipped_samples"]:
        raise ValueError("Visual hull clips bounds. Extend the calibrated volume.")
    mesh = triangle_mesh(model)
    # Merge near-coincident tetrahedral edge hits without changing the measured scale.
    mesh.merge_vertices(digits_vertex=5)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-7))
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    return Part("hull", mesh), dict(
        method="RECON3D visual hull / TSDF",
        segmentation=evidence,
        ai=any("provider" in i for i in evidence),
        volume=model.meta,
    )
