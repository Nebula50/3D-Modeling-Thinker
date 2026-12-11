"""Reconstruct an individual fender as a tensor-product surface in calibrated views."""

import json
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr

from dimensional_precision import DEFAULT_PRECISION_MM, precision_mm

from . import features, segment, util
from .camera import Camera
from .mesh import RECONSTRUCTED, load_mesh, save_mesh
from .optimize import _observations, evaluate
from .render import rasterize, shade
from .surfaces import NurbsSurface, continuity, curvature, fit_surface, join_surfaces
from .workflow import _calibrate, _export_precision, _prepare_view, _stereo


def load_patch(path):
    with np.load(path, allow_pickle=False) as data:
        return NurbsSurface(data["control"], tuple(data["degree"]), data["weights"],
                            (data["knots_u"], data["knots_v"]))


def _reverse_u(patch):
    knots, cross = patch.knots
    return NurbsSurface(patch.control[::-1], patch.degree, patch.weights[::-1],
                        (knots[0] + knots[-1] - knots[::-1], cross))


def _attach(patch, seams):
    free = np.ones(patch.weights.shape, bool)
    for side, (neighbor, order) in seams.items():
        rows = slice(0, order + 1) if side == "start" else slice(-order - 1, None)
        if not free[rows].all():
            raise ValueError("Seam constraints overlap in the fender control grid")
        if side == "start":
            patch = join_surfaces(neighbor, patch, order)
        else:
            patch = _reverse_u(join_surfaces(_reverse_u(neighbor), _reverse_u(patch), order))
        free[rows] = False
    return patch, free


def _depth_surface(view, count):
    if view.depth is None:
        raise ValueError("The side view needs aligned depth, a stereo partner or an initial fender surface")
    mask = view.mask
    y, x = np.nonzero(mask)
    top = np.full(mask.shape[1], mask.shape[0])
    bottom = np.full(mask.shape[1], -1)
    np.minimum.at(top, x, y)
    np.maximum.at(bottom, x, y)
    columns = np.arange(x.min(), x.max() + 1)
    if (len(columns) < count[0] or np.any(bottom[columns] < 0)
            or np.any(mask[:, columns].sum(axis=0) != bottom[columns] - top[columns] + 1)):
        raise ValueError("Use an unobstructed side view with a continuous panel strip, or supply an initial patch")
    valid = np.isfinite(view.depth[y, x]) & (view.depth[y, x] > 0) & (bottom[x] > top[x])
    valid &= view.confidence[y, x] > .4
    x, y = x[valid], y[valid]
    if len(x) < np.prod(count):
        raise ValueError("Insufficient supported depth samples inside the fender")
    sample = np.linspace(0, len(x) - 1, min(len(x), 16000)).astype(int)
    x, y = x[sample], y[sample]
    uv = np.column_stack(((x - columns[0]) / (columns[-1] - columns[0]),
                          (y - top[x]) / (bottom[x] - top[x])))
    xyz = view.camera.unproject(x + .5, y + .5, view.depth[y, x])
    return fit_surface(uv, xyz, count=count, reliability=view.confidence[y, x])


def _roi_mask(photo, roi):
    # The box is a localization hint in the original, EXIF-oriented photo.
    image = segment.rgb8(util.load_image(photo))
    h, w = image.shape[:2]
    box = np.asarray(roi)
    if box.shape != (4,) or box.dtype.kind not in "iu":
        raise ValueError("fender_roi needs four integer pixel coordinates [x,y,width,height]")
    x, y, width, height = map(int, box)
    if min(x, y) < 0 or min(width, height) < 6 or x + width > w or y + height > h:
        raise ValueError("fender_roi lies outside the photograph or is too small")
    cv = util.cv2()
    mask = np.zeros((h, w), np.uint8)
    if cv is not None and (width < w or height < h):
        try:
            cv.grabCut(image[..., ::-1].copy(), mask, (x, y, width, height),
                       np.zeros((1, 65)), np.zeros((1, 65)), 5, cv.GC_INIT_WITH_RECT)
            foreground = np.isin(mask, [cv.GC_FGD, cv.GC_PR_FGD])
            if foreground.any():
                return foreground
        except cv.error:
            pass
    mask.fill(0)
    mask[y:y+height, x:x+width] = segment.foreground_mask(image[y:y+height, x:x+width], method="border")
    return mask.astype(bool)


def _control_basis(patch, samples):
    axes = [np.linspace(*patch.parameter_domain(i), samples) for i in (0, 1)]
    a, b = [patch._basis(i, axis, 0) for i, axis in enumerate(axes)]
    basis = np.einsum("ui,vj,ij->uvij", a, b, patch.weights).reshape(samples**2, -1)
    return basis / basis.sum(axis=1, keepdims=True)


def _control_step(mesh, views, basis, free):
    matrices, rhs = [], []
    budget = max(40, min(450, 1200 // len(views)))
    for view in views:
        for indices, values, error in _observations(mesh, view, budget, .9):
            if not len(indices):
                continue
            # Chain the image/depth derivative through the rational surface basis.
            block = np.einsum("ndej,nec->ndcj", values, basis[indices][:, :, free])
            matrices.append(sparse.csr_matrix(block.reshape(error.size, -1)))
            rhs.append(error.ravel())
    if not matrices:
        return np.zeros((free.sum(), 3))
    system = sparse.vstack(matrices, format="csr")
    damp = max(.001, .2 * np.linalg.norm(system.data) / np.sqrt(system.shape[1]))
    return lsqr(system, np.concatenate(rhs), damp=damp, iter_lim=80)[0].reshape(-1, 3)


def _crease_landmarks(points, samples):
    """Attach observed locations to the panel itself on its normalized UV grid."""
    entries = []
    cells = samples - 1
    for point in points:
        uv = np.asarray(point["uv"], float)
        if uv.shape != (2,) or not np.isfinite(uv).all() or np.any((uv < 0) | (uv > 1)):
            raise ValueError("Crease coordinates must lie in the normalized panel UV square")
        i, j = np.minimum(np.floor(uv * cells).astype(int), cells - 1)
        du, dv = uv * cells - [i, j]
        face = i*cells + j
        if du >= dv:
            bary = [1-du, du-dv, dv]
        else:
            face += cells*cells
            bary = [1-dv, du, dv-du]
        entries.append(dict(face=int(face), bary=bary, pixel=point["pixel"], weight=point.get("weight", 1)))
    return entries


def run_fender(project, destination):
    project, destination = Path(project), Path(destination)
    config = json.loads(project.read_text())
    root = project.parent
    if destination.exists():
        raise ValueError("Choose a new fender output directory")
    units = config.get("scene_units", "relative")
    if units not in {"mm", "relative"}:
        raise ValueError("scene_units must be mm or relative")
    count = tuple(config.get("control_grid", [7, 5]))
    iterations = config.get("iterations", 6)
    budget = config.get("time_budget_s", 90)
    if not 1 <= budget <= 3600:
        raise ValueError("time_budget_s must be between 1 and 3600")
    goal = precision_mm(config.get("precision_mm", DEFAULT_PRECISION_MM))
    if (len(count) != 2 or any(type(n) is not int or not 4 <= n <= 12 for n in count)
            or type(iterations) is not int or not 0 <= iterations <= 30 or not 1 <= len(config["views"]) <= 12):
        raise ValueError("Use 4–12 controls per axis, 0–30 iterations and 1–12 registered views")
    limit = config.get("max_image_side", 560)
    if not 96 <= limit <= 1200:
        raise ValueError("Use a working image side between 96 and 1200 pixels")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        draft = Path(temp) / "panel"
        draft.mkdir()
        seed = load_patch(root / config["surface"]) if config.get("surface") else None
        views, methods, originals, poses = [], [], [], []
        samples = 35
        for i, raw in enumerate(config["views"]):
            item = dict(raw)
            predicted_roi = False
            if (seed is not None and "camera" in item and not
                    any(item.get(k) is not None for k in ("mask", "parts", "fender_roi"))):
                image = util.load_image(root / item["photo"])
                h, w = image.shape[:2]
                camera = Camera(**{"size": (w, h), **item["camera"]})
                uv, depth = camera.project(seed.tessellate((25, 25)).v)
                if (depth <= 0).any() or not np.isfinite(uv).all():
                    raise ValueError("Initial fender is outside this view. Provide a visible view")
                margin = np.maximum(4, np.ptp(uv, axis=0)*.13)
                lo = np.maximum(np.floor(uv.min(axis=0)-margin).astype(int), 0)
                hi = np.minimum(np.ceil(uv.max(axis=0)+margin).astype(int), (w, h))
                item["fender_roi"] = np.r_[lo, hi-lo]
                predicted_roi = True
            if "fender_roi" in item:
                mask = _roi_mask(root / item["photo"], item["fender_roi"])
                path = Path(temp) / f"region-{i}.npy"
                np.save(path, mask)
                item["mask"] = str(path.resolve())
                method = "projected fender region" if predicted_roi else "region-guided segmentation"
            elif "parts" in item:
                method = "part label"
            elif item.get("mask"):
                method = "supplied panel mask"
            else:
                raise ValueError("Each view needs a fender mask, fender_roi or a labelled part")
            if item.get("surface_landmarks"):
                raise ValueError("Use crease_points with panel UV coordinates for panel landmarks")
            item["surface_landmarks"] = _crease_landmarks(item.get("crease_points", []), samples)
            view, registered, _, original = _prepare_view(item, root, limit, i)
            poses.append(registered)
            originals.append(original)
            if "parts" in item:
                part = int(config.get("part_id", 1))
                if part not in view.parts:
                    raise ValueError(f"{view.camera.name}: the fender label is missing")
                view.mask = view.parts[part]
                view.parts = {}
            view.confidence = np.where(view.mask, view.confidence, 0.)
            if view.depth is not None:
                view.depth[~view.mask] = np.nan
            views.append(view)
            methods.append(method)
        _, calibration, tracks = _calibrate(views, poses, originals, config, seed)
        if units == "mm" and calibration.get("scale") == "relative":
            raise ValueError("Metric automatic pose needs a measured camera baseline")
        stereo = config.get("stereo", [])
        side_view = config.get("side_view", 0)
        if type(side_view) is not int or not 0 <= side_view < len(views):
            raise ValueError("side_view must index an input view")
        if (seed is None and views[side_view].depth is None and not stereo and len(views) >= 2
                and all(not v.camera.ortho for v in views[:2])):
            other = 1 if side_view == 0 else 0
            stereo = {"views": [side_view, other],
                      "disparities_px": [1, min(96, views[side_view].camera.size[0]-1)]}
        for pair in ([stereo] if isinstance(stereo, dict) else stereo):
            _stereo(views, pair, units)
        fit_error = None
        if seed is not None:
            patch = seed
        else:
            patch, fit_error = _depth_surface(views[side_view], count)
        if max(patch.weights.shape) > 16:
            raise ValueError("Use at most 16 control points per axis for local fitting")
        seams = {}
        for side, spec in config.get("seams", {}).items():
            if side not in ("start", "end") or spec["order"] not in (0, 1, 2):
                raise ValueError("Seams use start or end and order 0, 1 or 2")
            seams[side] = load_patch(root / spec["surface"]), spec["order"]
        patch, free = _attach(patch, seams)
        basis = _control_basis(patch, samples)
        mesh = patch.tessellate((samples, samples))
        mesh.units = units
        initial = mesh.v.copy()
        mesh.name = "fender"
        metrics = evaluate(mesh, views, photo_tracks=tracks)
        history = [dict(iteration=0, accepted=True, mesh_quality=mesh.quality(), **metrics)]
        start = time.monotonic()
        for step in range(1, iterations + 1):
            if not free.any() or time.monotonic() - start >= budget:
                break
            started = time.monotonic()
            shift = _control_step(mesh, views, basis, free.ravel())
            extent = np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])
            shift *= min(1., .08 * extent / max(np.linalg.norm(shift, axis=1).max(), 1e-12))
            accepted = False
            for scale in (1., .5, .2):
                candidate = patch.control.copy()
                candidate[free] += scale * shift
                trial = mesh.copy()
                trial.set_vertices(basis @ candidate.reshape(-1, 3))
                if np.any((trial.face_vectors() * mesh.face_vectors()).sum(axis=1) <= 0):
                    continue
                new = evaluate(trial, views, photo_tracks=tracks)
                # Retain depth support when comparing depth error across proposals.
                if any(old["depth_overlap_pixels"] and new_view["depth_overlap_pixels"] < .95 * old["depth_overlap_pixels"]
                       for old, new_view in zip(metrics["views"], new["views"])):
                    continue
                if new["objective"] < metrics["objective"] - 1e-8:
                    patch.control = candidate
                    mesh, metrics, accepted = trial, new, True
                    break
            history.append(dict(iteration=step, accepted=accepted, iteration_s=time.monotonic()-started,
                                mesh_quality=mesh.quality(), **metrics))
            if not accepted:
                break
        np.savez_compressed(draft / "fender-surface.npz", control=patch.control, weights=patch.weights,
                            knots_u=patch.knots[0], knots_v=patch.knots[1], degree=patch.degree)
        reopened_patch = load_patch(draft / "fender-surface.npz")
        exported = reopened_patch.tessellate((samples, samples))
        exported.name, exported.units = mesh.name, units
        support = evaluate(exported, views, maps=True)["face_maps"]
        supported = ((support["confidence"] > .25) & np.isfinite(support["depth_rmse_scene_units"])
                     & (support["depth_rmse_scene_units"] <= .01*np.linalg.norm(np.ptp(exported.bounds,axis=0))))
        exported.face_prov[supported] = RECONSTRUCTED
        save_mesh(draft / "fender-mesh.npz", exported)
        mesh = load_mesh(draft / "fender-mesh.npz")
        final = evaluate(mesh, views, maps=True, photo_tracks=tracks)
        for i, view in enumerate(views, 1):
            prefix = f"view-{i:02d}"
            buf = rasterize(mesh, view.camera)
            util.save_image(draft / f"{prefix}-render.png", shade(mesh, buf))
            util.save_image(draft / f"{prefix}-errors.png", final["error_images"][i-1])
            util.save_image(draft / f"{prefix}-mask.png", view.mask.astype(np.uint8)*255)
            rings = [features.douglas_peucker(ring, .5) for ring in features.contours(view.mask)]
            (draft / f"{prefix}-contours.json").write_text(util.dumps(rings))
        grid = np.meshgrid(*(np.linspace(*patch.parameter_domain(i), samples) for i in (0,1)), indexing="ij")
        principal = curvature(reopened_patch, np.stack(grid, axis=-1).reshape(-1,2))
        np.save(draft / "principal-curvatures.npy", principal.reshape(samples,samples,2))
        measured_seams = {side: continuity(neighbor, reopened_patch) if side == "start" else
                          continuity(reopened_patch, neighbor) for side, (neighbor, _) in seams.items()}
        report = dict(component="fender", units=units, segmentation=methods, depth_fit_rmse=fit_error,
                      calibration=calibration, photo_track_reprojection=final["photo_track_reprojection"],
                      history=history, best_objective=final["objective"], views=final["views"],
                      digital_export=_export_precision(exported, mesh, goal), precision_target_mm=goal,
                      depth_supported_faces=int(supported.sum()), seams=measured_seams, max_surface_shift=float(np.linalg.norm(mesh.v-initial,axis=1).max()),
                      interior_depth_observed=any(v["depth_overlap_pixels"] for v in final["views"]))
        (draft / "report.json").write_text(util.dumps(report))
        draft.rename(destination)
    return report
