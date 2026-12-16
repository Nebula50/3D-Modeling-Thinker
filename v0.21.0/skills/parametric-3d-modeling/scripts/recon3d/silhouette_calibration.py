"""Recover approximate camera poses from masks and an explicit geometric prior."""

import itertools
import time

import numpy as np
from scipy import ndimage as ndi

from .camera import Camera, rodrigues
from .mesh import Mesh
from .optimize import _boundary, _chamfer, _iou
from .render import rasterize
from .surfaces import NurbsSurface


def _bounded_number(value, name, minimum, maximum):
    if (type(value) not in (int, float) or not np.isfinite(value)
            or not minimum <= value <= maximum):
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return float(value)


def _prior_camera(spec, original, working):
    allowed = {"eye", "target", "up", "focal_px", "ortho_scale"}
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError("camera_prior only accepts eye, target, up, focal_px and ortho_scale")
    if "eye" not in spec or "target" not in spec:
        raise ValueError("camera_prior needs eye and target in the model's world coordinates")
    vectors = [np.asarray(spec[key], float) for key in ("eye", "target")]
    up = np.asarray(spec.get("up", (0, 0, 1)), float)
    if any(v.shape != (3,) or not np.isfinite(v).all() for v in [*vectors, up]):
        raise ValueError("camera_prior eye, target and up must be finite 3D vectors")
    focal, scale = spec.get("focal_px"), spec.get("ortho_scale")
    if focal is not None and scale is not None:
        raise ValueError("camera_prior focal_px and ortho_scale are mutually exclusive")
    camera = Camera.look_at(
        *vectors, up=up, size=original.size, name=working.name,
        focal_px=None if focal is None else _bounded_number(focal, "camera_prior.focal_px", 1, 1e6),
        ortho_scale=None if scale is None else _bounded_number(scale, "camera_prior.ortho_scale", 1e-8, 1e8),
    )
    if focal is None and scale is None:
        camera = Camera(original.K, camera.R, camera.t, size=original.size, name=working.name)
    return camera.scaled(working.size)


def _bounds_proxy(bounds):
    box = np.asarray(bounds, float)
    if box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[1] <= box[0]):
        raise ValueError("Silhouette fallback needs an ordered nonempty 3D world box")
    low, high = box
    vertices = np.array(list(itertools.product(*zip(low, high))))
    triangles = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
                 [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                 [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return Mesh(vertices, triangles)


def _mask_score(reference, candidate, distance):
    overlap = _iou(reference, candidate)
    if not candidate.any():
        return 2.0
    boundary = _boundary(candidate)
    coarse_distance = np.mean(distance[boundary]) / np.hypot(*reference.shape)
    return 1 - overlap + .3 * coarse_distance


def fit_silhouette_camera(mesh, view, prior, *, max_render_side=208, time_budget_s=10.0):
    """Refine a supplied pose by bounded render-and-compare of silhouette masks."""
    initial = view.scaled(min(1., max_render_side / max(view.camera.size)))
    centre = mesh.bounds.mean(axis=0)
    span = np.linalg.norm(np.ptp(mesh.bounds, axis=0))
    if span <= 0 or not mesh.n_faces:
        raise ValueError("Silhouette pose fitting needs a nonempty 3D seed")
    if np.count_nonzero(initial.mask) < 16:
        raise ValueError("Reference silhouette is too small in the working image to fit a pose")
    corners = np.array(list(itertools.product(*zip(*mesh.bounds))))
    camera_center = prior.to_cam(centre)
    if np.any(prior.to_cam(corners)[:, 2] <= 0):
        raise ValueError("camera_prior points away from the seed or crosses its near plane")
    start = time.monotonic()
    steps = np.array([.12, .12, .12, .065, .065, .10])
    limits = np.array([.32, .32, .32, .35, .35, .65])
    parameters = np.zeros(6)
    if prior.ortho:
        steps[-1] = 0

    def camera(offset, size):
        rotation = rodrigues(offset[:3]) @ prior.R
        translation = camera_center + offset[3:] * span - rotation @ centre
        return Camera(prior.K, rotation, translation, prior.size, prior.ortho, prior.name).scaled(size)

    calls = 0
    for side, factors in ((112, (1, .6, .35)), (max_render_side, (.25, .25, .14, .14, .075, .075))):
        work = initial.scaled(min(1., side / max(initial.camera.size)))
        reference = work.mask
        distance = ndi.distance_transform_edt(~_boundary(reference))

        def score(offset):
            nonlocal calls
            pose = camera(offset, work.camera.size)
            if np.any(pose.to_cam(corners)[:, 2] <= 0):
                return 2.0
            calls += 1
            candidate = rasterize(mesh, pose).mask
            return _mask_score(reference, candidate, distance)

        best = score(parameters)
        for factor in factors:
            if time.monotonic() - start >= time_budget_s:
                break
            for dimension, step in enumerate(steps * factor):
                if not step or time.monotonic() - start >= time_budget_s:
                    continue
                old = parameters.copy()
                for sign in (-1, 1):
                    trial = old.copy()
                    trial[dimension] += sign * step
                    if abs(trial[dimension]) > limits[dimension]:
                        continue
                    value = score(trial)
                    if value < best - 1e-6:
                        best, parameters = value, trial

    initial_camera = prior.scaled(initial.camera.size)
    fitted = camera(parameters, initial.camera.size)
    original_mask = rasterize(mesh, initial_camera).mask
    fitted_mask = rasterize(mesh, fitted).mask
    before, after = (_iou(initial.mask, mask) for mask in (original_mask, fitted_mask))
    accepted = bool(after > before + 1e-4)
    result = fitted if accepted else initial_camera
    result_mask = fitted_mask if accepted else original_mask
    return result.scaled(view.camera.size), {
        "source": "silhouette fitted to seed" if accepted else "supplied approximate prior",
        "accepted": accepted,
        "initial_iou": before,
        "silhouette_iou": _iou(initial.mask, result_mask),
        "outline_rmse_working_px": _chamfer(initial.mask, result_mask) if result_mask.any() else None,
        "measurement_size": list(result.size),
        "raster_evaluations": calls + 2,
        "elapsed_s": time.monotonic() - start,
    }


def _axis_spread(cameras, centre):
    directions = np.array([-cam.R[2] if cam.ortho else cam.eye - centre for cam in cameras])
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths <= 1e-9):
        raise ValueError("A camera prior coincides with the silhouette bounds centre")
    directions /= lengths[:, None]
    inner = np.abs(directions @ directions.T)
    return float(np.degrees(np.arccos(np.clip(inner.min(), 0, 1))))


def recover_silhouette_calibration(views, configured, originals, settings, seed, rejected_reason):
    """Fit missing poses to a seed, or validate priors for a bounded visual hull."""
    fallback = settings.get("silhouette_fallback", True)
    if not isinstance(fallback, (bool, dict)):
        raise ValueError("silhouette_fallback must be true, false or an options object")
    if fallback is False:
        raise ValueError(rejected_reason)
    options = fallback if isinstance(fallback, dict) else {}
    if set(options) - {"time_budget_s", "min_iou"}:
        raise ValueError("silhouette_fallback supports time_budget_s and min_iou")
    items = settings["views"]
    missing = [i for i, ready in enumerate(configured) if not ready]
    if any("camera_prior" not in items[i] for i in missing):
        raise ValueError(f"{rejected_reason}. Add registered cameras or camera_prior for every "
                         "unregistered view with a seed model or known world bounds")
    if any((items[i].get("depth") or {}).get("measured") for i in missing):
        raise ValueError("Measured depth requires registered poses for each reference camera")
    budget = _bounded_number(options.get("time_budget_s", 20), "silhouette_fallback.time_budget_s", .2, 180)
    min_iou = _bounded_number(options.get("min_iou", .55), "silhouette_fallback.min_iou", 0, 1)
    bounds = settings.get("bounds")
    if seed is None and (bounds is None or len(views) < 2):
        raise ValueError(f"{rejected_reason}. Approximate cameras need a 3D seed or at least "
                         "two separated views with known world bounds")
    fitted = [view.camera for view in views]
    rows = [{"name": cam.name, "source": "registered camera", "camera": cam.to_dict()} for cam in fitted]
    shape = seed.tessellate((28, 28)) if isinstance(seed, NurbsSurface) else seed
    box = _bounds_proxy(bounds) if shape is None else None
    for i in missing:
        view = views[i]
        try:
            camera = _prior_camera(items[i]["camera_prior"], originals[i], view.camera)
            if shape is not None:
                camera, metrics = fit_silhouette_camera(shape, view, camera, time_budget_s=budget / max(1, len(missing)))
                if metrics["silhouette_iou"] < min_iou:
                    overlap = metrics["silhouette_iou"]
                    raise ValueError(f"3D seed covers the silhouette poorly (IoU {overlap:.3f})")
            else:
                work = view.scaled(min(1., 208 / max(view.camera.size)))
                projection = rasterize(box, camera.scaled(work.camera.size)).mask
                coverage = float(np.count_nonzero(projection & work.mask) / work.mask.sum())
                if np.any(camera.to_cam(box.v)[:, 2] <= 0) or coverage < .95:
                    raise ValueError(f"Projected world bounds cover only {coverage:.1%} of the silhouette "
                                     "or cross the camera plane")
                metrics = {"source": "supplied approximate prior", "visual_hull_bounds_coverage": coverage}
        except (ValueError, TypeError) as error:
            raise ValueError(f"{view.camera.name}: {error}") from error
        fitted[i] = camera
        rows[i] = {"name": view.camera.name, "camera": camera.to_dict(), **metrics}
    spread = None
    if box is not None:
        spread = _axis_spread(fitted, box.bounds.mean(axis=0))
        if spread < 8:
            raise ValueError("Approximate visual-hull cameras need at least 8° of viewing-axis separation")
    for view, camera in zip(views, fitted):
        view.camera = camera
    return None, {
        "method": "silhouette calibration from a 3D seed" if shape is not None else "approximate visual-hull cameras",
        "silhouette_only": True, "rejected_stereo_reason": rejected_reason,
        "evidence": "Projected contours and supplied scene priors. Interior and occluded shape remain underconstrained.",
        "world_scale_source": "supplied seed or bounds coordinates",
        "view_axis_spread_deg": spread, "cameras": rows,
    }, ()
