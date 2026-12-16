"""Locate reproducible image discrepancies on a panel and tessellate the CAD patch."""

import numpy as np
from scipy import ndimage as ndi

from .mesh import ESTIMATED, Mesh
from .render import rasterize


def panel_feedback(mesh, views, *, contour_tolerance_px, depth_tolerance, measured_depth, images=False):
    """Report where the projected panel disagrees with each segmented view."""
    visible = np.zeros(mesh.n_faces, np.int32)
    depth_support = np.zeros(mesh.n_faces, np.int32)
    metric_support = np.zeros(mesh.n_faces, np.int32)
    suspect = np.zeros(mesh.n_faces, np.int32)
    reports = []
    overlays = []
    for index, (view, is_metric) in enumerate(zip(views, measured_depth), 1):
        rendered = rasterize(mesh, view.camera)
        predicted, reference = rendered.mask, view.mask
        faces = rendered.face_id
        visible[np.unique(faces[predicted])] += 1
        contours = []
        flagged = []
        for source, target in ((predicted, reference), (reference, predicted)):
            boundary = source & ~ndi.binary_erosion(source)
            target_boundary = target & ~ndi.binary_erosion(target)
            if boundary.any() and target_boundary.any():
                distance, nearest = ndi.distance_transform_edt(~target_boundary, return_indices=True)
                contours.append(distance[boundary])
                mismatched = boundary & (distance > contour_tolerance_px)
                if source is predicted:
                    flagged.append(faces[mismatched])
                else:
                    flagged.append(faces[tuple(nearest[:, mismatched])])
        contour_error = np.concatenate(contours) if contours else np.empty(0)

        depth_error = np.empty(0)
        depth_bad = np.zeros(reference.shape, bool)
        supported = np.zeros(reference.shape, bool)
        if view.depth is not None:
            common = predicted & reference & np.isfinite(view.depth) & (view.depth > 0)
            supported = common if view.confidence is None else common & (view.confidence > .48)
            depth_error = rendered.depth[supported] - view.depth[supported]
            depth_ids = np.unique(faces[supported])
            depth_support[depth_ids] += 1
            if is_metric:
                metric_support[depth_ids] += 1
            depth_bad[supported] = np.abs(depth_error) > depth_tolerance
            flagged.append(faces[depth_bad])

        marker = view.surface_landmarks
        if marker is not None:
            marker.validate(mesh)
            _, xyz = marker.positions(mesh)
            uv, z = view.camera.project(xyz)
            error = np.linalg.norm(uv - marker.pixels, axis=1)
            flagged.append(marker.faces[(z > 0) & (error > contour_tolerance_px) & (marker.weights > .4)])

        bad_faces = np.unique(np.concatenate(flagged)) if flagged else np.empty(0, int)
        suspect[bad_faces] += 1
        if images:
            image = np.full((*reference.shape, 3), 34, np.uint8)
            image[predicted & reference] = [121, 127, 135]
            image[supported] = [72, 152, 114]
            image[predicted & ~reference] = [224, 97, 81]
            image[reference & ~predicted] = [93, 150, 236]
            image[depth_bad] = [240, 178, 53]
            overlays.append(image)
        reports.append({
            "view": index,
            "camera": view.camera.name,
            "reference_pixels": int(reference.sum()),
            "projected_pixels": int(predicted.sum()),
            "missing_pixels": int((reference & ~predicted).sum()),
            "extra_pixels": int((predicted & ~reference).sum()),
            "contour_p95_px": float(np.percentile(contour_error, 95)) if len(contour_error) else None,
            "contour_samples": len(contour_error),
            "depth_support": ("measured" if is_metric else "estimated") if len(depth_error) else "none",
            "reliable_depth_pixels": len(depth_error),
            "depth_outlier_pixels": int(depth_bad.sum()),
            "depth_mae_scene_units": float(np.mean(np.abs(depth_error))) if len(depth_error) else None,
            "depth_p95_scene_units": float(np.percentile(np.abs(depth_error), 95)) if len(depth_error) else None,
            "suspect_faces": len(bad_faces),
        })
    evidence = {"visible_views": visible, "depth_supported_views": depth_support,
                "measured_depth_views": metric_support, "suspect_views": suspect}
    return reports, evidence, overlays


def editable_controls(mesh, basis, free, suspect):
    """Fit the B-spline controls with material influence in the discrepant faces."""
    if not suspect.any():
        return np.zeros_like(free)
    face_weights = basis[mesh.f[suspect > 0]].mean(axis=1)
    weights = face_weights.max(axis=0)
    return free & (weights.reshape(free.shape) > .04)


def _patch_grid(patch, axes):
    uv = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    positions = patch.evaluate(uv)
    indices = np.arange(len(uv)).reshape(len(axes[0]), len(axes[1]))
    a, b, c, d = (item.ravel() for item in (indices[:-1, :-1], indices[1:, :-1],
                                          indices[1:, 1:], indices[:-1, 1:]))
    faces = np.vstack((np.c_[a, b, c], np.c_[a, c, d]))
    return Mesh(positions, faces, face_prov=np.full(len(faces), ESTIMATED))


def _segment_distance(points, a, b):
    delta = b - a
    squared_length = (delta**2).sum(axis=-1)
    fraction = np.clip(np.divide(((points-a)*delta).sum(axis=-1), squared_length,
                                 out=np.zeros_like(squared_length), where=squared_length > 0), 0, 1)
    return np.linalg.norm(points-a-fraction[..., None]*delta, axis=-1)


def _facet_distance(points, a, b, c):
    ab, ac, ap = b-a, c-a, points-a
    normal = np.cross(ab, ac)
    squared_area = (normal**2).sum(axis=-1)
    valid = squared_area > 0
    inside = (valid & ((np.cross(ap, ac)*normal).sum(axis=-1) >= 0)
              & ((np.cross(ab, ap)*normal).sum(axis=-1) >= 0)
              & ((np.cross(c-b, points-b)*normal).sum(axis=-1) >= 0))
    altitude = np.divide(np.abs((ap*normal).sum(axis=-1)), np.sqrt(squared_area),
                         out=np.zeros_like(squared_area), where=valid)
    perimeter = np.minimum.reduce([_segment_distance(points, a, b), _segment_distance(points, b, c),
                                   _segment_distance(points, c, a)])
    return np.where(inside, altitude, perimeter)


def adaptive_panel_mesh(patch, tolerance, *, max_axis_samples=129, min_samples=5):
    """Split UV grid intervals where the sampled deviation from a facet is too high."""
    axes = [np.linspace(*patch.parameter_domain(i), min_samples) for i in range(2)]
    if min_samples == 5:
        axes = [np.unique(np.r_[patch.knots[i][patch.degree[i]:-patch.degree[i]], axis])
                for i,axis in enumerate(axes)]
    # Include the diagonal and interior of both triangles, as well as edge midpoints.
    samples = ((.5, 0), (0, .5), (1, .5), (.5, 1), (.5, .5),
               (2/3, 1/3), (1/3, 2/3), (.25, .75), (.75, .25))
    while True:
        mesh = _patch_grid(patch, axes)
        shape = (len(axes[0]), len(axes[1]))
        grid = mesh.v.reshape(*shape, 3)
        p0, p1, p2, p3 = grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]
        error = np.zeros((shape[0]-1, shape[1]-1))
        axis_error = [error.copy(), error.copy()]
        for u, v in samples:
            us = axes[0][:-1] * (1-u) + axes[0][1:] * u
            vs = axes[1][:-1] * (1-v) + axes[1][1:] * v
            uv = np.stack(np.meshgrid(us, vs, indexing="ij"), axis=-1).reshape(-1, 2)
            observed = patch.evaluate(uv).reshape(*error.shape, 3)
            if v in (0, 1):
                distance = _segment_distance(observed, p0, p1) if v == 0 else _segment_distance(observed, p3, p2)
                np.maximum(axis_error[0], distance, out=axis_error[0])
            elif u in (0, 1):
                distance = _segment_distance(observed, p0, p3) if u == 0 else _segment_distance(observed, p1, p2)
                np.maximum(axis_error[1], distance, out=axis_error[1])
            else:
                distance = (_facet_distance(observed, p0, p1, p2) if u >= v
                            else _facet_distance(observed, p0, p2, p3))
            np.maximum(error, distance, out=error)
        peak = float(error.max())
        if peak <= tolerance:
            break
        # A mixed error can be large even when an edge sample fits. Bisect its cell in both axes.
        mixed = (error > tolerance) & (np.maximum(*axis_error) <= tolerance)
        updated = []
        for i in range(2):
            candidates = np.where(mixed, error, axis_error[i]).max(axis=1-i)
            failing = np.flatnonzero(candidates > tolerance)
            if len(failing):
                # Spend the remaining sample budget on the least accurate intervals first.
                capacity = max_axis_samples - len(axes[i])
                failing = failing[np.argsort(candidates[failing])[::-1][:capacity]]
            cuts = (axes[i][failing] + axes[i][failing+1]) * .5
            updated.append(np.sort(np.r_[axes[i], cuts]))
        if all(len(old) == len(new) for old, new in zip(axes, updated)):
            break
        axes = updated
    return mesh, axes, {"method": "adaptive_uv_grid", "requested_tolerance_scene_units": tolerance,
                        "max_sampled_chord_error_scene_units": peak, "sampled_tolerance_met": peak <= tolerance,
                        "axis_samples": list(shape), "triangles": mesh.n_faces}
