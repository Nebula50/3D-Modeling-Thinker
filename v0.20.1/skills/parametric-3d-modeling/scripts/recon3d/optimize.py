"""Coarse-to-fine local inverse rendering with analytic coverage and projection gradients."""

from dataclasses import dataclass, field
import time

import numpy as np
from scipy import ndimage as ndi, sparse
from scipy.optimize import least_squares, minimize
from scipy.sparse.linalg import lsqr

from .mesh import ESTIMATED, PRESERVED, RECONSTRUCTED
from .render import rasterize
from .soft_render import outline_observations

# Line-search step fractions. Full steps often fold a few triangles on real models;
# the 0.16.3 list (1, .45, .2) rejected every candidate on a BMW run, so fine steps are needed.
LINE_SEARCH_SHRINKS = (1., .45, .2, .1, .05, .02, .01)


@dataclass
class SurfaceLandmarks:
    """Photo observations attached to a triangle of the input mesh."""
    faces: np.ndarray
    bary: np.ndarray
    pixels: np.ndarray
    weights: np.ndarray

    def validate(self, mesh):
        n = len(self.faces)
        if (self.faces.shape != (n,) or not np.issubdtype(self.faces.dtype, np.integer)
                or np.any((self.faces < 0) | (self.faces >= mesh.n_faces))
                or self.bary.shape != (n, 3) or self.pixels.shape != (n, 2)
                or self.weights.shape != (n,) or not np.isfinite(self.bary).all()
                or not np.isfinite(self.pixels).all() or not np.isfinite(self.weights).all()
                or np.any(self.bary < 0) or not np.allclose(self.bary.sum(axis=1), 1)
                or np.any((self.weights <= 0) | (self.weights > 1))):
            raise ValueError("Surface landmarks require valid face indices, barycentric triples and weights in (0, 1]")

    def positions(self, mesh):
        indices = mesh.f[self.faces]
        return indices, np.einsum("ni,nij->nj", self.bary, mesh.v[indices])


@dataclass
class PhotoTracks:
    source: int
    target: int
    pixels_a: np.ndarray
    pixels_b: np.ndarray

    def reprojection(self, a, b, depth_tolerance):
        x, y = np.floor(self.pixels_a).astype(int).T
        height, width = a.shape
        candidates = ((x >= 0) & (x < width) & (y >= 0) & (y < height))
        indices = np.flatnonzero(candidates)
        indices = indices[a.mask[y[indices], x[indices]]]
        u, v = self.pixels_a[indices].T
        points = a.camera.unproject(u, v, a.depth[y[indices], x[indices]])
        projected, depth = b.camera.project(points)
        height, width = b.shape
        visible = (np.isfinite(projected).all(axis=1) & (depth > 0)
                   & (projected[:, 0] >= 0) & (projected[:, 0] < width)
                   & (projected[:, 1] >= 0) & (projected[:, 1] < height))
        take = np.flatnonzero(visible)
        x, y = projected[take].astype(int).T
        take = take[b.mask[y, x] & (np.abs(b.depth[y, x] - depth[take]) <= depth_tolerance)]
        error = projected[take] - self.pixels_b[indices[take]]
        metric = float(np.sqrt(np.mean(np.sum(error**2, axis=1)))) if len(error) else None
        return dict(source=self.source, target=self.target, supported_tracks=len(take),
                    reference_tracks=len(self.pixels_a), reprojection_rmse_px=metric)


@dataclass
class View:
    camera: object
    mask: np.ndarray
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    confidence: np.ndarray | None = None
    parts: dict = field(default_factory=dict)
    calibration_error_px: float | None = None
    surface_landmarks: SurfaceLandmarks | None = None
    intrinsics: str = "assumed 55° horizontal field"

    def scaled(self, ratio):
        old_h, old_w = self.mask.shape
        w, h = max(8, round(old_w * ratio)), max(8, round(old_h * ratio))
        if (h, w) == (old_h, old_w):
            return self
        y = np.minimum(((np.arange(h) + .5) * old_h / h).astype(int), old_h - 1)
        x = np.minimum(((np.arange(w) + .5) * old_w / w).astype(int), old_w - 1)
        def resample(data):
            return None if data is None else data[y[:, None], x]
        landmarks = self.surface_landmarks
        if landmarks is not None:
            landmarks = SurfaceLandmarks(landmarks.faces, landmarks.bary,
                                         landmarks.pixels * [w / old_w, h / old_h], landmarks.weights)
        return View(self.camera.scaled((w, h)), resample(self.mask), resample(self.rgb),
                    resample(self.depth), resample(self.confidence),
                    {k: resample(v) for k, v in self.parts.items()}, self.calibration_error_px, landmarks)


def _boundary(mask):
    return mask & ~ndi.binary_erosion(mask)


def _iou(reference, predicted):
    union = np.count_nonzero(reference | predicted)
    return np.count_nonzero(reference & predicted) / union if union else 1.0


def _chamfer(a, b):
    ba, bb = _boundary(a), _boundary(b)
    if not ba.any() or not bb.any():
        return 0. if np.array_equal(a, b) else float(np.hypot(*a.shape))
    da = ndi.distance_transform_edt(~ba)
    db = ndi.distance_transform_edt(~bb)
    return float(np.sqrt((np.mean(db[ba]**2) + np.mean(da[bb]**2)) / 2))


def _part_mask(mesh, buffers, part):
    if not mesh.n_faces:
        return np.zeros(buffers.shape, bool)
    return buffers.mask & (mesh.face_part[np.maximum(buffers.face_id, 0)] == part)


def evaluate(mesh, views, maps=False, photo_tracks=()):
    """Report errors per photo and part. Depth is in calibrated scene units."""
    metrics = []
    cost = []
    buffers = {}
    needed = {index for pair in photo_tracks for index in (pair.source, pair.target)}
    extent = np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])
    if maps:
        face_seen = np.zeros(mesh.n_faces, np.int32)
        face_error = np.zeros(mesh.n_faces)
        face_weight = np.zeros(mesh.n_faces)
        face_reliability = np.zeros(mesh.n_faces)
        directions = np.zeros((mesh.n_faces, 3))
        depth_squared = np.zeros(mesh.n_faces)
        depth_weight = np.zeros(mesh.n_faces)
        depth_maps = []
        centers = mesh.v[mesh.f].mean(axis=1)
        maps_out = []
    for index, view in enumerate(views):
        if view.mask.shape != view.camera.size[::-1] or not np.any(view.mask):
            raise ValueError("Each camera requires a matching nonempty reference mask")
        rendered = rasterize(mesh, view.camera)
        if index in needed:
            buffers[index] = rendered
        actual, expected = rendered.mask, view.mask
        edge_error = _chamfer(expected, actual)
        overlap = _iou(expected, actual)
        size = np.hypot(*actual.shape)
        item_cost = 1 - overlap + edge_error / max(size, 1)
        parts = {}
        for part, mask in view.parts.items():
            output = _part_mask(mesh, rendered, part)
            iou, error = _iou(mask, output), _chamfer(mask, output)
            parts[str(part)] = {"iou": iou, "boundary_rmse_px": error}
        if parts:
            item_cost += .65 * np.mean([1 - p["iou"] + p["boundary_rmse_px"] / size
                                        for p in parts.values()])
        depth_error = None
        count = 0
        depth_map = None
        if view.depth is not None:
            common = actual & expected & np.isfinite(view.depth) & (view.depth > 0)
            count = int(common.sum())
            if maps:
                depth_map = np.full(actual.shape, np.nan)
            if count:
                diff = rendered.depth[common] - view.depth[common]
                w = np.ones(len(diff)) if view.confidence is None else view.confidence[common]
                if maps:
                    depth_map[common] = diff
                    observed = rendered.face_id[common]
                    depth_squared += np.bincount(observed, weights=w * diff**2, minlength=mesh.n_faces)
                    depth_weight += np.bincount(observed, weights=w, minlength=mesh.n_faces)
                if w.sum() > 0:
                    depth_error = float(np.sqrt(np.average(diff**2, weights=w)))
                    item_cost += .45 * depth_error / max(extent, 1e-12)
        surface_error, landmark_count = None, 0
        landmarks = view.surface_landmarks
        if landmarks is not None:
            _, xyz = landmarks.positions(mesh)
            uv, z = view.camera.project(xyz)
            valid = (z > 0) & np.isfinite(uv).all(axis=1)
            offset = np.full(len(z), size)
            offset[valid] = np.linalg.norm(uv[valid] - landmarks.pixels[valid], axis=1)
            landmark_count = int(valid.sum())
            surface_error = float(np.sqrt(np.average(offset**2, weights=landmarks.weights)))
            item_cost += 1.4 * surface_error / max(size, 1)
        cost.append(item_cost)
        metrics.append({"camera": view.camera.name, "silhouette_iou": overlap,
                        "silhouette_error": 1 - overlap, "boundary_rmse_px": edge_error,
                        "calibration_reprojection_rmse_px": view.calibration_error_px,
                        "landmark_reprojection_rmse_px": view.calibration_error_px,
                        "surface_reprojection_rmse_px": surface_error,
                        "surface_landmarks_in_front": landmark_count,
                        "depth_rmse_scene_units": depth_error, "depth_overlap_pixels": count,
                        "part_errors": parts, "near_plane_dropped": rendered.n_dropped})
        if maps:
            depth_maps.append(depth_map)
            ids = rendered.face_id[actual]
            over = actual & ~expected
            missing = expected & ~actual
            errors = ndi.distance_transform_edt(~expected)
            mapped_error = errors.copy()
            part_bad = np.zeros(actual.shape, bool)
            for part, mask in view.parts.items():
                predicted = _part_mask(mesh, rendered, part)
                wrong = predicted & ~mask
                part_bad |= wrong | (mask & ~predicted)
                if mask.any():
                    local = ndi.distance_transform_edt(~mask)
                    mapped_error[wrong] = np.maximum(mapped_error[wrong], local[wrong])
            rgb = np.zeros((*actual.shape, 3), np.uint8) + 32
            rgb[actual & expected] = [66, 122, 91]
            rgb[part_bad] = [230, 171, 53]
            rgb[over] = [232, 78, 70]
            rgb[missing] = [74, 140, 235]
            maps_out.append(rgb)
            visible = np.unique(ids)
            face_seen[visible] += 1
            if view.camera.ortho:
                directions[visible] -= view.camera.R[2]
            else:
                vector = view.camera.eye - centers[visible]
                directions[visible] += vector / np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), 1e-12)
            face_error += np.bincount(ids, weights=mapped_error[actual], minlength=mesh.n_faces)
            face_weight += np.bincount(ids, minlength=mesh.n_faces)
            if view.confidence is not None:
                face_reliability += np.bincount(ids, weights=view.confidence[actual],
                                                minlength=mesh.n_faces)
            else:
                face_reliability += np.bincount(ids, weights=expected[actual], minlength=mesh.n_faces)
    result = {"objective": float(np.mean(cost)), "views": metrics,
              "photo_track_reprojection": [pair.reprojection(buffers[pair.source], buffers[pair.target],
                                                             max(extent * .04, 1e-9))
                                          for pair in photo_tracks]}
    if maps:
        total = np.sum(directions**2, axis=1)
        pair_cos = np.divide(total - face_seen, face_seen * (face_seen - 1),
                             out=np.ones_like(total), where=face_seen > 1)
        angle = np.degrees(np.arccos(np.clip(pair_cos, -1, 1)))
        visibility = np.where(face_seen > 0, .35 + .65 * np.clip(angle / 45, 0, 1), 0)
        mean_error = np.divide(face_error, face_weight, out=np.zeros_like(face_error),
                               where=face_weight > 0)
        reliability = np.divide(face_reliability, face_weight, out=np.zeros_like(face_reliability),
                                where=face_weight > 0)
        face_depth = np.divide(depth_squared, depth_weight, out=np.full_like(depth_weight, np.nan),
                               where=depth_weight > 0)
        result["face_maps"] = dict(visible_views=face_seen, view_diversity_deg=angle,
                                   depth_rmse_scene_units=np.sqrt(face_depth),
                                   mean_outside_error_px=mean_error,
                                   confidence=visibility * reliability * np.exp(-mean_error / 4))
        result["error_images"] = maps_out
        result["depth_maps"] = depth_maps
    return result


def _nearest(boundary, y, x):
    if not np.any(boundary):
        return None
    coordinates = ndi.distance_transform_edt(~boundary, return_distances=False, return_indices=True)
    return coordinates[:, y, x]


def _projection_jacobian(camera, xyz):
    cam = camera.to_cam(xyz)
    if camera.ortho:
        return np.broadcast_to(np.vstack((camera.K[:2, :2] @ camera.R[:2], camera.R[2])),
                               (len(xyz), 3, 3)).copy()
    z = cam[:, 2]
    bx = (camera.R[0] - (cam[:, 0] / z)[:, None] * camera.R[2]) / z[:, None]
    by = (camera.R[1] - (cam[:, 1] / z)[:, None] * camera.R[2]) / z[:, None]
    return np.concatenate((camera.K[:2, :2] @ np.stack((bx, by), axis=1),
                           np.broadcast_to(camera.R[2], (len(xyz), 1, 3))), axis=1)


def _observations(mesh, view, limit, soft_sigma):
    render = rasterize(mesh, view.camera)
    samples = []
    for target, candidate in [(view.mask, render.mask)] + [
            (mask, _part_mask(mesh, render, part)) for part, mask in view.parts.items()]:
        boundary = _boundary(candidate)
        target_boundary = _boundary(target)
        if not boundary.any() or not target_boundary.any():
            continue
        y, x = np.nonzero(boundary)
        step = max(1, int(np.ceil(len(x) / limit)))
        y, x = y[::step], x[::step]
        ty, tx = _nearest(target_boundary, y, x)
        samples.append((y, x, np.column_stack((tx - x, ty - y)), np.ones(len(x)), 2))
        ty, tx = np.nonzero(target_boundary)
        step = max(1, int(np.ceil(len(tx) / limit)))
        ty, tx = ty[::step], tx[::step]
        y, x = _nearest(boundary, ty, tx)
        samples.append((y, x, np.column_stack((tx - x, ty - y)), np.full(len(x), .55), 2))
    if view.depth is not None:
        good = render.mask & view.mask & np.isfinite(view.depth) & (view.depth > 0)
        y, x = np.nonzero(good)
        step = max(1, int(np.ceil(len(x) / limit)))
        y, x = y[::step], x[::step]
        w = np.ones(len(x)) if view.confidence is None else view.confidence[y, x]
        delta = (view.depth[y, x] - render.depth[y, x])[:, None]
        samples.append((y, x, delta, w, 1))
    for y, x, error, weights, dim in samples:
        ids = render.face_id[y, x]
        vertices = mesh.f[ids]
        bary = render.bary[y, x]
        xyz = np.einsum("ni,nij->nj", bary, mesh.v[vertices])
        jacobian = _projection_jacobian(view.camera, xyz)
        if dim == 2:
            jacobian = jacobian[:, :2]
        else:
            cam_z = render.depth[y, x]
            scale = np.full(len(x), view.camera.K[0, 0])
            if not view.camera.ortho:
                scale /= cam_z
            jacobian = jacobian[:, 2:3] * scale[:, None, None]
            error *= scale[:, None]
        robust = 1 / np.maximum(1, np.linalg.norm(error, axis=1) / 8)
        gain = np.sqrt(np.maximum(weights, 0) * robust)
        values = jacobian[:, :, None, :] * bary[:, None, :, None]
        yield vertices, values * gain[:, None, None, None], error * gain[:, None]

    if view.surface_landmarks is not None:
        landmarks = view.surface_landmarks
        indices, xyz = landmarks.positions(mesh)
        pixels, z = view.camera.project(xyz)
        valid = (z > 0) & np.isfinite(pixels).all(axis=1)
        error = landmarks.pixels[valid] - pixels[valid]
        jacobian = _projection_jacobian(view.camera, xyz[valid])[:, :2]
        gain = np.sqrt(3.0 * landmarks.weights[valid]
                       / np.maximum(1, np.linalg.norm(error, axis=1) / 8))
        values = jacobian[:, :, None, :] * landmarks.bary[valid, None, :, None]
        yield indices[valid], values * gain[:, None, None, None], error * gain[:, None]
    if soft_sigma > 0:
        obs = outline_observations(mesh, render, view.mask, limit, soft_sigma)
        if obs is not None:
            indices, grad2d, residual = obs
            projection = _projection_jacobian(view.camera, mesh.v[indices].reshape(-1, 3))[:, :2]
            projection = projection.reshape(len(indices), 2, 2, 3)
            jac = np.einsum("nei,neij->nej", grad2d, projection)
            gain = np.sqrt(1.2) * soft_sigma
            yield indices, jac[:, None] * gain, residual[:, None] * gain


def _delta(mesh, views, allowed, sparse_edges, limit, soft_sigma):
    blocks, rhs = [], []
    n = mesh.n_vertices
    for view in views:
        for index, values, error in _observations(mesh, view, limit, soft_sigma):
            count, dimensions = error.shape
            cols = np.broadcast_to((index[:, None, :, None] * 3 + np.arange(3)), values.shape)
            rows = np.broadcast_to(np.arange(count * dimensions).reshape(count, dimensions, 1, 1),
                                   values.shape)
            blocks.append(sparse.coo_matrix((values.ravel(), (rows.ravel(), cols.ravel())),
                                             shape=(count * dimensions, 3 * n)).tocsr())
            rhs.append(error.ravel())
    if not blocks:
        return np.zeros_like(mesh.v)
    A = sparse.vstack(blocks, format="csr")
    A.eliminate_zeros()
    visible = np.asarray(A.getnnz(axis=0)).reshape(-1, 3).sum(axis=1) > 0
    visible[sparse_edges[visible[sparse_edges].any(axis=1)].ravel()] = True
    active = np.flatnonzero(visible & allowed)
    step = np.zeros_like(mesh.v)
    if not len(active):
        return step
    vertex_mark = np.zeros(n, bool)
    vertex_mark[active] = True
    edges = sparse_edges[vertex_mark[sparse_edges].any(axis=1)]
    a, b = edges.T
    row = np.arange(len(a))
    structure = sparse.coo_matrix((np.r_[np.ones(len(a)), -np.ones(len(b))],
                                   (np.r_[row, row], np.r_[a, b])), shape=(len(a), n)).tocsr()
    columns = (3 * active[:, None] + np.arange(3)).ravel()
    A = A[:, columns]
    strength = max(.01, np.sqrt(np.mean(A.data**2)) * .20) if A.nnz else 1.
    regularize = sparse.kron(structure[:, active], sparse.eye(3), format="csr") * strength
    system = sparse.vstack((A, regularize), format="csr")
    update = lsqr(system, np.concatenate((*rhs, np.zeros(regularize.shape[0]))),
                  damp=strength * .22, atol=1e-4, btol=1e-4, iter_lim=65)[0]
    step[active] = update.reshape(-1, 3)
    return step


def detect_editable_vertices(mesh, views, tolerance_px=2.0, depth_tolerances=None):
    """Select vertices from photos that show a localized silhouette, part, or depth mismatch."""
    if not np.isfinite(tolerance_px) or tolerance_px <= 0:
        raise ValueError("Automatic local selection needs a positive pixel tolerance")
    flagged = np.zeros(mesh.n_faces, bool)
    extent = np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])
    if depth_tolerances is None:
        depth_tolerances = [extent * .014] * len(views)
    if len(depth_tolerances) != len(views):
        raise ValueError("A depth tolerance is required for each view")
    for view, depth_tolerance in zip(views, depth_tolerances):
        render = rasterize(mesh, view.camera)
        candidates = [(view.mask, render.mask)]
        candidates.extend((mask, _part_mask(mesh, render, part)) for part, mask in view.parts.items())
        for target, predicted in candidates:
            a, b = _boundary(target), _boundary(predicted)
            if not a.any() or not b.any():
                continue
            error = ndi.distance_transform_edt(~a)
            ids = render.face_id[b & (error > tolerance_px)]
            flagged[ids] = True
            y, x = np.nonzero(a)
            near = _nearest(b, y, x)
            gap = np.hypot(y - near[0], x - near[1])
            selected = (gap > tolerance_px) & (gap < .20 * np.hypot(*a.shape))
            flagged[render.face_id[near[0, selected], near[1, selected]]] = True
        if view.surface_landmarks is not None:
            anchors = view.surface_landmarks
            anchors.validate(mesh)
            _, xyz = anchors.positions(mesh)
            uv, z = view.camera.project(xyz)
            error = np.linalg.norm(uv - anchors.pixels, axis=1)
            flagged[anchors.faces[(z > 0) & (error > tolerance_px) & (anchors.weights > .4)]] = True
        if view.depth is not None:
            compare = (render.mask & view.mask & np.isfinite(view.depth) & (view.depth > 0))
            if view.confidence is not None:
                compare &= view.confidence > .55
            bad = compare & (np.abs(view.depth - render.depth) > depth_tolerance)
            ids = render.face_id[compare]
            samples = np.bincount(ids, minlength=mesh.n_faces)
            errors = np.bincount(render.face_id[bad], minlength=mesh.n_faces)
            flagged |= (errors >= 3) & (errors >= .55 * samples)
    if not flagged.any():
        # A global mismatch (every outline sits in the wrong place) can leave no isolated band.
        # Then every face on a rendered silhouette boundary is editable, so the outline can move.
        for view in views:
            render = rasterize(mesh, view.camera)
            flagged[render.face_id[_boundary(render.mask)]] = True
    # Silhouette-edge faces are seen edge-on, so the rasterised outline often belongs to the
    # neighbouring band. Grow the selection by one ring of faces sharing a flagged vertex, then
    # return every vertex of the grown region. Locked vertices outside it never move.
    flagged_vertices = np.zeros(mesh.n_vertices, bool)
    flagged_vertices[mesh.f[flagged].ravel()] = True
    grown = flagged_vertices[mesh.f].any(axis=1)
    return np.unique(mesh.f[grown])


def refine(mesh, views, iterations=8, editable_parts=None, editable_vertices=None,
           max_samples=800, time_budget=90, soft_silhouette=True, photo_tracks=(),
           min_objective_improvement=1e-7):
    """Keep the best full-resolution state and leave locked vertices untouched."""
    if not 0 <= iterations <= 100 or not 1 <= time_budget <= 3600 or max_samples < 10:
        raise ValueError("Invalid iteration, time or sample budget")
    if not np.isfinite(min_objective_improvement) or min_objective_improvement <= 0:
        raise ValueError("Minimum objective improvement must be positive and finite")
    if not views or not mesh.n_faces:
        raise ValueError("Need photos and a nonempty mesh for refinement")
    locks = np.zeros(mesh.n_vertices, bool)
    if editable_vertices is not None:
        selected = np.asarray(editable_vertices, int)
        if np.any((selected < 0) | (selected >= mesh.n_vertices)):
            raise ValueError("Editable vertex index is outside the mesh")
        locks[:] = True
        locks[selected] = False
    if editable_parts is not None:
        locked_faces = ~np.isin(mesh.face_part, list(editable_parts))
        locks[mesh.f[locked_faces].ravel()] = True
    for view in views:
        if view.surface_landmarks is not None:
            view.surface_landmarks.validate(mesh)
    start = time.monotonic()
    best = mesh.copy()

    def geometry_change(model):
        distance = np.linalg.norm(model.v - mesh.v, axis=1)
        moved = distance > 0
        return {"changed_vertices": int(moved.sum()),
                "vertex_displacement_rmse_scene_units": float(np.sqrt(np.mean(distance**2))),
                "edited_vertex_displacement_rmse_scene_units": float(np.sqrt(np.mean(distance[moved]**2)))
                if moved.any() else 0.,
                "max_vertex_displacement_scene_units": float(distance.max(initial=0)),
                "locked_vertices": int(locks.sum())}

    metrics = evaluate(best, views, photo_tracks=photo_tracks)
    quality, change = best.quality(), geometry_change(best)
    elapsed = time.monotonic() - start
    log = [dict(iteration=0, accepted=True, elapsed_s=elapsed, iteration_s=elapsed,
                mesh_quality=quality, geometric_change=change, **metrics)]
    if not locks.all() and iterations:
        original_edges = mesh.edges()[0]
        phases = [[v.scaled(.55) for v in views], views]
        extent = np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])
        for step in range(1, iterations + 1):
            step_start = time.monotonic()
            if step_start - start >= time_budget:
                break
            phase = 0 if step <= iterations // 2 else 1
            sigma = (1.25, .75)[phase] if soft_silhouette else 0.
            delta = _delta(best, phases[phase], ~locks, original_edges, max_samples, sigma)
            length = np.linalg.norm(delta, axis=1)
            delta *= np.minimum(1, .035 * extent / np.maximum(length, 1e-20))[:, None]
            best_vectors = best.face_vectors()
            old_length = np.linalg.norm(best_vectors, axis=1)
            accepted = False
            evaluated = 0
            protected = 0
            for shrink in LINE_SEARCH_SHRINKS:
                if time.monotonic() - start >= time_budget or not np.any(delta):
                    break
                # Local protection: vertices of triangles that would fold stay in place, and the
                # rest of the step is kept. A few degenerate triangles no longer block all changes.
                frozen = np.zeros(mesh.n_vertices, bool)
                candidate = None
                for _ in range(3):
                    trial = shrink * delta
                    trial[frozen] = 0.
                    candidate = best.copy()
                    candidate.set_vertices(best.v + trial)
                    new_vectors = candidate.face_vectors()
                    flipped = (new_vectors * best_vectors).sum(axis=1) <= old_length**2 * .07
                    bad = flipped & (old_length > 1e-15)
                    if not bad.any():
                        break
                    frozen[best.f[bad].ravel()] = True
                    candidate = None
                if candidate is None:
                    continue
                candidate_metrics = evaluate(candidate, views, photo_tracks=photo_tracks)
                evaluated += 1
                if metrics["objective"] - candidate_metrics["objective"] > min_objective_improvement:
                    best, metrics, accepted = candidate, candidate_metrics, True
                    protected = int(frozen.sum())
                    break
            quality, change = best.quality(), geometry_change(best)
            finish = time.monotonic()
            log.append(dict(iteration=step, resolution_ratio=(.55, 1.)[phase], accepted=accepted,
                            evaluated_candidates=evaluated, protected_vertices=protected, elapsed_s=finish - start,
                            iteration_s=finish - step_start, mesh_quality=quality,
                            geometric_change=change, soft_coverage_sigma_px=sigma, **metrics))
            if not accepted and phase == 1:
                break
    moved = np.any(best.v != mesh.v, axis=1)
    changed = moved[mesh.f].any(axis=1)
    was_preserved = np.isin(best.face_prov, [PRESERVED, RECONSTRUCTED])
    evidence = evaluate(best, views, maps=True, photo_tracks=photo_tracks)
    evidence["geometric_change"] = geometry_change(best)
    best.face_prov[changed & (best.face_prov != PRESERVED)] = ESTIMATED
    best.face_prov[changed & was_preserved & (evidence["face_maps"]["visible_views"] > 0)] = RECONSTRUCTED
    best.face_prov[changed & (evidence["face_maps"]["visible_views"] == 0)] = ESTIMATED
    return best, log, evidence


def global_fit(mesh, views, time_budget=20.0, max_evaluations=400, min_improvement=1e-6):
    """Fit a per-axis scale and a translation of the whole mesh to the photo evidence.

    Six parameters (scale along x, y, z about the bounding-box centre; translation in units
    of the bounding-box diagonal) are fitted by Nelder-Mead on the objective of evaluate().
    Local refinement alone stalls in such a basin: a model 13 % too wide in one axis stays
    about 4-11 % too wide when only rim vertices may move. The fit is kept only if it lowers
    the objective; otherwise the input geometry is returned unchanged.
    """
    if not views or not mesh.n_faces:
        raise ValueError("Need photos and a nonempty mesh for the global fit")
    if not 0 < time_budget <= 3600 or max_evaluations < 10:
        raise ValueError("Invalid global fit budget")
    diagonal = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("Global fit needs a mesh with positive extent")
    centre = (mesh.bounds[0] + mesh.bounds[1]) / 2
    start = time.monotonic()

    def place(p):
        candidate = mesh.copy()
        candidate.set_vertices((mesh.v - centre) * p[:3] + centre + p[3:] * diagonal)
        return candidate

    x0 = np.r_[1., 1., 1., 0., 0., 0.]
    baseline = evaluate(mesh, views)["objective"]
    lower, upper = np.r_[[.5]*3, [-.5]*3], np.r_[[2.]*3, [.5]*3]
    deadline = start + time_budget
    best, cost, calls = x0, baseline, 1

    class StopFit(Exception):
        pass

    def objective(p):
        nonlocal best, cost, calls
        if calls >= max_evaluations or time.monotonic() >= deadline or cost <= min_improvement:
            raise StopFit
        value = evaluate(place(p), views)["objective"]
        calls += 1
        if value < cost:
            best, cost = p.copy(), value
        return value

    # Initialize from projected extrema. Exclude cropped borders from the constraints.
    # This proposal never replaces the full raster-based acceptance test.
    obs = []
    for view in views:
        y, x = np.nonzero(view.mask)
        if len(x):
            rect = np.array([x.min(), y.min(), x.max()+1, y.max()+1])
            inside = np.r_[rect[:2] > 0, rect[2:] < view.mask.shape[::-1]]
            if inside.any():
                obs.append((view.camera, rect, inside))
    sample = mesh.v
    if len(sample) > 6000:
        sample = sample[np.r_[np.linspace(0, len(sample)-1, 6000, dtype=int),
                              sample.argmin(axis=0), sample.argmax(axis=0)]]

    def residual(p):
        if time.monotonic() >= deadline:
            raise StopFit
        v = (sample - centre) * p[:3] + centre + p[3:] * diagonal
        rows = [2 * (p - x0)]
        for cam, rect, inside in obs:
            uv, z = cam.project(v)
            if np.any(z <= 0) or not np.isfinite(uv).all():
                rows.append(np.full(inside.sum(), 1e4))
            else:
                rows.append((np.r_[uv.min(axis=0), uv.max(axis=0)] - rect)[inside])
        return np.concatenate(rows)

    try:
        if obs and baseline > min_improvement:
            guess = least_squares(residual, x0, bounds=(lower, upper), loss="soft_l1",
                                  f_scale=3, max_nfev=35)
            objective(guess.x)
        step = np.r_[[.05]*3, [.01]*3] * (.2 if cost < baseline else 1.)
        step[best + step > upper] *= -1
        simplex = np.vstack([best, best + np.diag(step)])
        minimize(objective, best, method="Nelder-Mead", bounds=list(zip(lower, upper)),
                 options=dict(initial_simplex=simplex, maxfev=max_evaluations, xatol=1e-4, fatol=1e-8))
    except StopFit:
        pass
    accepted = bool(baseline - cost > min_improvement)
    if not accepted:
        best, cost = x0, baseline
    fitted = place(best) if accepted else mesh.copy()
    if accepted:
        fitted.face_prov[fitted.face_prov != PRESERVED] = ESTIMATED
    entry = dict(step="global_fit", accepted=accepted,
                 scale=[round(float(s), 5) for s in best[:3]],
                 translation_scene_units=[round(float(t * diagonal), 4) for t in best[3:]],
                 objective_before=float(baseline),
                 objective_after=float(cost),
                 evaluations=calls, elapsed_s=time.monotonic() - start)
    return fitted, entry

