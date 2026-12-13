"""Sparse bundle adjustment for perspective views in a fixed scene frame."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def _rmse(errors):
    return float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))


def bundle_adjust(cameras, points, observations, *, refine_focal=None, refine_radial=None,
                  max_nfev=45):
    """Refine camera poses, supported intrinsics and shared scene points.

    Observations are working-image pixel coordinates in an N×V×2 array. Missing
    observations use two NaNs. The first pose and the first camera baseline
    fix the seven degrees of freedom of a scene similarity transform.
    """
    from .camera import Camera

    points = np.asarray(points, float)
    observations = np.asarray(observations, float)
    n_views = len(cameras)
    if n_views < 2 or any(cam.ortho for cam in cameras):
        raise ValueError("Bundle adjustment needs at least two perspective cameras")
    if (points.shape != (len(observations), 3) or observations.shape[1:] != (n_views, 2)
            or not np.isfinite(points).all() or len(points) < 8):
        raise ValueError("Bundle adjustment needs eight finite shared tracks")
    if not 1 <= max_nfev <= 200:
        raise ValueError("Bundle adjustment max_nfev must be between 1 and 200")
    visible = np.isfinite(observations).all(axis=2)
    if (not np.all(np.isfinite(observations) | np.isnan(observations))
            or np.any(np.isfinite(observations).any(axis=2) != visible)
            or np.any(visible.sum(axis=1) < 2) or np.any(visible.sum(axis=0) < 8)):
        raise ValueError("Each camera needs eight observations and each track two views")
    origin = cameras[0].eye
    eyes = np.stack([cam.eye - origin for cam in cameras])
    baseline = float(np.linalg.norm(eyes[1]))
    if baseline <= 1e-10:
        raise ValueError("Bundle adjustment needs a nonzero first camera baseline")
    eyes /= baseline
    normalized = (points - origin) / baseline
    spread = np.linalg.svd(normalized - normalized.mean(axis=0), compute_uv=False)
    if spread[-1] <= max(1e-7, 1e-3 * spread[0]):
        raise ValueError("Bundle adjustment needs spatially distributed non-coplanar tracks")
    direction = eyes[1]
    axis = np.eye(3)[np.argmin(np.abs(direction))]
    tangent = np.cross(direction, axis)
    tangent /= np.linalg.norm(tangent)
    tangent_basis = np.stack((tangent, np.cross(direction, tangent)), axis=1)
    focal_mask = np.zeros(n_views, bool) if refine_focal is None else np.asarray(refine_focal, bool)
    radial_mask = np.zeros(n_views, bool) if refine_radial is None else np.asarray(refine_radial, bool)
    if focal_mask.shape != (n_views,) or radial_mask.shape != (n_views,):
        raise ValueError("Provide one focal and radial flag per camera")
    lens = [np.zeros(5) if cam.dist is None else np.pad(cam.dist, (0, 5 - len(cam.dist)))
            for cam in cameras]
    rows = [np.flatnonzero(visible[:, i]) for i in range(n_views)]
    focal_mask = focal_mask & (n_views >= 3)
    radial_mask = radial_mask & (n_views >= 3)
    records, start, lower, upper, regularization = [], [], [], [], []
    for i, cam in enumerate(cameras):
        targets = observations[rows[i], i]
        rays = (targets - cam.K[:2, 2]) @ np.linalg.inv(cam.K[:2, :2]).T
        radius = np.linalg.norm(rays, axis=1)
        focal_mask[i] &= len(targets) >= 18 and np.ptp(rays, axis=0).max() >= .25
        radial_mask[i] &= len(targets) >= 28 and np.quantile(radius, .9) >= .30 and np.ptp(radius) >= .25
        head = len(start)
        pose_width = 0 if i == 0 else (5 if i == 1 else 6)
        position = 1.25 if i == 1 else max(.8, np.linalg.norm(eyes[i]))
        bounds = [0.6] * min(3, pose_width) + [position] * max(0, pose_width - 3)
        prior = [3.] * min(3, pose_width) + [.9 / position] * max(0, pose_width - 3)
        if focal_mask[i]:
            bounds.append(.56)
            prior.append(3.2)
        if radial_mask[i]:
            bounds.append(.26)
            prior.append(6.)
        start.extend([0.] * len(bounds))
        lower.extend(-np.asarray(bounds))
        upper.extend(bounds)
        regularization.extend(prior)
        records.append((slice(head, len(start)), pose_width, targets))
    point_offset = len(start)
    start.extend(normalized.ravel())
    lower.extend([-np.inf] * normalized.size)
    upper.extend([np.inf] * normalized.size)
    regularization = np.asarray(regularization)
    sparsity = lil_matrix((3 * visible.sum() + point_offset, len(start)), dtype=np.int8)
    offset = 0
    for (camera_columns, _, _), indices in zip(records, rows):
        count = len(indices)
        sparsity[offset:offset + 3 * count, camera_columns] = 1
        obs_rows = offset + 3 * np.arange(count)[:, None] + np.arange(3)
        position_columns = point_offset + 3 * indices[:, None] + np.arange(3)
        row_blocks = np.broadcast_to(obs_rows[:, :, None], (count, 3, 3))
        column_blocks = np.broadcast_to(position_columns[:, None, :], (count, 3, 3))
        sparsity[row_blocks.ravel(), column_blocks.ravel()] = 1
        offset += 3 * count
    for i in range(point_offset):
        sparsity[offset + i, i] = 1

    def parameters(values, i):
        camera = cameras[i]
        columns, pose_width, _ = records[i]
        delta = values[columns]
        matrix = camera.R
        eye = eyes[i]
        if pose_width:
            matrix = Rotation.from_rotvec(delta[:3]).as_matrix() @ matrix
            if i == 1:
                eye = direction + tangent_basis @ delta[3:5]
                eye = eye / np.linalg.norm(eye)
            else:
                eye = eye + delta[3:6]
        K = camera.K
        if focal_mask[i]:
            K = K.copy()
            K[:2, :2] *= np.exp(delta[pose_width])
        coeffs = lens[i]
        if radial_mask[i]:
            coeffs = coeffs.copy()
            coeffs[0] += delta[-1]
        return matrix, eye, K, coeffs

    def image_error(values, i):
        matrix, eye, K, coeffs = parameters(values, i)
        pts = values[point_offset:].reshape(-1, 3)[rows[i]]
        xyz = (pts - eye) @ matrix.T
        depth = xyz[:, 2]
        x, y = (xyz[:, :2] / np.maximum(depth[:, None], 1e-3)).T
        x, y = np.clip(x, -10., 10.), np.clip(y, -10., 10.)
        k1, k2, p1, p2, k3 = coeffs
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        xy = np.column_stack((x * radial + 2 * p1 * x * y + p2 * (r2 + 2*x*x),
                              y * radial + p1 * (r2 + 2*y*y) + 2 * p2 * x * y))
        return xy @ K[:2, :2].T + K[:2, 2] - records[i][2], depth

    def residual(values):
        blocks = []
        for i, camera in enumerate(cameras):
            error, depth = image_error(values, i)
            behind = np.maximum(0, .03 - depth) * max(camera.size)
            blocks.append(np.column_stack((error, behind)).ravel())
        return np.concatenate([*blocks, values[:point_offset] * regularization])

    start = np.asarray(start)
    initial = [image_error(start, i) for i in range(n_views)]
    if not all(np.isfinite(e).all() and (depth > 0).all() for e, depth in initial):
        raise ValueError("The initial shared tracks must be in front of their cameras")
    ray_pairs = []
    for i in range(n_views - 1):
        for j in range(i + 1, n_views):
            pair = visible[:, i] & visible[:, j]
            va, vb = normalized[pair] - eyes[i], normalized[pair] - eyes[j]
            norms = np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1)
            dots = np.sum(va * vb, axis=1) / np.maximum(norms, 1e-15)
            ray_pairs.append(np.degrees(np.arccos(np.clip(dots, -1, 1))))
    median_angle = float(np.median(np.concatenate(ray_pairs)))
    if median_angle < .7:
        raise ValueError("Bundle adjustment needs reliable parallax")
    solver = least_squares(residual, start, jac_sparsity=sparsity.tocsr(), loss="soft_l1",
                           f_scale=1.5, bounds=(lower, upper), x_scale="jac",
                           ftol=2e-6, max_nfev=max_nfev)
    candidate = [image_error(solver.x, i) for i in range(n_views)]
    before = _rmse(np.concatenate([e for e, _ in initial]))
    trial = _rmse(np.concatenate([e for e, _ in candidate]))
    per_before = [_rmse(e) for e, _ in initial]
    per_trial = [_rmse(e) for e, _ in candidate]
    # Keep the initialization if the fit collapses or trades an image's accuracy
    # for the larger image's gain. A tiny tolerance absorbs pixel sampling noise.
    accepted = bool(np.isfinite(trial) and trial < before - 1e-4
                    and all(np.min(depth) > .01 for _, depth in candidate)
                    and all(b <= a + max(.12, .10*a) for a, b in zip(per_before, per_trial)))
    refined = list(cameras)
    if accepted:
        for i, cam in enumerate(cameras):
            R, eye, K, coeffs = parameters(solver.x, i)
            world_eye = eye * baseline + origin
            dist = coeffs if radial_mask[i] else cam.dist
            refined[i] = Camera(K, R, -R @ world_eye, cam.size, name=cam.name, dist=dist)
    after = per_trial if accepted else per_before
    status = "improved" if accepted else "initial calibration retained"
    details = []
    for i, cam in enumerate(refined):
        details.append(dict(name=cam.name, observations=len(rows[i]), focal_px=np.diag(cam.K)[:2].tolist(),
                            radial_adjusted=bool(accepted and radial_mask[i]),
                            focal_adjusted=bool(accepted and focal_mask[i]),
                            pose_anchored=i == 0, reprojection_before_px=per_before[i],
                            reprojection_px=after[i]))
    report = dict(status=status, accepted=accepted, tracks=len(points), observations=int(visible.sum()),
                  median_parallax_deg=median_angle, initial_baseline=baseline,
                  reprojection_before_px=before, candidate_reprojection_px=trial,
                  reprojection_px=trial if accepted else before, evaluations=solver.nfev, views=details)
    if accepted:
        points = solver.x[point_offset:].reshape(-1, 3) * baseline + origin
    return refined, points, report


def shared_tracks(cameras, pairs, max_tracks=360):
    """Join point matches on a common anchor image and initialize 3D points by parallax."""
    from scipy.spatial import cKDTree

    from .multiview import triangulate

    if not 16 <= max_tracks <= 1500:
        raise ValueError("Bundle adjustment max_tracks must be between 16 and 1500")
    n_views = len(cameras)
    points = np.empty((0, 3))
    tracks = np.empty((0, n_views, 2))
    parallax = np.empty(0)
    for i, (a, b) in enumerate(pairs, 1):
        if not len(a):
            continue
        xyz, errors, angles, valid = triangulate(a, b, cameras[0], cameras[i])
        use = valid & (errors < 4.) & (angles >= .7)
        a, b, xyz, angles, errors = a[use], b[use], xyz[use], angles[use], errors[use]
        new = np.arange(len(a))
        if len(tracks) and len(a):
            distance, nearest = cKDTree(tracks[:, 0]).query(a)
            ranked = np.argsort(distance + .01 * errors, kind="stable")
            close = ranked[distance[ranked] <= .8]
            _, first = np.unique(nearest[close], return_index=True)
            selected = close[first]
            match = nearest[selected]
            tracks[match, i] = b[selected]
            better = angles[selected] > parallax[match]
            points[match[better]] = xyz[selected[better]]
            parallax[match[better]] = angles[selected[better]]
            new = np.flatnonzero(distance > .8)
        extra = np.full((len(new), n_views, 2), np.nan)
        extra[:, 0], extra[:, i] = a[new], b[new]
        points = np.concatenate((points, xyz[new]))
        tracks = np.concatenate((tracks, extra))
        parallax = np.concatenate((parallax, angles[new]))
    if not len(points):
        return points, tracks

    for i, cam in enumerate(cameras):
        uv, depth = cam.project(points)
        error = np.linalg.norm(uv - tracks[:, i], axis=1)
        tracks[(depth <= 0) | (error > 7.), i] = np.nan
    visible = np.isfinite(tracks).all(axis=2)
    good = visible.sum(axis=1) >= 2
    points, tracks, visible = points[good], tracks[good], visible[good]
    if len(points) > max_tracks:
        # Keep observations from each view before filling the remaining budget.
        # Sampling along the match order keeps coverage across the source image.
        keep = np.zeros(len(points), bool)
        quota = max_tracks // n_views
        for support in visible.T:
            available = np.flatnonzero(support)
            sample = np.linspace(0, len(available) - 1, min(len(available), quota), dtype=int)
            keep[available[sample]] = True
        remaining = max_tracks - np.count_nonzero(keep)
        extras = np.flatnonzero(~keep)
        sample = np.linspace(0, len(extras) - 1, min(len(extras), remaining), dtype=int)
        keep[extras[sample]] = True
        points, tracks = points[keep], tracks[keep]
    return points, tracks
