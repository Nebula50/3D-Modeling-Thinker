"""Calibrated two-view pose, triangulation, and CPU stereo for rectified pairs."""

from itertools import combinations

import numpy as np
from scipy import ndimage as ndi

from .camera import Camera, _normalize


def _homogeneous(points):
    return np.column_stack((points, np.ones(len(points))))


def _projection(camera):
    if camera.ortho or camera.dist is not None:
        raise ValueError("Triangulation requires rectified perspective cameras")
    return camera.K @ np.column_stack((camera.R, camera.t))


def triangulate(a, b, pa, pb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 2 or a.shape[1] != 2 or b.shape != a.shape:
        raise ValueError("Expected equal N×2 arrays of matched pixels")
    A, B = _projection(pa), _projection(pb)
    rows = np.stack((a[:, 0, None] * A[2] - A[0], a[:, 1, None] * A[2] - A[1],
                     b[:, 0, None] * B[2] - B[0], b[:, 1, None] * B[2] - B[1]), axis=1)
    null = np.linalg.svd(rows, full_matrices=False)[2][:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = null[:, :3] / null[:, 3:4]
        ua, za = pa.project(xyz)
        ub, zb = pb.project(xyz)
        error = np.sqrt(((ua - a)**2 + (ub - b)**2).sum(axis=1) / 2)
        va, vb = xyz - pa.eye, xyz - pb.eye
        cos = (va * vb).sum(axis=1) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1))
        angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(error) & (za > 0) & (zb > 0)
    return xyz, error, angle, valid


def _essential(a, b):
    na, ta = _normalize(a[:, :2])
    nb, tb = _normalize(b[:, :2])
    design = (_homogeneous(nb)[:, :, None] * _homogeneous(na)[:, None, :]).reshape(-1, 9)
    _, singular, vh = np.linalg.svd(design, full_matrices=len(design) == 8)
    if np.count_nonzero(singular > singular[0] * 1e-10) < 8:
        raise ValueError("Degenerate image correspondences")
    raw = tb.T @ vh[-1].reshape(3, 3) @ ta
    u, s, v = np.linalg.svd(raw)
    return u @ np.diag([s[:2].mean()] * 2 + [0.]) @ v


def two_view_pose(a, b, ka, kb, size_a, size_b, threshold_px=2.0, trials=1600, baseline=None):
    """Estimate pose with a calibrated eight-point RANSAC and a cheirality/parallax check."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if (a.ndim != 2 or a.shape[1] != 2 or len(a) < 8 or b.shape != a.shape
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Two-view pose needs at least eight reliable matching points")
    c1 = Camera(ka, size=size_a)
    Camera(kb, size=size_b)  # Validate second-view intrinsics before fitting.
    if baseline is not None and (not np.isfinite(baseline) or baseline <= 0):
        raise ValueError("A known baseline must be a positive distance")
    ra, rb = _homogeneous(a) @ np.linalg.inv(ka).T, _homogeneous(b) @ np.linalg.inv(kb).T
    threshold = threshold_px / np.mean([ka[0][0], ka[1][1], kb[0][0], kb[1][1]])
    rng = np.random.default_rng(42)
    best = None

    def residual(E):
        ea, eb = ra @ E.T, rb @ E
        return (ea * rb).sum(axis=1)**2 / np.maximum((ea[:, :2]**2 + eb[:, :2]**2).sum(axis=1), 1e-20)

    def score_fit(error, inside):
        return (-float(np.minimum(error, threshold**2).sum()), int(inside.sum()))

    for _ in range(trials):
        sample = rng.choice(len(a), 8, replace=False)
        try:
            E = _essential(ra[sample], rb[sample])
        except ValueError:
            continue
        error = residual(E)
        inside = error < threshold**2
        score = score_fit(error, inside)
        if best is None or score > best[0]:
            best = score, E, inside
            if inside.all() and error.max() < threshold**2 * .04:
                break
    if best is None or best[0][1] < 8:
        raise ValueError("Could not establish a consistent epipolar geometry")
    score, E, mask = best
    try:
        refined = _essential(ra[mask], rb[mask])
    except ValueError:
        pass
    else:
        error = residual(refined)
        new_mask = error < threshold**2
        if new_mask.sum() >= 8 and score_fit(error, new_mask) >= score:
            E, mask = refined, new_mask
    u, _, v = np.linalg.svd(E)
    if np.linalg.det(u) < 0:
        u[:, -1] *= -1
    if np.linalg.det(v) < 0:
        v[-1, :] *= -1
    w = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    winner = None
    for R in (u @ w @ v, u @ w.T @ v):
        for direction in (1, -1):
            t = u[:, 2] * direction * (1 if baseline is None else baseline)
            c2 = Camera(kb, R, t, size_b)
            points, errors, angles, valid = triangulate(a[mask], b[mask], c1, c2)
            keep = valid & (errors < 2 * threshold_px) & (angles >= .7)
            score = int(keep.sum())
            if winner is None or score > winner[0]:
                winner = score, c2, points[keep], errors[keep], angles[keep]
    count, c2, points, errors, angles = winner
    if count < max(8, np.count_nonzero(mask) // 2):
        raise ValueError("Insufficient reliable parallax for 3D reconstruction")
    return c1, c2, points, {"matches": len(a), "inliers": count,
                            "reprojection_px": float(np.sqrt(np.mean(errors**2))),
                            "median_parallax_deg": float(np.median(angles)),
                            "scale": "relative" if baseline is None else "known baseline"}


def triangulate_tracks(cameras, tracks, max_error=3.0):
    """Fuse tracks for already calibrated views, retaining high-angle point estimates."""
    tracks = np.asarray(tracks, float)
    if tracks.shape[1:] != (len(cameras), 2):
        raise ValueError("Tracks require shape (tracks, cameras, 2), with NaNs for missing points")
    all_points = np.full((len(tracks), 3), np.nan)
    view_count = np.zeros(len(tracks), int)
    best = np.zeros(len(tracks))
    for i, j in combinations(range(len(cameras)), 2):
        allowed = np.flatnonzero(np.isfinite(tracks[:, [i, j]]).all(axis=(1, 2)))
        xyz, error, angle, valid = triangulate(tracks[allowed, i], tracks[allowed, j],
                                                cameras[i], cameras[j])
        good = valid & (error < max_error) & (angle >= .7) & (angle > best[allowed])
        chosen = allowed[good]
        all_points[chosen] = xyz[good]
        best[chosen] = angle[good]
    keep = np.isfinite(all_points).all(axis=1)
    for i, cam in enumerate(cameras):
        uv, z = cam.project(all_points[keep])
        view_count[keep] += ((np.linalg.norm(uv - tracks[keep, i], axis=1) < max_error) & (z > 0))
    observed = np.isfinite(tracks).all(axis=2).sum(axis=1)
    good = keep & (view_count >= 2) & (2 * view_count >= observed)
    return all_points[good], view_count[good]


def stereo_disparity(left, right, disparities=(1, 64), window=9, uniqueness=.12):
    """Integer disparity with local photometric normalization and left/right checks."""
    from .util import grayscale

    l, r = grayscale(left), grayscale(right)
    if l.shape != r.shape or window < 3 or window % 2 == 0:
        raise ValueError("Rectified images must share a size and use an odd window >= 3")
    low, high = map(int, disparities)
    if not 0 <= low < high < l.shape[1]:
        raise ValueError("Disparity range must lie within the image width")
    def normalize(im):
        mu = ndi.uniform_filter(im, window)
        var = np.maximum(0, ndi.uniform_filter(im**2, window) - mu**2)
        scale = np.sqrt(var)
        return (im - mu) / np.maximum(scale, scale.max() * .02 + 1e-9), scale
    l, texture = normalize(l)
    r, _ = normalize(r)
    def sweep(a, b):
        best = np.full(a.shape, np.inf)
        second = np.full(a.shape, np.inf)
        d = np.zeros(a.shape, np.int32)
        for shift in range(low, high + 1):
            diff = (a - np.roll(b, shift, axis=1))**2
            cost = ndi.uniform_filter(diff, window)
            cost[:, :shift + window // 2] = np.inf
            cost[:, -window // 2:] = np.inf
            improved = cost < best
            second = np.where(improved, best, np.minimum(second, cost))
            best = np.minimum(best, cost)
            d[improved] = shift
        ratio = np.ones(a.shape)
        np.divide(best, np.maximum(second, 1e-9), out=ratio, where=np.isfinite(second))
        return d, np.clip(1 - ratio, 0, 1)
    d, confidence = sweep(l, r)
    rev, rconf = (arr[:, ::-1] for arr in sweep(r[:, ::-1], l[:, ::-1]))
    rows, cols = np.indices(d.shape)
    match = np.maximum(cols - d, 0)
    valid = ((d > 0) & (np.abs(d - rev[rows, match]) <= 1)
             & (confidence >= uniqueness) & (rconf[rows, match] >= uniqueness)
             & (texture > texture.max() * .04 + 1e-9))
    return np.where(valid, d, np.nan), np.where(valid, confidence, 0)


def disparity_depth(disparity, focal_px, baseline, principal_offset=0):
    if not np.isfinite(focal_px) or not np.isfinite(baseline) or min(focal_px, baseline) <= 0:
        raise ValueError("Stereo depth requires positive focal length and baseline")
    positive = np.asarray(disparity) - principal_offset
    return np.divide(focal_px * baseline, positive, out=np.full(positive.shape, np.nan, float),
                     where=positive > 0)


def register_view(anchor, anchor_pixels, anchor_world, pixels_a, pixels_b, K, size):
    """Align another calibrated two-view solution to the anchor's existing 3D tracks."""
    from scipy.spatial import cKDTree

    from .camera import fit_camera

    _, relative, _, _ = two_view_pose(pixels_a, pixels_b, anchor.K, K, anchor.size, size)
    distance, indices = cKDTree(anchor_pixels).query(pixels_a)
    known = distance <= 1.0
    if np.count_nonzero(known) < 8:
        raise ValueError("This view needs eight matches to points reconstructed in the first pair")
    world = anchor_world[indices[known]]
    image = pixels_b[known]
    q = _homogeneous(image) @ np.linalg.inv(K).T
    p = relative.to_cam(anchor.to_cam(world)) - relative.t
    c = relative.t[:2] - q[:, :2] * relative.t[2]
    r = q[:, :2] * p[:, 2, None] - p[:, :2]
    norm = (c * c).sum(axis=1)
    usable = norm > 1e-8
    if np.count_nonzero(usable) < 6:
        raise ValueError("Translation scale is underconstrained")
    scales = (c[usable] * r[usable]).sum(axis=1) / norm[usable]
    scale = np.median(scales)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Could not align the new camera baseline with the first view pair")
    pose = Camera(K, relative.R @ anchor.R, relative.R @ anchor.t + scale * relative.t, size)
    predicted, z = pose.project(world)
    residual = np.linalg.norm(predicted - image, axis=1)
    keep = (residual < max(4., np.median(residual) * 2.5)) & (z > 0) & np.isfinite(residual)
    if np.count_nonzero(keep) < 6:
        raise ValueError("Too few consistent shared 3D tracks to register the new camera")
    pose, error = fit_camera(world[keep], image[keep], size, initial=pose)
    xyz, errors, angles, valid = triangulate(pixels_a, pixels_b, anchor, pose)
    good = valid & (errors < 3) & (angles >= .7)
    if np.count_nonzero(good) < 8 or error > 8:
        raise ValueError("The registered camera has insufficient parallax or excessive reprojection error")
    return pose, xyz[good], dict(inliers=int(np.count_nonzero(good)), aligned_tracks=int(keep.sum()),
                                 reprojection_px=float(np.sqrt(np.mean(errors[good]**2))))


def stereo_rectification(left, right):
    """Build rectified virtual cameras on a shared grid for a calibrated perspective pair."""
    if left.ortho or right.ortho or left.dist is not None or right.dist is not None:
        raise ValueError("Stereo rectification requires undistorted perspective cameras")
    baseline = right.eye - left.eye
    length = np.linalg.norm(baseline)
    if length <= 1e-10:
        raise ValueError("Stereo rectification requires a camera baseline")
    x = baseline / length
    forward = left.R[2] + right.R[2]
    z = forward - (forward @ x) * x
    if np.linalg.norm(z) < .1:
        raise ValueError("The pair has too little shared forward field for horizontal stereo")
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    R = np.stack((x, y, z))
    width, height = left.size
    fx = np.mean([left.K[0, 0], right.K[0, 0] * width / right.size[0]])
    fy = np.mean([left.K[1, 1], right.K[1, 1] * height / right.size[1]])
    K = np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]])
    return tuple(Camera(K, R, -R @ eye, left.size) for eye in (left.eye, right.eye))


def rotate_image_rays(source, target, image, order=1, fill=0):
    """Resample an image into a virtual camera at the same optical centre."""
    if not np.allclose(source.eye, target.eye, atol=1e-7):
        raise ValueError("Image ray rotation requires coincident optical centres")
    rows, cols = np.indices(target.size[::-1])
    points = target.unproject(cols + .5, rows + .5, 1)
    uv, depth = source.project(points)
    valid = (depth > 0) & np.isfinite(uv).all(axis=-1)
    uv = np.where(valid[..., None], uv, -1.)
    coords = np.moveaxis((uv[..., ::-1] - .5), -1, 0)
    if image.ndim == 2:
        sampled = ndi.map_coordinates(image, coords, order=order, mode="constant", cval=fill)
    else:
        sampled = np.stack([ndi.map_coordinates(channel, coords, order=order, mode="constant", cval=fill)
                            for channel in np.moveaxis(image, 2, 0)], axis=-1)
    return sampled, depth
