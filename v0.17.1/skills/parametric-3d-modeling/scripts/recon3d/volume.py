"""Visual hull, TSDF integration and CPU tetrahedral isosurface extraction."""

from itertools import product

import numpy as np
from scipy import ndimage as ndi

from .mesh import ESTIMATED, MEASURED, RECONSTRUCTED, Mesh


def signed_mask(mask):
    """Positive inside a mask, negative outside, with half-pixel boundary offsets."""
    mask = np.asarray(mask, bool)
    padded = np.pad(mask, 1)
    inside = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
    outside = ndi.distance_transform_edt(~mask)
    return np.where(mask, inside - .5, .5 - outside)


def _sample(field, uv, fill, order=1):
    return ndi.map_coordinates(field, [uv[:, 1] - .5, uv[:, 0] - .5], order=order,
                               mode="constant", cval=fill, prefilter=False)


def _grid(bounds, resolution):
    bounds = np.asarray(bounds, float)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0]) or not 12 <= resolution <= 128):
        raise ValueError("Bounds must be two distinct 3D corners and resolution between 12 and 128")
    extent = bounds[1] - bounds[0]
    step = extent.max() / (resolution - 1)
    shape = np.maximum(3, np.ceil(extent / step).astype(int) + 1)
    return [np.linspace(low, high, n) for low, high, n in zip(bounds[0], bounds[1], shape)]


def _isosurface(values, axes):
    # Split each active cube into six conforming tetrahedra along its 0–7 diagonal.
    shape = values.shape
    corners = np.array(list(product((0, 1), repeat=3)))
    values = np.asarray(values, float)
    bits = values > 0
    base = tuple(slice(0, -1) for _ in shape)
    sign = bits[base]
    active = np.zeros_like(sign)
    for corner in corners[1:]:
        sl = tuple(slice(int(x), None if x else -1) for x in corner)
        active |= bits[sl] != sign
    loc = np.argwhere(active)
    if not len(loc):
        raise ValueError("The mask/depth intersection contains no surface")
    nodes = np.ravel_multi_index((loc[:, None] + corners).transpose(2, 0, 1), shape)
    flat = values.ravel()
    triangles, directions = [], []
    tets = ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7),
            (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))
    spacing = np.asarray([a[1] - a[0] for a in axes])
    for tet in tets:
        n = nodes[:, tet]
        pattern = (bits.ravel()[n] * [1, 2, 4, 8]).sum(axis=1)
        for mask in range(1, 15):
            indices = n[pattern == mask]
            if not len(indices):
                continue
            inside = np.flatnonzero(mask & (1 << np.arange(4)))
            outside = np.flatnonzero(~(mask & (1 << np.arange(4))).astype(bool))
            if len(inside) == 1:
                edges = [(inside[0], b) for b in outside]
            elif len(outside) == 1:
                edges = [(a, outside[0]) for a in inside]
            else:
                a, b = inside
                c, d = outside
                edges = [(a, c), (a, d), (b, d), (b, c)]
            all_edges = indices[:, np.asarray(edges)]
            local = corners[list(tet)]
            direction = (local[outside].mean(axis=0) - local[inside].mean(axis=0)) * spacing
            triangles.append(all_edges[:, [0, 1, 2]])
            directions.append(np.broadcast_to(direction, (len(indices), 3)))
            if len(edges) == 4:
                triangles.append(all_edges[:, [0, 2, 3]])
                directions.append(np.broadcast_to(direction, (len(indices), 3)))
    corners = np.concatenate(triangles)
    directions = np.concatenate(directions)
    unique_edges, indices = np.unique(np.sort(corners.reshape(-1, 2), axis=-1),
                                     axis=0, return_inverse=True)
    endpoints = np.stack(np.unravel_index(unique_edges, shape), axis=-1)
    p = np.stack([axis[endpoints[..., i]] for i, axis in enumerate(axes)], axis=-1)
    va, vb = flat[unique_edges].T
    # Keep intersections away from grid nodes to avoid coincident vertices at exact zero.
    t = np.clip(va / (va - vb), 1e-5, 1 - 1e-5)
    vertices = p[:, 0] + (p[:, 1] - p[:, 0]) * t[:, None]
    faces = indices.reshape(-1, 3)
    v0, v1, v2 = vertices[faces].transpose(1, 0, 2)
    flip = (np.cross(v1 - v0, v2 - v0) * directions).sum(axis=1) < 0
    faces[flip] = faces[flip, ::-1]
    return vertices, faces


def reconstruct_volume(cameras, masks, bounds, resolution=52, depths=None,
                       weights=None, metric_depth=None, truncation=None):
    """Intersect silhouettes and optionally fuse aligned depth via projective TSDF."""
    if len(cameras) != len(masks) or not cameras:
        raise ValueError("One mask is required for each calibrated camera")
    depths = [None] * len(cameras) if depths is None else depths
    weights = [None] * len(cameras) if weights is None else weights
    metric_depth = [False] * len(cameras) if metric_depth is None else metric_depth
    if not len(depths) == len(weights) == len(metric_depth) == len(cameras):
        raise ValueError("Depths, weights and cameras must have the same number of views")
    if len(cameras) < 2 and not any(depth is not None for depth in depths):
        raise ValueError("One silhouette needs aligned depth or a supplied 3D model")
    if truncation is not None and (not np.isfinite(truncation) or truncation <= 0):
        raise ValueError("TSDF truncation must be positive")
    axes = _grid(bounds, resolution)
    shape = tuple(len(axis) for axis in axes)
    trunc = truncation if truncation is not None else 3 * max(a[1] - a[0] for a in axes)
    fields = [signed_mask(mask) for mask in masks]
    for cam, field, depth, weight in zip(cameras, fields, depths, weights):
        expected = cam.size[::-1]
        if (field.shape != expected or (depth is not None and np.shape(depth) != expected)
                or (weight is not None and np.shape(weight) != expected)):
            raise ValueError("Masks, depth and confidence must match the corresponding camera grid")
    volume = np.full(shape, -trunc)
    for ix, x in enumerate(axes[0]):
        y, z = np.meshgrid(*axes[1:], indexing="ij")
        world = np.column_stack((np.full(y.size, x), y.ravel(), z.ravel()))
        hull = np.full(len(world), np.inf)
        tsdf, total = np.zeros(len(world)), np.zeros(len(world))
        for camera, field, depth, weight in zip(cameras, fields, depths, weights):
            uv, camera_z = camera.project(world)
            sample = _sample(field, uv, fill=-max(camera.size))
            mm_per_px = (np.ones_like(camera_z) if camera.ortho
                         else np.maximum(camera_z, 1e-12)) / np.mean(np.diag(camera.K)[:2])
            hull = np.minimum(hull, np.where(camera_z > 0, sample * mm_per_px, -trunc))
            if depth is None:
                continue
            d = _sample(depth, uv, fill=np.nan, order=0)
            delta = camera_z - d
            w = (np.ones(len(world)) if weight is None else _sample(weight, uv, 0))
            use = ((sample > 0) & np.isfinite(delta) & (d > 0) & (camera_z > 0) & (delta <= trunc))
            w = np.where(use, w, 0)
            tsdf[use] += np.clip(delta[use], -trunc, trunc) * w[use]
            total += w
        fused = np.divide(tsdf, total, out=np.full_like(tsdf, trunc), where=total > 0)
        volume[ix] = np.minimum(hull, fused).reshape(shape[1:])
    if not np.any(volume > 0):
        raise ValueError("No solid volume fits the masks and depth. Check calibration and bounds")
    boundary = np.zeros(shape, bool)
    boundary[[0, -1], :, :] = True
    boundary[:, [0, -1], :] = True
    boundary[:, :, [0, -1]] = True
    clipped = int(np.count_nonzero(boundary & (volume > 0)))
    # Close solutions at the supplied bounds, keeping the degree of clipping in the report.
    volume[boundary] = np.minimum(volume[boundary], -trunc / 6)
    vertices, faces = _isosurface(volume, axes)
    center = vertices[faces].mean(axis=1)
    prov = np.full(len(faces), ESTIMATED, np.uint8)
    for camera, depth, measured in zip(cameras, depths, metric_depth):
        if depth is None:
            continue
        uv, z = camera.project(center)
        d = _sample(depth, uv, np.nan, 0)
        supported = np.isfinite(d) & (d > 0) & (np.abs(d - z) < trunc / 2)
        prov[supported & (prov != MEASURED)] = MEASURED if measured else RECONSTRUCTED
    return Mesh(vertices, faces, face_prov=prov, name="photo-reconstruction",
                meta={"grid_shape": shape,
                      "grid_spacing_scene_units": [float(a[1] - a[0]) for a in axes],
                      "bounds_clipped_samples": clipped,
                      "tsdf_truncation": trunc, "silhouette_views": len(cameras)})


def fuse_clouds(clouds, voxel_size):
    """Compute a centroid per occupied voxel from already aligned point clouds."""
    points = np.concatenate([np.asarray(cloud, float).reshape(-1, 3) for cloud in clouds])
    if not len(points) or not np.isfinite(points).all() or voxel_size <= 0:
        raise ValueError("Cloud fusion requires finite points and positive voxel size")
    _, index, n = np.unique(np.floor(points / voxel_size), axis=0,
                            return_inverse=True, return_counts=True)
    return np.column_stack([np.bincount(index, weights=column) / n for column in points.T])


def estimate_normals(points, neighbors=20, camera_eye=None):
    """Estimate PCA surface normals, oriented using a camera or a centroid heuristic."""
    from scipy.spatial import cKDTree

    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or neighbors < 4:
        raise ValueError("Normal estimation needs at least four 3D points and four neighbors")
    _, near = cKDTree(points).query(points, k=min(neighbors, len(points)))
    local = points[near]
    local -= local.mean(axis=1, keepdims=True)
    cov = np.swapaxes(local, 1, 2) @ local
    _, vec = np.linalg.eigh(cov)
    normals = vec[:, :, 0]
    direction = (points - points.mean(axis=0) if camera_eye is None else camera_eye - points)
    return np.where((normals * direction).sum(axis=1, keepdims=True) < 0, -normals, normals)


def poisson_surface(points, normals, depth=8):
    """Run optional Open3D Poisson reconstruction on externally oriented normals."""
    from .util import optional

    o3d = optional("open3d")
    if o3d is None:
        raise ValueError("Poisson surface reconstruction requires Open3D")
    if not 4 <= depth <= 10 or np.shape(points) != np.shape(normals):
        raise ValueError("Poisson requires paired points and normals and depth 4–10")
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(np.asarray(points, float))
    cloud.normals = o3d.utility.Vector3dVector(np.asarray(normals, float))
    surface, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=depth)
    return Mesh(np.asarray(surface.vertices), np.asarray(surface.triangles),
                face_prov=np.full(len(surface.triangles), ESTIMATED, np.uint8),
                name="poisson-surface"), np.asarray(density)
