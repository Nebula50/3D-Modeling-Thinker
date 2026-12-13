"""Differentiable silhouette coverage near visible projected mesh edges."""

import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit

from .volume import signed_mask


def _left(vector):
    return np.stack((-vector[..., 1], vector[..., 0]), axis=-1)


def edge_coverage(points, endpoints, winding, sigma):
    """Return logistic coverage and its derivative with respect to the two endpoints.

    Each entry describes a fixed image sample and one oriented edge. The positive
    half-plane faces the triangle interior. The winding remains constant over a step.
    """
    delta = endpoints[:, 1] - endpoints[:, 0]
    offset = points - endpoints[:, 0]
    length = np.linalg.norm(delta, axis=1)
    if np.any(length <= 1e-12):
        raise ValueError("A projected silhouette edge has zero length")
    normal = _left(delta) / length[:, None]
    distance = np.sum(normal * offset, axis=1)
    delta_derivative = -_left(offset) / length[:, None] - distance[:, None] * delta / length[:, None]**2
    gradient = np.stack((-delta_derivative - normal, delta_derivative), axis=1)
    coverage = expit(distance * winding / sigma)
    gradient *= (coverage * (1 - coverage) * winding / sigma)[:, None, None]
    return coverage, gradient


def outline_observations(mesh, render, target, limit, sigma):
    """Sample exposed contour edges and target coverage on the same pixel grid.

    The hard render selects visible edges at each iteration. Only the image-space
    coverage of those edges is differentiated. Occlusion ordering stays fixed
    during the linearization.
    """
    boundary = render.boundary()
    y, x = np.nonzero(boundary)
    if not len(x):
        return None
    step = max(1, int(np.ceil(len(x) / max(1, limit // 3))))
    y, x = y[::step], x[::step]
    points = np.column_stack((x, y)) + .5
    faces = mesh.f[render.face_id[y, x]]
    triangle, z = render.camera.project(mesh.v[faces])
    edges = np.roll(triangle, -1, axis=1) - triangle
    length = np.linalg.norm(edges, axis=2)
    winding = np.sign(np.sum(_left(edges[:, 0]) * (triangle[:, 2] - triangle[:, 0]), axis=1))
    normal = _left(edges) * winding[:, None, None] / np.maximum(length[:, :, None], 1e-12)
    distance = np.sum(normal * (points[:, None] - triangle), axis=2)
    closest = np.argmin(distance, axis=1)
    rows = np.arange(len(closest))
    near = distance[rows, closest]
    rim = points - normal[rows, closest] * near[:, None]
    side = normal[rows, closest]
    # Reject occluded edges from the foreground triangle or from an internal seam.
    outside = rim - 1.15 * side
    inside = rim + .85 * side
    def covered(samples):
        return ndi.map_coordinates(render.mask, (samples - .5)[:, ::-1].T,
                                   order=0, mode="constant", cval=False)

    valid = ((z > 0).all(axis=1) & (winding != 0) & (length[rows, closest] > .5)
             & (near <= 1.5) & covered(inside) & ~covered(outside))
    if not np.any(valid):
        return None
    ids = faces[rows[:, None], np.column_stack((closest, (closest + 1) % 3))][valid]
    endpoints = triangle[rows[:, None], np.column_stack((closest, (closest + 1) % 3))][valid]
    offsets = np.array([-.8, 0., .8]) * sigma
    samples = (rim[valid, None] + side[valid, None] * offsets[None, :, None]).reshape(-1, 2)
    coverage, gradient = edge_coverage(samples, np.repeat(endpoints, 3, axis=0),
                                       np.repeat(winding[valid], 3), sigma)
    field = signed_mask(target)
    target_distance = ndi.map_coordinates(field, (samples - .5)[:, ::-1].T,
                                           order=1, mode="constant", cval=-4 * sigma)
    return np.repeat(ids, 3, axis=0), gradient, expit(target_distance / sigma) - coverage
