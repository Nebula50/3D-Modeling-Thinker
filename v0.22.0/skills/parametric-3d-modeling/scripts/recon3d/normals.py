"""Angle-weighted corner normals with separate fans across designed creases."""

import numpy as np
from scipy import sparse


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)


def corners(vertices, faces, normals, crease_deg=20):
    """Return normal table and one normal index per triangle corner.

    Pair opposite half-edges only on two-sided, consistently oriented edges.
    Boundary, inconsistent and non-manifold edges never join smoothing groups.
    """
    vertex = np.asarray(faces).ravel()
    nxt = np.arange(len(vertex)).reshape(-1, 3)[:, [1, 2, 0]].ravel()
    end = vertex[nxt]
    keys = np.minimum(vertex, end).astype(np.int64) * len(vertices) + np.maximum(
        vertex, end
    )
    order = np.argsort(keys)
    starts = np.flatnonzero(np.diff(keys[order], prepend=-1))
    pairs = starts[np.diff(starts, append=len(order)) == 2]
    a, b = order[pairs], order[pairs + 1]
    cosine = np.einsum("ij,ij->i", normals[a // 3], normals[b // 3])
    smooth = (vertex[a] == end[b]) & (cosine > np.cos(np.radians(crease_deg)))
    a, b = a[smooth], b[smooth]
    links = sparse.coo_matrix(
        (np.ones(2 * len(a), np.int8), (np.r_[a, b], nxt[np.r_[b, a]])),
        shape=(len(vertex),) * 2,
    )
    count, group = sparse.csgraph.connected_components(links, directed=False)
    # A long, thin triangle must not dominate its neighbour at a fillet.
    along = unit(vertices[end] - vertices[vertex])
    incoming = -along[nxt[nxt]]
    angle = np.arccos(np.clip(np.einsum("ij,ij->i", incoming, along), -1, 1))
    sums = np.column_stack(
        [
            np.bincount(group, weights=angle * axis.repeat(3), minlength=count)
            for axis in normals.T
        ]
    )
    return unit(sums), group.reshape(-1, 3)


def interpolate(table, ids, bary, flat):
    values, index = table
    weights = np.clip(bary, 0, 1)
    result = unit(np.einsum("ij,ijk->ik", weights, values[index[ids]]))
    use = np.einsum("ij,ij->i", flat, result) > 0.5
    return np.where(use[:, None], result, flat)
