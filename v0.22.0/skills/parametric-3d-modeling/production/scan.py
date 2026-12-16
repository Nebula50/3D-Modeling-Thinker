"""Optional, bounded correction of small noise in a user-designated organic mesh."""

import numpy as np
from scipy import sparse
from .quality import topology, wall_check


def denoise(mesh, limit_mm):
    if (
        type(limit_mm) not in (int, float)
        or not 0 < limit_mm <= 0.1
        or not topology(mesh)["valid"]
    ):
        raise ValueError(
            "Denoising requires a valid single shell and a limit in (0,0.1] mm"
        )
    # Keep intended edges and all six extrema fixed. Also prevent any other
    # vertex moving outside the original envelope.
    v = np.asarray(mesh.vertices)
    locked = np.any((v == mesh.bounds[0]) | (v == mesh.bounds[1]), axis=1)
    creases = mesh.face_adjacency_edges[mesh.face_adjacency_angles >= np.radians(24)]
    locked[creases.ravel()] = True
    i, j = mesh.edges.T
    weights = 1 / np.maximum(np.linalg.norm(v[i] - v[j], axis=1), 1e-8)
    weights /= np.bincount(i, weights)[i]
    mean = sparse.csr_matrix((weights, (i, j)), shape=(len(v), len(v)))
    normal = np.asarray(mesh.vertex_normals)

    def residual(points):
        # Remove the slowly varying, mean curvature component of the displacement.
        delta = np.einsum("ij,ij->i", mean @ points - points, normal)
        high = delta - mean @ delta
        high[locked] = 0
        return high

    def rms(vector):
        return float(np.sqrt(np.mean(vector**2)))

    r = residual(v)
    initial = rms(r)
    log = dict(
        method="bounded scan denoise",
        limit_mm=limit_mm,
        locked_vertices=int(locked.sum()),
        initial_rms_mm=initial,
        accepted=False,
        displacement_mm=0.0,
        final_rms_mm=initial,
    )
    if initial < 1e-6:
        return mesh, log
    for gain in (0.45, 0.225, 0.1125):
        step = np.clip(gain * r, -limit_mm, limit_mm)
        trial = mesh.copy()
        trial.vertices = np.clip(v + step[:, None] * normal, *mesh.bounds)
        error = rms(residual(trial.vertices))
        drift = abs(trial.volume / mesh.volume - 1)
        if error >= 0.98 * initial or drift > 0.001:
            continue
        if np.any(np.einsum("ij,ij->i", mesh.face_normals, trial.face_normals) < 0.95):
            continue
        if not topology(trial)["valid"] or not wall_check(trial)["passed"]:
            continue
        peak = float(np.linalg.norm(trial.vertices - v, axis=1).max())
        if peak <= limit_mm + 1e-10:
            log.update(
                accepted=True,
                displacement_mm=peak,
                final_rms_mm=error,
                relative_volume_error=float(drift),
            )
            return trial, log
    return mesh, log
