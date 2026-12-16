"""Automatic two-dowel layout for a single explicit mesh seam."""

import numpy as np
from recon3d.joinery import split_with_dowels
from .design import Part
from .quality import native, triangle_mesh, topology


def split(part):
    m = part.mesh
    if not topology(m)["valid"]:
        raise ValueError("Supply a valid single body for automatic split")
    axis = int(np.argmax(m.extents))
    transverse = np.delete(np.arange(3), axis)
    mid = m.bounds.mean(axis=0)
    # Try a well spaced pair along either transverse axis. RECON3D checks
    # full guard cylinders (including wall allowance), not just center points.
    for j in np.argsort(-m.extents[transverse]):
        for fraction in (0.25, 0.16):
            centers = np.tile(mid[transverse], (2, 1))
            centers[:, j] += m.extents[transverse[j]] * fraction * np.array([-1, 1])
            try:
                pieces = split_with_dowels(
                    native(m),
                    "xyz"[axis],
                    mid[axis],
                    centers,
                    diameter_mm=4,
                    depth_mm=5,
                    clearance_mm=0.25,
                    wall_mm=1.2,
                )
            except ValueError:
                continue
            parts = [Part(name, triangle_mesh(body)) for name, body in pieces.items()]
            return parts, dict(
                type="dowels",
                axis=axis,
                centers_mm=centers.tolist(),
                plane_mm=float(mid[axis]),
                radius_mm=2,
                radial_clearance_mm=0.25,
                depth_mm=5,
                axial_clearance_mm=0.25,
            )
    raise ValueError("No guarded pair of dowels fits this central seam")


def check_dowels(meshes, joint):
    axis = joint["axis"]
    axes = np.delete(np.arange(3), axis)
    angles = np.arange(80) * np.pi / 40
    rays = np.zeros((80, 3))
    rays[:, axes] = np.column_stack((np.cos(angles), np.sin(angles)))
    gaps = []
    for pin, center in zip(meshes[2:], joint["centers_mm"]):
        for half, side in zip(meshes[:2], [-1, 1]):
            start = np.zeros_like(rays)
            start[:, axis] = joint["plane_mm"] + side * 2
            start[:, axes] = center
            radii = []
            for piece in (pin, half):
                hits, ids, _ = piece.ray.intersects_location(
                    start, rays, multiple_hits=False
                )
                if len(ids) != len(rays):
                    raise ValueError("Missing dowel or bore")
                radii.append(np.linalg.norm(hits[np.argsort(ids)] - start, axis=1))
            gaps.extend(radii[1] - radii[0])
    if max(abs(np.asarray(gaps) - joint["radial_clearance_mm"])) > 0.01:
        raise ValueError("Dowel clearance lost on export")
    return joint | dict(
        min_radial_mm=float(min(gaps)),
        max_radial_mm=float(max(gaps)),
        samples=len(gaps),
        interference_check="Manifold pin intersections at split",
    )
