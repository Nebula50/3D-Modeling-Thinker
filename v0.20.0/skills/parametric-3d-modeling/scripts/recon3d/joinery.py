"""Size-limited split and clearance-tested dowel sockets using optional Manifold."""

from itertools import combinations

import numpy as np

from .mesh import ESTIMATED, Mesh
from .util import optional


def _solid(mesh):
    mfd = optional("manifold3d")
    if mfd is None:
        raise ValueError("Solid splitting and sockets require the optional manifold3d package")
    resource = mfd.Manifold.reserve_ids(1)
    data = mfd.Mesh64(np.array(mesh.v, dtype=np.float64, order="C", copy=True),
                      np.array(mesh.f, dtype=np.uint64, order="C", copy=True),
                      run_index=np.array([0, mesh.n_faces * 3], np.uint64),
                      run_original_id=np.array([resource], np.uint32),
                      face_id=np.arange(mesh.n_faces, dtype=np.uint64))
    solid = mfd.Manifold(data)
    if solid.status() != mfd.Error.NoError or solid.is_empty() or solid.volume() <= 0:
        raise ValueError("Manifold splitting needs a closed, outward-oriented 3D solid")
    return mfd, solid, resource


def _mesh(solid, source, resource, name):
    if solid.is_empty() or solid.status().name != "NoError" or solid.volume() <= 0:
        raise ValueError("The solid operation left no valid positive-volume part")
    data = solid.to_mesh64()
    vertices = np.asarray(data.vert_properties)[:, :3]
    triangles = np.asarray(data.tri_verts, dtype=np.int64)
    if len(data.merge_from_vert):
        fused = np.arange(len(vertices))
        fused[data.merge_from_vert] = np.asarray(data.merge_to_vert)
        take, inverse = np.unique(fused[triangles], return_inverse=True)
        vertices, triangles = vertices[take], inverse.reshape(-1, 3)
    prov = np.full(len(triangles), ESTIMATED, np.uint8)
    parts = np.full(len(triangles), -1, np.int32)
    rgb = None if source.face_rgb is None else np.tile([166, 175, 190], (len(triangles), 1))
    for k, identity in enumerate(data.run_original_id):
        if identity != resource:
            continue
        start, end = (i // 3 for i in data.run_index[k:k + 2])
        rows = np.asarray(data.face_id[start:end], dtype=int)
        prov[start:end] = source.face_prov[rows]
        parts[start:end] = source.face_part[rows]
        if rgb is not None:
            rgb[start:end] = source.face_rgb[rows]
    result = Mesh(vertices, triangles, prov, parts, rgb, name=name, part_names=source.part_names)
    if not result.quality()["closed_edge_manifold"]:
        raise ValueError("A split part did not pass the edge-manifold check")
    return result


def split_for_bed(mesh, bed_mm, max_parts=24):
    """Split an oversized solid on XYZ-aligned planes and return connected pieces."""
    bed = np.asarray(bed_mm, float)
    if (mesh.units != "mm" or bed.shape != (3,) or not np.isfinite(bed).all() or np.any(bed <= 0)
            or not 1 <= max_parts <= 64):
        raise ValueError("Splitting requires metric mesh coordinates, a positive bed and 1–64 parts")
    low, high = mesh.bounds
    grid = np.maximum(1, np.ceil((high - low) / bed).astype(int))
    if np.prod(grid, dtype=float) > max_parts:
        raise ValueError("The planning grid would exceed the allowed part count")
    if np.all(grid == 1):
        return {mesh.name: mesh.copy()}
    _, solid, resource = _solid(mesh)
    items = [solid]
    for axis, n in enumerate(grid):
        if n == 1:
            continue
        cuts = np.linspace(low[axis], high[axis], n + 1)[1:-1]
        normal = np.eye(3)[axis]
        for offset in cuts:
            next_items = []
            for item in items:
                upper, lower = item.split_by_plane(normal, float(offset))
                next_items.extend(p for p in (lower, upper) if not p.is_empty())
            items = next_items
    items = [piece for item in items for piece in item.decompose() if not piece.is_empty()]
    if len(items) > max_parts:
        raise ValueError("The split produced too many disconnected pieces")
    result = {}
    for i, piece in enumerate(items, 1):
        name = f"bed-section-{i:02d}"
        result[name] = _mesh(piece, mesh, resource, name)
        if np.any(np.ptp(result[name].bounds, axis=0) > bed + 1e-6):
            raise ValueError("A resulting section still exceeds the print bed")
    if not np.isclose(sum(piece.volume() for piece in items), solid.volume(), rtol=1e-7):
        raise ValueError("The split did not preserve solid volume")
    return result


def split_with_dowels(mesh, axis, offset_mm, positions_mm, diameter_mm=4, depth_mm=4,
                      clearance_mm=.20, wall_mm=.8):
    """Cut one axis-aligned seam, subtract sockets and export separate dowels."""
    if mesh.units != "mm" or axis not in ("x", "y", "z"):
        raise ValueError("Dowel joints need metric coordinates and an x, y or z cut axis")
    if (not np.isfinite([offset_mm, diameter_mm, depth_mm, clearance_mm, wall_mm]).all()
            or min(diameter_mm, depth_mm, wall_mm) <= 0 or clearance_mm < 0
            or depth_mm <= clearance_mm):
        raise ValueError("Invalid dowel dimensions or clearance")
    positions = np.asarray(positions_mm, float)
    if (positions.ndim != 2 or positions.shape[1] != 2 or not 1 <= len(positions) <= 16
            or not np.isfinite(positions).all()):
        raise ValueError("Supply 1–16 pairs of coordinates for the transverse seam positions")
    idx = "xyz".index(axis)
    orthogonal = np.flatnonzero(np.arange(3) != idx)
    if not mesh.bounds[0, idx] < offset_mm < mesh.bounds[1, idx]:
        raise ValueError("The seam must cross the interior of the model")
    radius = diameter_mm / 2
    socket = radius + clearance_mm
    for a, b in combinations(positions, 2):
        if np.linalg.norm(a - b) < 2 * socket + wall_mm:
            raise ValueError("Dowel sockets leave insufficient wall between them")
    mfd, solid, identifier = _solid(mesh)
    normal = np.eye(3)[idx]
    orientation = ((0, 90, 0), (-90, 0, 0), (0, 0, 0))[idx]
    upper, lower = solid.split_by_plane(normal, offset_mm)
    pins = {}
    for i, position in enumerate(positions, 1):
        center = np.zeros(3)
        center[idx], center[orthogonal] = offset_mm, position
        def cylinder(radius_mm, half_length_mm):
            return mfd.Manifold.cylinder(2 * half_length_mm, radius_mm,
                                         circular_segments=80, center=True).rotate(orientation).translate(center)
        guard = cylinder(socket + wall_mm, depth_mm + wall_mm)
        if (solid ^ guard).volume() < guard.volume() * (1 - 1e-7):
            raise ValueError(f"Dowel {i} would open through the external wall")
        cutter = cylinder(socket, depth_mm)
        upper, lower = upper - cutter, lower - cutter
        pin = cylinder(radius, depth_mm - clearance_mm)
        if (pin ^ upper).volume() > 1e-8 or (pin ^ lower).volume() > 1e-8:
            raise ValueError(f"Dowel {i} overlaps the cut solid")
        name = f"dowel-{i:02d}"
        pins[name] = _mesh(pin, mesh, identifier, name)
    negatives = _mesh(lower, mesh, identifier, "seam-negative")
    positives = _mesh(upper, mesh, identifier, "seam-positive")
    return {negatives.name: negatives, positives.name: positives, **pins}
