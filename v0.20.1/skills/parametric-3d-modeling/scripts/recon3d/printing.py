"""Geometry checks and conservative 3D-print preparation for triangulated parts."""

from collections import defaultdict

import numpy as np

from .mesh import ESTIMATED, Mesh
from .util import optional


def _directed_edges(faces):
    return faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)


def adaptive_subdivide(mesh, flat_length, curved_length, crease_deg=25, max_faces=350_000):
    """Split long edges once, using a tighter length near normal discontinuities."""
    if not 0 < curved_length <= flat_length or not 0 <= crease_deg <= 180:
        raise ValueError("Expected 0 < curved length <= flat length and a valid crease angle")
    if not mesh.n_faces:
        return mesh.copy()
    edges = _directed_edges(mesh.f)
    unique, groups, counts = np.unique(np.sort(edges, axis=1), return_inverse=True,
                                      return_counts=True, axis=0)
    order = np.argsort(groups, kind="stable")
    pair = order[np.r_[0, np.cumsum(counts[:-1])][counts == 2, None] + [0, 1]] // 3
    normal = mesh.face_normals()
    cosine = np.ones(len(unique))
    cosine[counts == 2] = (normal[pair[:, 0]] * normal[pair[:, 1]]).sum(axis=1)
    preserve = (cosine < np.cos(np.radians(crease_deg))) | (counts != 2)
    length = np.linalg.norm(mesh.v[unique[:, 0]] - mesh.v[unique[:, 1]], axis=1)
    split = length > np.where(preserve, curved_length, flat_length)
    mid = np.full(len(unique), -1, int)
    v = np.concatenate((mesh.v, mesh.v[unique[split]].mean(axis=1)))
    mid[split] = np.arange(mesh.n_vertices, len(v))
    midpoint = mid[groups.reshape(-1, 3)]
    choice = (midpoint >= 0) @ np.array([1, 2, 4])
    if mesh.n_faces + int(np.count_nonzero(midpoint >= 0)) > max_faces:
        raise ValueError("Subdivision would exceed the requested triangle limit")
    faces, original = [mesh.f[choice == 0]], [np.flatnonzero(choice == 0)]
    for case in range(1, 8):
        mask = choice == case
        tri, edge = mesh.f[mask], midpoint[mask]
        count = case.bit_count()
        chosen_edges = (case & (1 << np.arange(3))).astype(bool)
        k = 0 if count == 3 else int(np.flatnonzero(chosen_edges if count == 1 else ~chosen_edges)[0])
        a, b, c = np.roll(tri, -k, axis=1).T
        p, q, r = np.roll(edge, -k, axis=1).T
        pieces = {
            1: ((a,p,c),(p,b,c)),
            2: ((a,b,q),(a,q,r),(r,q,c)),
            3: ((a,p,r),(p,b,q),(r,q,c),(p,q,r)),
        }[count]
        faces.extend(np.column_stack(piece) for piece in pieces)
        original.extend([np.flatnonzero(mask)] * len(pieces))
    original = np.concatenate(original)
    colors = None if mesh.face_rgb is None else mesh.face_rgb[original]
    return Mesh(v, np.concatenate(faces), mesh.face_prov[original], mesh.face_part[original],
                colors, mesh.name, mesh.units, mesh.part_names, mesh.meta)


def smooth_mesh(mesh, iterations=4, strength=.25, crease_deg=35):
    """Tangential smoothing that fixes boundaries, folds and part interfaces."""
    if not 0 <= strength <= .5 or not 0 <= iterations <= 30:
        raise ValueError("Smoothing strength should be 0–0.5 and iterations 0–30")
    if not mesh.n_faces:
        return mesh.copy()
    directed = _directed_edges(mesh.f)
    edges, group, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                    return_inverse=True, return_counts=True)
    order = np.argsort(group, kind="stable")
    pair = order[np.r_[0, np.cumsum(counts[:-1])][counts == 2, None] + [0, 1]] // 3
    normals = mesh.face_normals()
    crease = (normals[pair[:, 0]] * normals[pair[:, 1]]).sum(axis=1) < np.cos(np.radians(crease_deg))
    interface = mesh.face_part[pair[:, 0]] != mesh.face_part[pair[:, 1]]
    fixed = np.zeros(mesh.n_vertices, bool)
    fixed[edges[counts != 2].ravel()] = True
    fixed[edges[counts == 2][crease | interface].ravel()] = True
    adjacency = mesh.adjacency()
    degree = np.asarray(adjacency.sum(axis=1))
    result = mesh.copy()
    for _ in range(iterations):
        vector = result.face_vectors()
        norm = np.zeros_like(result.v)
        np.add.at(norm, result.f.ravel(), np.repeat(vector, 3, axis=0))
        norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-30)
        displacement = (adjacency @ result.v) / np.maximum(degree, 1) - result.v
        displacement -= (norm * displacement).sum(axis=1, keepdims=True) * norm
        displacement[fixed | (degree[:, 0] == 0)] = 0
        new = result.v + strength * displacement
        old = result.v
        result.set_vertices(new)
        if np.any((result.face_vectors() * vector).sum(axis=1) <= 0):
            result.set_vertices(old)
            break
    moved = np.any(result.v != mesh.v, axis=1)
    result.face_prov[moved[mesh.f].any(axis=1)] = ESTIMATED
    return result


def close_small_holes(mesh, max_diameter, max_edges=24):
    """Cap small convex planar boundary loops. Newly filled geometry is estimated."""
    if not np.isfinite(max_diameter) or max_diameter <= 0 or max_edges < 3:
        raise ValueError("Hole closure requires a positive size and at least three boundary edges")
    directed = _directed_edges(mesh.f)
    _, group, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                return_inverse=True, return_counts=True)
    openings = directed[counts[group] == 1, ::-1]
    successors = defaultdict(list)
    predecessors = defaultdict(list)
    for a, b in openings:
        successors[a].append(b)
        predecessors[b].append(a)
    links = {a: b[0] for a, b in successors.items() if len(b) == len(predecessors[a]) == 1}
    faces = [mesh.f]
    vertices = list(mesh.v)
    added = 0
    while links:
        start = next(iter(links))
        part = [start]
        current = links.pop(start)
        while current != start and current in links:
            part.append(current)
            current = links.pop(current)
        if current != start or not 3 <= len(part) <= max_edges:
            continue
        coords = mesh.v[part]
        center = coords.mean(axis=0)
        if np.linalg.norm(coords[:, None] - coords[None, :], axis=2).max() > max_diameter:
            continue
        _, spectrum, vh = np.linalg.svd(coords - center)
        if spectrum[1] < 1e-10 or spectrum[2] > .02 * spectrum[1]:
            continue
        local = (coords - center) @ vh[:2].T
        edges = np.roll(local, -1, axis=0) - local
        angle = np.roll(edges, -1, axis=0)
        cross = edges[:, 0] * angle[:, 1] - edges[:, 1] * angle[:, 0]
        if np.any(cross > 1e-10) and np.any(cross < -1e-10):
            continue
        rays = np.roll(local, -1, axis=0)
        sweep = np.arctan2(local[:, 0] * rays[:, 1] - local[:, 1] * rays[:, 0],
                           (local * rays).sum(axis=1))
        if not np.isclose(abs(sweep.sum()), 2 * np.pi) or np.any(abs(sweep) < 1e-9):
            continue
        faces.append(np.column_stack((part, np.roll(part, -1), np.full(len(part), len(vertices)))))
        vertices.append(center)
        added += len(part)
    if not added:
        return mesh.copy(), 0
    rgb = (None if mesh.face_rgb is None else np.concatenate(
        (mesh.face_rgb, np.tile([166, 175, 190], (added, 1)))))
    return Mesh(vertices, np.concatenate(faces), np.r_[mesh.face_prov, np.full(added, ESTIMATED)],
                np.r_[mesh.face_part, np.full(added, -1)], rgb, mesh.name, mesh.units,
                mesh.part_names, mesh.meta), added


def wall_samples(mesh, count=72):
    """Sample inward surface rays. Results are a thickness screen, not a global minimum."""
    normals = mesh.face_normals()
    triangle = mesh.v[mesh.f]
    a, b, c = triangle.transpose(1, 0, 2)
    edge_b, edge_c = b - a, c - a
    area = np.linalg.norm(mesh.face_vectors(), axis=1)
    good = np.flatnonzero(area > 1e-15)
    if not len(good) or mesh.n_faces > 300_000:
        return np.empty(0)
    rng = np.random.default_rng(42)
    samples = rng.choice(good, size=min(count, len(good)), replace=False,
                         p=area[good] / area[good].sum())
    epsilon = max(1e-8, np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]) * 1e-7)
    distances = []
    for i in samples:
        direction = -normals[i]
        start = triangle[i].mean(axis=0) + epsilon * direction
        h = np.cross(direction, edge_c)
        determinant = np.einsum("ij,ij->i", edge_b, h)
        eligible = (normals @ direction > 1e-5) & (np.abs(determinant) > 1e-14)
        eligible[i] = False
        ids = np.flatnonzero(eligible)
        inv = 1 / determinant[ids]
        offset = start - a[ids]
        u = np.einsum("ij,ij->i", offset, h[ids]) * inv
        q = np.cross(offset, edge_b[ids])
        v = (q @ direction) * inv
        t = np.einsum("ij,ij->i", edge_c[ids], q) * inv
        hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > epsilon)
        if hit.any():
            distances.append(float(t[hit].min() + epsilon))
    return np.asarray(distances)


def print_report(mesh, nozzle_mm=.4, wall_mm=.8, bed_mm=None, check_intersections=False):
    if (not np.isfinite([nozzle_mm, wall_mm]).all() or min(nozzle_mm, wall_mm) <= 0
            or (bed_mm is not None and (np.shape(bed_mm) != (3,) or np.min(bed_mm) <= 0
                                       or not np.isfinite(bed_mm).all()))):
        raise ValueError("Printer limits must be positive finite millimeter dimensions")
    if mesh.units != "mm":
        raise ValueError("Confirm scale in millimeters before evaluating printer limits")
    quality = mesh.quality()
    thickness = wall_samples(mesh) if quality["closed_edge_manifold"] else np.empty(0)
    normals = mesh.face_normals()
    area = np.linalg.norm(mesh.face_vectors(), axis=1) / 2
    directions = np.concatenate((np.eye(3), -np.eye(3)))
    orientations = []
    for direction in directions:
        order = list(np.flatnonzero(direction == 0)) + [int(np.argmax(np.abs(direction)))]
        dims = np.asarray(quality["dimensions"])[order]
        # Faces on the build plane do not need supports.
        height = mesh.v @ direction
        lifted = height[mesh.f].max(axis=1) > height.min(initial=np.inf) + .1 * nozzle_mm
        support = area[(normals @ direction < -np.sqrt(.5)) & lifted].sum()
        fits = (None if bed_mm is None else bool(
            (dims[0] <= bed_mm[0] and dims[1] <= bed_mm[1] or
             dims[0] <= bed_mm[1] and dims[1] <= bed_mm[0]) and dims[2] <= bed_mm[2]))
        orientations.append(dict(up=direction.tolist(), overhang_area_mm2=float(support),
                                 fits_bed=fits, dimensions_mm=dims.tolist()))
    orientations.sort(key=lambda i: (i["fits_bed"] is False, i["overhang_area_mm2"]))
    self_intersection = None
    vertex_manifold = None
    intersection_method = None
    if check_intersections:
        o3d = optional("open3d")
        if o3d is not None:
            data = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh.v),
                                             o3d.utility.Vector3iVector(mesh.f.astype(np.int32)))
            self_intersection = bool(data.is_self_intersecting())
            vertex_manifold = bool(data.is_vertex_manifold())
            intersection_method = "open3d"
        else:
            self_intersection = self_intersection_screen(mesh)
            intersection_method = "cpu_nonadjacent_triangles"
    return dict(**quality, nozzle_mm=nozzle_mm, requested_wall_mm=wall_mm,
                sampled_thickness_min_mm=float(thickness.min()) if len(thickness) else None,
                sampled_thickness_rays=len(thickness),
                sampled_walls_below_limit=int(np.count_nonzero(thickness < wall_mm)),
                sampled_walls_below_nozzle=int(np.count_nonzero(thickness < nozzle_mm)),
                self_intersection=self_intersection, self_intersection_method=intersection_method,
                vertex_manifold=vertex_manifold,
                orientation_candidates=orientations)


def split_closed_parts(mesh):
    """Extract pre-labelled color components only when each part is independently closed."""
    parts = {}
    if np.any(mesh.face_part < 0):
        raise ValueError("Every face needs an assigned part before printable separation")
    for group in np.unique(mesh.face_part):
        subset = mesh.face_part == group
        vertices, ids = np.unique(mesh.f[subset].ravel(), return_inverse=True)
        name = mesh.part_names.get(int(group), f"part-{group}")
        colors = None if mesh.face_rgb is None else mesh.face_rgb[subset]
        part = Mesh(mesh.v[vertices], ids.reshape(-1, 3), face_rgb=colors,
                    face_prov=mesh.face_prov[subset], name=name)
        quality = part.quality()
        if not quality["closed_edge_manifold"] or quality["signed_volume"] <= 0:
            raise ValueError(f"{name} needs a closed, outward-oriented solid before separation")
        if name in parts:
            raise ValueError("Printable parts must have unique names")
        parts[name] = part
    return parts


def self_intersection_screen(mesh, pair_budget=220_000):
    """CPU broad phase and exact separating-axis tests for nonadjacent triangle pairs."""
    from scipy.spatial import cKDTree

    if mesh.n_faces > 35_000:
        return None
    if mesh.n_faces < 2:
        return False
    tri = mesh.v[mesh.f]
    low, high = tri.min(axis=1), tri.max(axis=1)
    center = (low + high) / 2
    radius = np.linalg.norm(high - center, axis=1)
    index = cKDTree(center)
    max_radius = radius.max()
    edges = np.roll(tri, -1, axis=1) - tri
    normals = mesh.face_normals()
    epsilon = max(1e-11, np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]) * 1e-10)
    remaining = pair_budget
    for i, point in enumerate(center):
        j = np.asarray(index.query_ball_point(point, radius[i] + max_radius + epsilon), dtype=int)
        remaining -= len(j)
        if remaining < 0:
            return None
        j = j[j > i]
        possible = ((low[j] <= high[i] + epsilon) & (high[j] >= low[i] - epsilon)).all(axis=1)
        j = j[possible]
        adjacent = (mesh.f[j, :, None] == mesh.f[i, None, :]).any(axis=(1, 2))
        j = j[~adjacent]
        if not len(j):
            continue
        cross = np.cross(edges[i][None, :, None], edges[j, None], axis=-1).reshape(len(j), 9, 3)
        na = np.broadcast_to(normals[i], (len(j), 1, 3))
        nb = normals[j, None]
        axes = np.concatenate((na, nb, cross, np.cross(na, edges[i]), np.cross(nb, edges[j])), axis=1)
        norm = np.linalg.norm(axes, axis=2, keepdims=True)
        axes = np.divide(axes, norm, out=np.zeros_like(axes), where=norm > 1e-16)
        p = axes @ (tri[i] - point).T
        q = axes @ np.swapaxes(tri[j] - point, 1, 2)
        separated = ((p.max(axis=2) < q.min(axis=2) - epsilon)
                     | (q.max(axis=2) < p.min(axis=2) - epsilon))
        if np.any(~separated.any(axis=1)):
            return True
    return False
