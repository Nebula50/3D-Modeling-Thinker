"""Conservative per-body checks. Distances are mm, areas mm²."""

import numpy as np
from CGAL.CGAL_Polyhedron_3 import Polyhedron_3
from CGAL.CGAL_Kernel import Point_3
import CGAL.CGAL_Polygon_mesh_processing as pm
from scipy.spatial import ConvexHull
import trimesh as tm

from recon3d.mesh import Mesh
from recon3d.printing import close_small_holes


def native(mesh):
    return Mesh(mesh.vertices, mesh.faces)


def triangle_mesh(data):
    return tm.Trimesh(data.v, data.f, process=False)


def topology(mesh):
    report = native(mesh).quality()
    report.update(
        duplicate_vertices=len(mesh.vertices) - len(np.unique(mesh.vertices, axis=0)),
        duplicate_faces=int((~mesh.unique_faces()).sum()),
        components=len(
            tm.graph.connected_components(
                mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), engine="scipy"
            )
        ),
        watertight=bool(mesh.is_watertight),
        outward=bool(mesh.is_volume),
    )
    report.update(nonmanifold_vertices=None, self_intersection=None)
    if report["closed_edge_manifold"] and not report["duplicate_faces"]:
        # For each vertex, its incident corners must form exactly one fan.
        edges = mesh.edges
        order = np.lexsort(edges.T)
        reverse = np.lexsort(edges[:, ::-1].T)
        next_corner = np.arange(len(edges)).reshape(-1, 3)[:, [1, 2, 0]].ravel()
        links = np.column_stack((order, next_corner[reverse]))
        labels = tm.graph.connected_component_labels(links, node_count=len(edges))
        fans = np.unique(np.column_stack((edges[:, 0], labels)), axis=0)
        report["nonmanifold_vertices"] = int((np.bincount(fans[:, 0]) > 1).sum())
        if not report["nonmanifold_vertices"]:
            poly = Polyhedron_3()
            pm.polygon_soup_to_polygon_mesh(
                [Point_3(*v) for v in mesh.vertices.tolist()], mesh.faces.tolist(), poly
            )
            if not poly.is_valid() or poly.size_of_facets() != len(mesh.faces):
                raise ValueError("Invalid CGAL surface")
            report["self_intersection"] = pm.does_self_intersect(poly)
    report["valid"] = bool(
        report["closed_edge_manifold"]
        and report["outward"]
        and report["components"] == 1
        and report["self_intersection"] is False
        and not report["duplicate_faces"]
        and not report["duplicate_vertices"]
    )
    return report


def repair(mesh):
    fixed = mesh.copy()
    fixed.merge_vertices(digits_vertex=7)
    fixed.update_faces(fixed.unique_faces() & fixed.nondegenerate_faces(height=1e-7))
    fixed.remove_unreferenced_vertices()
    fixed.fix_normals(multibody=True)
    if not fixed.is_watertight:
        capped, _ = close_small_holes(native(fixed), max_diameter=0.8)
        fixed = triangle_mesh(capped)
        fixed.fix_normals(multibody=True)
    return fixed


def wall_check(mesh):
    # Include face centers (even tiny faces) and deterministic area samples.
    points, indices = tm.sample.sample_surface(mesh, 2048, seed=182)
    ids = np.linspace(0, len(mesh.faces) - 1, min(len(mesh.faces), 30000), dtype=int)
    origins = np.vstack((points, mesh.triangles_center[ids]))
    direction = -mesh.face_normals[np.r_[indices, ids]]
    hits, ray_ids, faces = mesh.ray.intersects_location(
        origins + direction * 0.0005, direction, multiple_hits=False
    )
    if not len(ray_ids):
        raise ValueError("No thickness evidence")
    thickness = np.linalg.norm(hits - origins[ray_ids], axis=1)
    opposing = (direction[ray_ids] * mesh.face_normals[faces]).sum(axis=1) > 0.55
    values = thickness[opposing]
    if not len(values):
        raise ValueError("No opposing wall samples")
    return dict(
        rays=len(origins),
        opposing_hits=len(values),
        min_mm=float(values.min()),
        thin_hits=int((values < 0.799).sum()),
        fragile_hits=int((values < 1.199).sum()),
        hit_fraction=len(hits) / len(origins),
        limit_mm=0.8,
        passed=bool(values.min() >= 0.799 and len(hits) >= 0.97 * len(origins)),
    )


def orientations(mesh):
    candidates = []
    for up in np.vstack((np.eye(3)[::-1], -np.eye(3)[::-1])):
        mat = tm.geometry.align_vectors(up, [0, 0, 1])
        mat = np.rint(mat)
        v = tm.transform_points(mesh.vertices, mat)
        dims = np.ptp(v, axis=0)
        z = v[:, 2] - v[:, 2].min()
        contact = z[mesh.faces].max(axis=1) < 0.01
        area = float(mesh.area_faces[contact].sum())
        margin = -1.0
        if area > 1:
            xy = v[np.unique(mesh.faces[contact]), :2]
            hull = ConvexHull(xy)
            com = (mat[:3, :3] @ mesh.center_mass)[:2]
            margin = float(-(hull.equations[:, :2] @ com + hull.equations[:, 2]).max())
        overhang = float(
            mesh.area_faces[(mesh.face_normals @ up < -0.70711) & ~contact].sum()
        )
        stable = area >= max(4.0, dims[2] * 0.4) and margin >= max(0.5, dims[2] * 0.025)
        fits = bool(np.all(dims <= 256.0001))
        cost = (
            overhang / mesh.area
            + 0.025 * dims[2] / max(dims)
            - 0.035 * area / mesh.area
        )
        candidates.append(
            dict(
                up=up.tolist(),
                bed_contact_mm2=area,
                margin_mm=margin,
                overhang_mm2=overhang,
                support_risk=overhang > 1,
                dimensions_mm=dims.tolist(),
                fits=fits,
                stable=bool(stable),
                cost=float(cost),
            )
        )
    return sorted(
        candidates, key=lambda c: (not (c["fits"] and c["stable"]), c["cost"])
    )


def oriented(mesh, up):
    rotation = np.rint(tm.geometry.align_vectors(up, [0, 0, 1]))
    placed = mesh.copy().apply_transform(rotation)
    shift = np.r_[128 - placed.bounds[:, :2].mean(axis=0), -placed.bounds[0, 2]]
    placed.apply_translation(shift)
    rotation[:3, 3] = shift
    return placed, rotation


def signature(meshes):
    """Dimensionless inertia and area, invariant to pose and uniform scale."""
    volume = sum(m.volume for m in meshes)
    return sorted(
        [
            [
                float(m.euler_number),
                float(m.volume / volume),
                float(m.area / m.volume ** (2 / 3)),
                *np.linalg.eigvalsh(m.moment_inertia / m.volume ** (5 / 3)).tolist(),
            ]
            for m in meshes
        ]
    )


def distance(a, b):
    if len(a) != len(b):
        return 1.0
    x, y = np.array(a), np.array(b)
    if not np.array_equal(x[:, 0], y[:, 0]):
        return 1.0
    return float(np.max(np.abs(x - y) / np.maximum(np.maximum(abs(x), abs(y)), 1e-8)))
