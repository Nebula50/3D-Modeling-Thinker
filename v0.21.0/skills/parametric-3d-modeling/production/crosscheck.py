"""Audit divergent Open3D/CGAL intersection results on fixed benchmark inputs."""

from pathlib import Path
import sys
import json
import numpy as np
import open3d as o3d
from .recipes import create
from .quality import topology


def gap(a, b):
    # A strictly positive gap on any axis proves the two closed triangles disjoint.
    e = np.roll(a, -1, axis=0) - a
    f = np.roll(b, -1, axis=0) - b
    n, m = np.cross(e[0], e[1]), np.cross(f[0], f[1])
    axes = np.vstack(
        [
            n,
            m,
            np.cross(e, n),
            np.cross(f, m),
            np.cross(e[:, None], f[None]).reshape(-1, 3),
        ]
    )
    axes = axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-30)
    p, q = axes @ (a - a[0]).T, axes @ (b - a[0]).T
    return float(
        np.maximum(p.min(axis=1) - q.max(axis=1), q.min(axis=1) - p.max(axis=1)).max()
    )


def main(directory):
    findings = {}
    for row in json.loads((directory / "legacy.json").read_text()):
        if not row["self_intersection"]:
            continue
        key, name = row["part"].split("_")
        m = next(part.mesh for part in create(key, {})[0] if part.name == name)
        source = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(m.vertices),
            o3d.utility.Vector3iVector(m.faces.astype("int32")),
        )
        flags = np.asarray(source.get_self_intersecting_triangles())
        gaps = [gap(m.triangles[i], m.triangles[j]) for i, j in flags]
        findings[row["part"]] = dict(
            open3d_pairs=len(flags),
            cgal_intersection=topology(m)["self_intersection"],
            separated_by_over_1e_9_mm=sum(g > 1e-9 for g in gaps),
            min_projected_gap_mm=min(gaps, default=None),
        )
        print(row["part"], findings[row["part"]], flush=True)
    (directory / "intersection-check.json").write_text(json.dumps(findings, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
