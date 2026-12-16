"""Measure unmodified reopened 3MFs of examples/phone_fidelity.py in print orientation.

Run in the 0.22.0 parametric skill directory with PYTHONPATH=.:scripts.
Arguments are paths of the 0.21.0, 0.22.0 fine and macro body files and an empty output folder.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import comb
from scipy.spatial import cKDTree

from production.render import frame
from production.quality import triangle_mesh
from recon3d.mesh import load_mesh

R = 7.805
L = 147.46


def reference(t):
    # Evaluate the B-rep generator's degree-seven curve independently.
    controls = np.array(
        [
            (17.32, 0),
            (12, 0),
            (8.50310265, 0),
            (4.88401674, 0.32155025),
            (0.32155025, 4.88401674),
            (0, 8.50310265),
            (0, 12),
            (0, 17.32),
        ]
    )
    i = np.arange(8)
    return (comb(7, i) * t[:, None] ** i * (1 - t[:, None]) ** (7 - i)) @ controls


def corner_error(m):
    # Upper left corner, from the front to back chamfers. Check the actual
    # triangles, not the shaded render. The extruded edge runs parallel to z.
    v = m.vertices.copy()
    v[:, 1] = L - v[:, 1]
    near = (
        (v[:, 0] <= 17.32001)
        & (v[:, 1] <= 17.32001)
        & (v[:, 2] >= 0.41999)
        & (v[:, 2] <= 7.43001)
    )
    f = m.faces[near[m.faces].all(axis=1)]
    a, b, c = v[f, :2].transpose(1, 0, 2)
    points = np.vstack(((a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3))
    # Nearest reference sample seeds bounded closest-point minimization.
    grid = np.linspace(0, 1, 10001)
    t = grid[cKDTree(reference(grid)).query(points)[1]]
    low, high = np.clip(t - 0.0002, 0, 1), np.clip(t + 0.0002, 0, 1)

    def dist(u):
        return np.linalg.norm(reference(u) - points, axis=1)

    for _ in range(24):
        left, right = (2 * low + high) / 3, (low + 2 * high) / 3
        first = dist(left) <= dist(right)
        low, high = np.where(first, low, left), np.where(first, right, high)
    return {
        "samples": len(points),
        "max_sampled_mm": float(dist((low + high) / 2).max()),
    }


def lens(m, x, y):
    # A full circular edge between straight wall and chamfer in the source.
    v = m.vertices
    xy = v[:, :2] - [x, L - y]
    ring = (abs(np.linalg.norm(xy, axis=1) - R) < 1e-6) & (abs(v[:, 2] - 11.79) < 1e-6)
    edges = m.edges_unique[ring[m.edges_unique].all(axis=1)]
    assert len(edges) == ring.sum() and len(edges) > 10
    a, b = xy[edges].transpose(1, 0, 2)
    arcs = np.arccos(np.clip(np.einsum("ij,ij->i", a, b) / R**2, -1, 1))
    assert abs(arcs.sum() - np.pi * 2) < 1e-7
    return dict(
        segments=len(edges),
        max_turn_degrees=float(np.degrees(arcs.max())),
        max_chord_error_mm=float(np.max(R - np.linalg.norm((a + b) / 2, axis=1))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=3)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    report = {}
    for variant, filename in zip(("legacy", "fine", "macro"), args.files):
        m = triangle_mesh(load_mesh(filename))
        assert m.is_volume and np.allclose(
            m.extents, [72.5, L, 12.03], atol=0.001, rtol=0
        )
        m.apply_translation(-m.bounds[0] - [0.45, 0, 0])
        report[variant] = dict(
            triangles=len(m.faces),
            size_bytes=filename.stat().st_size,
            rings=[
                lens(m, x, y)
                for x, y in [(14.28, 14.28), (14.28, 33.52), (32.12, 23.90)]
            ],
            corner=corner_error(m),
        )
        table = None
        if variant == "legacy":
            # 0.21.0 shading rule. Keep light, sampling, camera and crop identical.
            vn = m.vertex_normals[m.faces]
            soft = (np.einsum("ijk,ik->ij", vn, m.face_normals) > 0.91).all(axis=1)
            normals = np.where(soft[:, None, None], vn, m.face_normals[:, None, :])
            table = (normals.reshape(-1, 3), np.arange(3 * len(m.faces)).reshape(-1, 3))
        color = np.tile([114, 135, 158], (len(m.faces), 1))
        frame(
            m,
            color,
            "detail",
            (0, -1, 0.58),
            args.out / (variant + "-ring.png"),
            n=870,
            table=table,
            focus=dict(center_mm=[9.4, L - 39.55, 11.38], width_mm=6.7),
            supersample=2,
        )
        frame(
            m,
            color,
            "detail",
            (-0.72, -1.1, 1.65),
            args.out / (variant + "-camera.png"),
            n=870,
            table=table,
            focus=dict(center_mm=[22, L - 22, 10.1], width_mm=49),
            supersample=2,
        )
    path = args.out / "comparison.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main()
