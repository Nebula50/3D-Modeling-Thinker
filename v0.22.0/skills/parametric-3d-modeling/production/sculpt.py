"""Smooth implicit sculptures and a double-skin parametric fluted vessel."""

import numpy as np
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter
import trimesh as tm


def iso(field, axes):
    verts, faces, _, _ = marching_cubes(field, level=0, allow_degenerate=False)
    coords = np.column_stack(
        [np.interp(v, np.arange(len(a)), a) for a, v in zip(axes, verts.T)]
    )
    shape = tm.Trimesh(coords, faces, process=False)
    shape.fix_normals()
    return shape


def animal(key, step=0.4):
    # Evaluate a tighter, symmetric domain. Leave padding for the surface filter.
    bounds = {"owl": (23, 22, 50), "rabbit": (20, 24, 67), "whale": (39, 21, 31)}
    w, d, h = bounds[key]
    axes = [
        np.arange(-np.ceil(size / step), np.ceil(size / step) + 1) * step
        for size in (w, d)
    ]
    axes.append((np.arange(-np.ceil(4 / step), np.ceil(h / step) + 1) + 0.5) * step)
    x, y, z = np.ix_(*axes)

    def oval(cx, cy, cz, a, b, c, tilt=0):
        return (
            np.sqrt(
                ((x - cx - (z - cz) * tilt) / a) ** 2
                + ((y - cy) / b) ** 2
                + ((z - cz) / c) ** 2
            )
            - 1
        ) * min(a, b, c)

    field = np.full(tuple(map(len, axes)), 100.0, np.float32)

    def add(shape, k=1.6):
        nonlocal field
        field = np.minimum(field, shape) - np.maximum(
            k - abs(field - shape), 0
        ) ** 2 / (4 * k)

    def carve(shape):
        nonlocal field
        field = np.maximum(field, -shape)

    if key == "owl":
        add(oval(0, 0, 14, 16, 13, 19))
        add(oval(0, -1, 30, 17, 14, 14), 4)
        for s in (-1, 1):
            add(oval(s * 14, 1, 16, 5.3, 10, 12, -s * 0.2))
            add(oval(s * 11, 0, 40, 4.7, 6, 6, s * 0.48))
            add(oval(s * 7, -12, 32, 8, 4, 8))
            add(oval(s * 7, -15, 32, 5, 2.4, 5), 0.7)
            carve(oval(s * 7, -17, 32, 2.6, 2, 2.6))
            add(oval(s * 6, -8, 2, 5, 6, 3))
        add(oval(0, -15, 25, 3, 3.8, 4))
        for i in range(-1, 2):
            for j in (0, 1):
                carve(oval(i * 5, -13, 10 + 6 * j + abs(i) * 2, 1.8, 1.7, 2.4))
    elif key == "rabbit":
        add(oval(0, 2, 14, 12, 13, 18))
        add(oval(0, -4, 30, 13, 12, 12), 3)
        add(oval(0, 15, 9, 6, 6, 6))
        for s in (-1, 1):
            add(oval(7 * s, -2, 49, 4.6, 4.1, 15, s * 0.2), 2)
            carve(oval(7 * s, -5.7, 50, 2.5, 2, 10, s * 0.2))
            add(oval(10 * s, 3, 9, 7, 10, 11))
            add(oval(9 * s, -6, 3, 6, 10, 4))
            add(oval(4 * s, -9, 16, 3, 4, 8, s * 0.14))
            add(oval(3 * s, -14, 26, 4, 3.2, 3))
            carve(oval(6 * s, -14.5, 32, 1.9, 2, 2.2))
        add(oval(0, -17, 28, 2.1, 1.6, 1.6), 0.5)
    else:
        add(oval(-10, 0, 11, 24, 15, 14))
        add(oval(9, 0, 10, 17, 9, 8, 0.35), 5)
        add(oval(23, 0, 16, 6.5, 5, 10, 0.65), 3)
        for s in (-1, 1):
            add(oval(29, s * 7, 24, 6, 10, 3.3, 0.6), 2)
            add(oval(-2, s * 13, 6, 11, 7, 4, -0.7), 2)
            carve(oval(-19, 13.7 * s, 13, 2.1, 2, 2.1))
        carve(oval(-31, 0, 7, 6, 13, 1.1))
        carve(oval(-6, 0, 25, 3, 1.6, 1.7))
    return iso(np.maximum(gaussian_filter(field, 0.38 / step), -z), axes)


def vessel(n=384, rows=96):
    t = np.arange(n) * 2 * np.pi / n
    vertices = []
    for inside in [False, True]:
        for z in np.linspace(2.4 if inside else 0, 68, rows):
            h = z / 68
            radius = (
                22
                + 6 * np.sin(h * 2 * np.pi)
                - 5 * h
                + 1.6 * np.cos(12 * t - 7 * h)
                - 2.5 * inside
            )
            vertices.extend(zip(radius * np.cos(t), radius * np.sin(t), np.full(n, z)))
    low = len(vertices)
    vertices.extend([(0, 0, 0), (0, 0, 2.4)])
    faces = []

    def bridge(a, b, c, d):
        faces.extend(((a, b, c), (a, c, d)))

    for i in range(n):
        j = (i + 1) % n
        for k in range(rows - 1):
            a, b = k * n + i, k * n + j
            bridge(a, b, b + n, a + n)
            a, b = a + rows * n, b + rows * n
            bridge(b, a, a + n, b + n)
        bridge(
            (rows - 1) * n + i,
            (rows - 1) * n + j,
            (2 * rows - 1) * n + j,
            (2 * rows - 1) * n + i,
        )
        faces.extend(((low, j, i), (low + 1, rows * n + i, rows * n + j)))
    return tm.Trimesh(vertices, faces, process=False)
