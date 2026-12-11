#!/usr/bin/env python3
"""Measure downward-facing area in a binary STL under candidate print orientations."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np


TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
UP_VECTORS = {
    "+Z": (0, 0, 1), "-Z": (0, 0, -1), "+X": (1, 0, 0),
    "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0),
}


def read_binary_stl(path):
    with path.open("rb") as stream:
        header = stream.read(84)
    if len(header) != 84:
        raise ValueError("Binary STL header is incomplete.")
    count = struct.unpack_from("<I", header, 80)[0]
    if not count or path.stat().st_size != 84 + 50 * count:
        raise ValueError("Expected a nonempty binary STL with matching triangle count and file size.")
    data = np.memmap(path, dtype=TRIANGLE, mode="r", offset=84, shape=(count,))
    vertices = data["vertices"].astype(np.float64)
    if not np.isfinite(vertices).all():
        raise ValueError("STL contains nonfinite coordinates.")
    return vertices


def evaluate(vertices, threshold_degrees, bed_epsilon_mm, directions):
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    double_areas = np.linalg.norm(normals, axis=1)
    angle_threshold = np.sin(np.deg2rad(threshold_degrees))
    orientations = []
    for direction in directions:
        up = UP_VECTORS[direction]
        heights = vertices @ up
        normal_height = normals @ up
        on_bed = heights.max(axis=1) <= heights.min() + bed_epsilon_mm
        marked = (normal_height < -double_areas * angle_threshold) & ~on_bed
        orientations.append({
            "up": direction,
            "overhang_triangles": int(marked.sum()),
            "overhang_area_mm2": float(double_areas[marked].sum() / 2),
        })
    return {
        "triangles": len(vertices),
        "zero_area_triangles": int(np.count_nonzero(double_areas == 0)),
        "threshold_degrees_from_vertical": threshold_degrees,
        "orientations": orientations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stl", type=Path, help="Closed STL with outward winding. Use coordinates in mm.")
    parser.add_argument("--angle", type=float, required=True, help="Allowed overhang angle from vertical.")
    parser.add_argument("--bed-epsilon-mm", type=float, default=0.001)
    parser.add_argument("--up", nargs="+", choices=list(UP_VECTORS), default=list(UP_VECTORS))
    args = parser.parse_args()
    if not 0 <= args.angle < 90:
        parser.error("--angle must be between 0 and 90 degrees, excluding 90")
    if not np.isfinite(args.bed_epsilon_mm) or args.bed_epsilon_mm < 0:
        parser.error("--bed-epsilon-mm must be finite and nonnegative")
    try:
        vertices = read_binary_stl(args.stl)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(evaluate(vertices, args.angle, args.bed_epsilon_mm, args.up), indent=2))


if __name__ == "__main__":
    main()
