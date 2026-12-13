"""Measure headless mesh stages with an isolated process per synthetic size."""

import argparse
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy

from .mesh import Mesh, STL_TRIANGLE, load_mesh, save_mesh


_DEFAULT_SIZES = (100_000, 1_000_000, 5_000_000)


def _torus(target):
    grid = {
        100_000: (250, 200),
        1_000_000: (1_000, 500),
        5_000_000: (2_500, 1_000),
    }
    cells = (target + 1) // 2
    width = max(3, math.isqrt(cells))
    height = max(3, math.ceil(cells / width))
    width, height = grid.get(target, (width, height))
    u = np.linspace(0, 2 * np.pi, width, endpoint=False)[:, None]
    v = np.linspace(0, 2 * np.pi, height, endpoint=False)[None, :]
    radius = 30 + 9 * np.cos(v)
    x, y = radius * np.cos(u), radius * np.sin(u)
    z = np.broadcast_to(9 * np.sin(v), x.shape)
    vertices = np.stack((x, y, z), axis=-1).reshape(-1, 3)

    a = np.arange(len(vertices), dtype=np.int64).reshape(width, height)
    b = np.roll(a, -1, axis=0)
    d = np.roll(a, -1, axis=1)
    c = np.roll(b, -1, axis=1)
    faces = np.empty((2, width, height, 3), dtype=np.int64)
    faces[0, ..., 0], faces[0, ..., 1], faces[0, ..., 2] = a, b, c
    faces[1, ..., 0], faces[1, ..., 1], faces[1, ..., 2] = a, c, d
    return Mesh(vertices, faces.reshape(-1, 3), name="Synthetic torus")


def _write_stl(path, mesh):
    """Write a benchmark exchange file in bounded-size batches."""
    header = b"RECON3D benchmark torus".ljust(80, b"\0")
    with path.open("wb") as stream:
        stream.write(header + struct.pack("<I", mesh.n_faces))
        for start in range(0, mesh.n_faces, 250_000):
            vertices = mesh.v[mesh.f[start:start + 250_000]]
            direction = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
            lengths = np.linalg.norm(direction, axis=1)
            records = np.zeros(len(vertices), dtype=STL_TRIANGLE)
            records["n"] = direction / np.where(lengths > 0, lengths, 1)[:, None]
            records["v"] = vertices
            records.tofile(stream)


def _peak_mib():
    try:
        import resource
    except ImportError:
        return None
    scale = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def benchmark_case(target, *, render_size=0):
    """Return one completed worker result with timings in seconds."""
    stages = {}

    def time_stage(name, operation):
        started = time.perf_counter()
        result = operation()
        stages[name] = time.perf_counter() - started
        return result

    mesh = time_stage("generate", lambda: _torus(target))
    quality = time_stage("topology_check", mesh.quality)
    mesh.touch()
    if not quality["closed_edge_manifold"] or quality["signed_volume"] <= 0:
        raise ValueError("Synthetic benchmark fixture failed its geometry check")

    original = mesh.v

    def edits():
        for i in range(1, 4):
            mesh.set_vertices(original * np.array([1 + .001 * i, 1.0, 1.0]))

    time_stage("three_vertex_edits", edits)
    del original
    if render_size:
        from .render import preview_camera, rasterize

        rendered = time_stage("cpu_preview", lambda: rasterize(mesh, preview_camera(mesh, (render_size,) * 2)))
        if not rendered.mask.any():
            raise ValueError("CPU preview covered no pixels")
    with tempfile.TemporaryDirectory(prefix="recon3d-benchmark-") as directory:
        folder = Path(directory)
        project_mesh = folder / "torus.npz"
        stl_mesh = folder / "torus.stl"
        time_stage("save_npz", lambda: save_mesh(project_mesh, mesh))
        reopened = time_stage("reopen_npz", lambda: load_mesh(project_mesh))
        npz_exact = np.array_equal(reopened.v, mesh.v) and np.array_equal(reopened.f, mesh.f)
        if not npz_exact:
            raise ValueError("NPZ round-trip changed benchmark geometry")
        del reopened
        time_stage("export_stl", lambda: _write_stl(stl_mesh, mesh))
        reopened = time_stage("import_stl", lambda: load_mesh(stl_mesh))
        extent_error = float(np.max(np.abs(mesh.bounds - reopened.bounds)))
        if reopened.n_faces != mesh.n_faces or extent_error > .001:
            raise ValueError("STL round-trip changed benchmark triangle count or bounds")
        sizes = {"npz": project_mesh.stat().st_size, "stl": stl_mesh.stat().st_size}
    return {
        "status": "passed",
        "target_faces": target,
        "triangles": mesh.n_faces,
        "vertices": mesh.n_vertices,
        "seconds": stages,
        "peak_rss_mib": _peak_mib(),
        "files_bytes": sizes,
        "geometry": quality,
        "npz_geometry_exact": npz_exact,
        "stl_bounds_max_axis_error_mm": extent_error,
        "cpu_preview_pixels": render_size or None,
    }


def _child(target, timeout, render_size):
    command = [sys.executable, "-m", "recon3d.benchmark", "--worker", str(target),
               "--render-size", str(render_size)]
    env = os.environ.copy()
    scripts = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (scripts, env.get("PYTHONPATH"))))
    with tempfile.TemporaryDirectory(prefix="recon3d-benchmark-worker-") as directory:
        env.update({name: directory for name in ("TMPDIR", "TEMP", "TMP")})
        started = time.perf_counter()
        try:
            process = subprocess.run(command, env=env, encoding="utf-8", errors="replace",
                                     capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timed_out", "target_faces": target, "timeout_seconds": timeout,
                    "elapsed_seconds": time.perf_counter() - started}
        if process.returncode:
            return {"status": "worker_failed", "target_faces": target, "return_code": process.returncode,
                    "error": process.stderr.strip()[-1800:], "elapsed_seconds": time.perf_counter() - started}
        return json.loads(process.stdout)


def configure_parser(parser):
    parser.add_argument("--faces", nargs="+", type=int, default=_DEFAULT_SIZES,
                        help="Requested triangle counts for the generated torus meshes")
    parser.add_argument("--timeout", type=float, default=120, help="Seconds allowed per isolated worker")
    parser.add_argument("--render-size", type=int, default=0,
                        help="Optional square CPU preview from 64 to 1024 pixels")
    parser.add_argument("--output", type=Path, help="Path for the JSON benchmark report")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)


def run(args):
    targets = [args.worker] if args.worker is not None else args.faces
    if any(n < 18 for n in targets):
        raise ValueError("A benchmark target must have at least 18 triangles")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Worker timeout must be a positive number of seconds")
    if args.render_size and not 64 <= args.render_size <= 1024:
        raise ValueError("CPU preview size must be from 64 to 1024 pixels")
    if args.worker is not None:
        return benchmark_case(args.worker, render_size=args.render_size)
    report = {
        "schema": 1,
        "fixture": "Deterministic closed torus; coordinates in mm",
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "cpu_count": os.cpu_count()},
        "interactive_checks": {"orbit_pan_zoom": "not_run", "selection": "not_run",
                               "host_undo_and_save": "not_run"},
        "cases": [_child(target, args.timeout, args.render_size) for target in args.faces],
    }
    if args.output is not None:
        from .project_state import _atomic_write, _json_bytes

        _atomic_write(args.output.resolve(), _json_bytes(report), replace=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    args = parser.parse_args()
    try:
        report = run(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(case["status"] != "passed" for case in report.get("cases", ())))


if __name__ == "__main__":
    raise SystemExit(main())
