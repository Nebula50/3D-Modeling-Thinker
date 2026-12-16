"""Generate identical mm input fixtures for the 0.20.1 RECON3D export path."""

from pathlib import Path
import json
import sys
import time
from tempfile import TemporaryDirectory
import subprocess


def main():
    from .design import generate, CATALOG
    from .quality import native
    from recon3d.mesh import save_mesh

    out = Path(sys.argv[1]).resolve()
    old = Path(sys.argv[2]).resolve()
    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as name:
        work = Path(name)
        for key in CATALOG:
            for part in generate(dict(design=key), work, work)[0]:
                save_mesh(work / f"{key}_{part.name}.npz", native(part.mesh))
        subprocess.run(
            [sys.executable, __file__, str(work), str(old), str(out / "legacy.json")],
            check=True,
        )


def legacy():
    import resource

    work, old, out = map(Path, sys.argv[1:])
    sys.path.insert(0, str(old / "scripts"))
    from recon3d.mesh import load_mesh
    from recon3d.workflow import _export

    rows = []
    for path in sorted(work.glob("*.npz")):
        m = load_mesh(path)
        with TemporaryDirectory() as d:
            start = time.perf_counter()
            result, precision = _export(
                m, Path(d), "mm", dict(bed_mm=[256] * 3), 0.001, None
            )
            rows.append(
                dict(
                    part=path.stem,
                    seconds=time.perf_counter() - start,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    export=bool(result.get("3mf_export")),
                    status=result["validation_status"],
                    faces=m.n_faces,
                    closed=result["closed_edge_manifold"],
                    self_intersection=result["self_intersection"],
                    min_wall_mm=result["sampled_thickness_min_mm"],
                    overhang_mm2=result["orientation_candidates"][0][
                        "overhang_area_mm2"
                    ],
                )
            )
            print(rows[-1], flush=True)
            out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    if __package__:
        main()
    else:
        legacy()
