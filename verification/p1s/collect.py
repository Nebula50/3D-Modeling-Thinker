"""Audit the spool before recording the measurements and distributing the print set."""

import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

from PIL import Image

HERE = Path(__file__).resolve().parent
SKILL = HERE.parents[1] / "v0.21.0/skills/parametric-3d-modeling"
sys.path.insert(0, str(SKILL))
from production.design import CATALOG
from production.slicer import discover


def info(path):
    with tempfile.TemporaryDirectory() as work:
        result = subprocess.run(
            [discover()[0], "--datadir", work, "--info", str(path.resolve())],
            cwd=work,
            capture_output=True,
            check=True,
        )
    data = result.stdout.decode(errors="replace")
    check = dict(re.findall(r"^([a-z_]+) = +([^\r\n]+)", data, re.MULTILINE))
    assert check["manifold"] == "yes" and int(check["number_of_parts"]) == 2
    return check


def collect(spool, archive):
    rows = []
    assemblies = {}
    legacy = {p["part"]: p for p in json.loads((HERE / "legacy.json").read_text())}
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for key, meta in CATALOG.items():
            root = spool / key
            source = root / "report.json"
            r = json.loads(source.read_text(encoding="utf-8"))
            s = r["slicing"]
            assert r["status"] == "review" and r["score"]["total"] >= 85
            assert s["status"] == "sliced" and len(r["parts"]) == s["plate_count"]
            assert len(r["renders"]) == 6 + int(len(r["parts"]) > 1)
            if r["joint"]:
                assemblies[key] = info(root / "assembly.3mf")
            for part, plate in zip(r["parts"], s["details"]):
                name = part["name"]
                assert part["topology"]["valid"] and part["walls"]["passed"]
                assert (
                    plate["triangles"]
                    == part["topology"]["faces"]
                    == legacy[key + "_" + name]["faces"]
                )
                assert plate["status"] == "sliced" and plate["grams"] > 0
                for ext in ("3mf", "obj", "stl"):
                    assert (root / name / ("model." + ext)).is_file()
            z.write(source, key + "/report.json")
            for file, digest in r["artifacts"].items():
                path = root / file
                assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
                if path.suffix == ".png":
                    with Image.open(path) as im:
                        im.verify()
                z.write(path, key + "/" + file)
            row = {
                "id": key,
                "title": meta["title"],
                "category": meta["category"],
                "material": r["profile"]["material"],
                "layer_mm": r["profile"]["layer"],
                "score": r["score"]["total"],
                "plates": s["plate_count"],
                "layers": s["layers"],
                "minutes": round(s["seconds"] / 60, 3),
                "grams": s["grams"],
                "support_g": round(s["support_g"], 5),
                "min_sample_mm": round(
                    min(p["walls"]["min_mm"] for p in r["parts"]), 4
                ),
                "generation_s": r["generation_seconds"],
                "pipeline_s": r["seconds"],
                "peak_worker_kib": r["worker_peak_rss_kib"],
            }
            for axis, extent in zip("xyz", r["assembled_mm"]):
                row[axis + "_mm"] = round(extent, 4)
            rows.append(row)
        table = HERE / "models.csv"
        with table.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        z.write(table, table.name)
        z.write(SKILL / "references/p1s.md", "README.md")
        z.write(SKILL / "examples/p1s-30.json", "p1s-30.json")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        print(len(z.namelist()), "files")
    (HERE / "assembly-import.json").write_text(json.dumps(assemblies, indent=2))


if __name__ == "__main__":
    collect(Path(sys.argv[1]), Path(sys.argv[2]))
