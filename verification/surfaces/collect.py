"""Summarize the 30-model regression batch from reopened per-job records."""

import csv
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
dest = Path(__file__).parent
rows = []
reports = {}
for p in sorted(folder.glob("*/report.json")):
    j = json.loads(p.read_text(encoding="utf-8"))
    assert j["status"] == "review" and j["slicing"]["status"] == "sliced"
    assert all(plate["status"] == "sliced" for plate in j["slicing"]["details"])
    reports[j["id"]] = j
    for part, plate in zip(j["parts"], j["slicing"]["details"], strict=True):
        assert part["topology"]["valid"] and part["export"]["3mf_exact"]
        assert (
            part["walls"]["passed"] and plate["triangles"] == part["topology"]["faces"]
        )
        fidelity = part["fidelity"]
        stats = fidelity.get("attempts", [{}])[-1]
        rows.append(
            dict(
                job=j["id"],
                part=part["name"],
                status=j["status"],
                triangles=plate["triangles"],
                method=fidelity["method"],
                max_sampled_mm=stats.get("max_sampled_mm"),
                extent_error_mm=stats.get("extent_error_mm"),
                max_stl_mm=part["export"]["stl_max_displacement_mm"],
                max_obj_mm=part["export"]["obj_max_displacement_mm"],
                min_wall_mm=part["walls"]["min_mm"],
                score=j["score"]["total"],
                layers=plate["layers"],
                grams=plate["grams"],
                support_grams=plate["support_g"],
                time_s=plate["seconds"],
                warnings=plate.get("warnings", "").replace("\n", " "),
            )
        )
assert len(reports) == 30
with (dest / "models.csv").open("w", encoding="utf-8", newline="") as out:
    table = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
(dest / "models.json").write_text(
    json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
)
print(
    "Jobs",
    len(reports),
    "Parts",
    len(rows),
    "CAD",
    sum(r["extent_error_mm"] is not None for r in rows),
)
print(
    "Lowest score",
    min(r["score"] for r in rows),
    "Peak KiB",
    max(r["worker_peak_rss_kib"] for r in reports.values()),
)
for field in ["max_sampled_mm", "extent_error_mm", "max_stl_mm", "max_obj_mm"]:
    print(field, max(r[field] or 0 for r in rows))
print("Slicer warnings", [r["job"] for r in rows if r["warnings"]])
