"""Fresh interpreter per release. Same 54 independent STEP jobs on both sides."""

from pathlib import Path
import subprocess
import sys
import json

root = Path(__file__).resolve().parents[2]
if len(sys.argv) == 1:
    data = {}
    for version in ("v0.20.1", "v0.21.0"):
        result = subprocess.check_output([sys.executable, "-B", __file__, version])
        data[version] = json.loads(result)
    Path(__file__).with_name("cad-comparison.json").write_text(
        json.dumps(data, indent=2)
    )
else:
    import resource
    import time
    from tempfile import TemporaryDirectory

    sys.path.insert(
        0, str(root / sys.argv[1] / "skills/parametric-3d-modeling/scripts")
    )
    from practice_operations import exercises, build
    import cadquery

    rows = []
    with TemporaryDirectory() as work:
        source = Path(work) / "input.json"
        for scale in (0.5, 1, 2):
            for (
                name,
                steps,
                volume,
                _,
            ) in exercises(scale):
                source.write_text(
                    json.dumps(dict(steps=steps, result="result", expected_solids=1))
                )
                start = time.perf_counter()
                report = build(source, Path(work) / "result.step")
                elapsed = time.perf_counter() - start
                rows.append(
                    dict(
                        operation=name,
                        scale=scale,
                        seconds=elapsed,
                        volume_error=abs(report["reopened"]["volume_mm3"] / volume - 1),
                        extent_delta_mm=report["precision"]["max_extent_error_mm"],
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                )
    print(json.dumps(rows))
