"""A worker builds and verifies in staging. Only complete results are promoted."""

import json
import sys
import shutil
import time
import traceback

import numpy as np
import psutil
from filelock import FileLock

from . import VERSION
from .design import generate, CATALOG
from .export import plate, assembly
from .quality import topology, wall_check, orientations, repair, signature, distance
from .render import render
from .report import draft, score
from .slicer import slice_plate, summarize, LAYERS, FILAMENT


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
    temp.replace(path)


def prepare(part, attempt, log, expected):
    checks = topology(part.mesh)
    log.update(name=part.name, before=checks)
    if part.shape is not None and not checks["valid"]:
        raise ValueError(
            "Invalid CAD topology. Repair the analytic source before export."
        )
    if not checks["valid"]:
        part.mesh = repair(part.mesh)
        checks = topology(part.mesh)
        log["after"] = checks
        if not checks["valid"]:
            raise ValueError(f"{part.name} topology failed after repair")
    if expected:
        for axis, value in expected.items():
            if (
                axis not in ("x", "y", "z")
                or not np.isfinite(value)
                or abs(part.mesh.extents["xyz".index(axis)] - value) > 0.001
            ):
                raise ValueError("Nominal dimension failed: " + str(axis))
    walls = wall_check(part.mesh)
    log["walls"] = walls
    if not walls["passed"]:
        raise ValueError(
            f"{part.name} wall sample below 0.8 mm or insufficient evidence"
        )
    choices = orientations(part.mesh)
    usable = [o for o in choices if o["fits"] and o["stable"]]
    if not usable:
        raise ValueError(f"{part.name} has no stable P1S orientation")
    chosen = usable[1] if attempt == 2 and len(usable) > 1 else usable[0]
    return dict(
        name=part.name,
        topology=checks,
        fidelity=part.fidelity,
        walls=walls,
        orientation=chosen,
        candidates=choices,
        volume_mm3=float(part.mesh.volume),
        area_mm2=float(part.mesh.area),
    )


def compare(out, identifier, key, sig):
    # Fixed geometric references keep an empty spool from rewarding trivial solids.
    import trimesh as tm

    references = [tm.creation.box([1, 1, d]) for d in (0.1, 0.5, 1, 3)]
    references.extend(
        [
            tm.creation.icosphere(),
            tm.creation.cylinder(1, 2),
            tm.creation.annulus(0.5, 1, 1),
        ]
    )
    distances = [distance(sig, signature([m])) for m in references]
    for path in sorted(out.glob("*/report.json")):
        if path.parent.name == identifier or path.parent.name.startswith("."):
            continue
        data = json.loads(path.read_text(encoding="utf8"))
        if data.get("status") not in ("review", "unverified"):
            continue
        other = data["source"]["design"]
        delta = distance(sig, data["signature"])
        if delta < 0.03 or (key in CATALOG and key == other):
            return path.parent.name, delta
        distances.append(delta)
    return None, min(distances, default=None)


def run(job, root, out, token):
    start = time.perf_counter()
    identifier = job["id"]
    task = out / (".stage-" + identifier)
    if task.exists():
        task.rename(out / (".interrupted-" + identifier + "-" + str(time.time_ns())))
    task.mkdir()
    report = dict(
        id=identifier,
        version=VERSION,
        cache_key=token,
        status="failed",
        attempts=[],
        publication="manual_only",
        exclusive=False,
        physical_test=False,
    )
    try:
        write(task / "job.json", job)
        material = job.get("material", "PLA")
        layer = job.get("layer", 0.16)
        if material not in FILAMENT or layer not in LAYERS:
            raise ValueError("Choose PLA or PETG and a 0.12, 0.16 or 0.20 mm layer")
        parts, joint, source = generate(job, root, task)
        if "split" in job:
            if job["split"] != "dowels" or "mesh" not in job:
                raise ValueError("Automatic dowels require a single metric mesh")
            from .joints import split

            parts, joint = split(parts[0])
        report["source_hash"] = token
        report.update(source=source, generation_seconds=time.perf_counter() - start)
        palette = job.get(
            "colors", ["#238E97", "#F49954", "#55699E", "#55699E"][: len(parts)]
        )
        if len(palette) != len(parts):
            raise ValueError("Set one hex color per part")
        if job.get("expected_mm") and len(parts) > 1:
            raise ValueError("Use expected_mm only with single parts")
        best = None
        for attempt in range(3):
            work = task / f"pass-{attempt}"
            work.mkdir()
            attempt_log = {"pass": attempt, "checks": []}
            report["attempts"].append(attempt_log)
            # Never override user-specified layers or reduce walls to improve a score.
            h = layer if not attempt or "layer" in job else 0.20
            profile = dict(
                material=material,
                layer=h,
                infill=15 if not attempt else 12,
                nozzle_mm=0.4,
                walls=3,
                bed_mm=[256] * 3,
            )
            attempt_log["profile"] = profile
            checked_at = time.perf_counter()
            states = []
            for part in parts:
                log = {}
                attempt_log["checks"].append(log)
                states.append(prepare(part, attempt, log, job.get("expected_mm")))
            sig = signature([p.mesh for p in parts])
            duplicate, nearest = compare(out, identifier, source["design"], sig)
            if duplicate:
                report.update(status="duplicate", duplicate_of=duplicate)
                break
            attempt_log.update(
                inspection_seconds=time.perf_counter() - checked_at,
                export_seconds=0,
                slice_seconds=0,
            )
            assembled = []
            plates = []
            for part, state, color in zip(parts, states, palette):
                orientation = state["orientation"]
                checkpoint = time.perf_counter()
                mesh, verification = plate(part, orientation["up"], work / part.name)
                state.update(export=verification, color=color)
                assembled.append(mesh)
                attempt_log["export_seconds"] += time.perf_counter() - checkpoint
                checkpoint = time.perf_counter()
                result = slice_plate(
                    work / part.name / "model.3mf",
                    orientation["dimensions_mm"],
                    material,
                    h,
                    profile["infill"],
                )
                if result["status"] == "sliced" and result["triangles"] != len(
                    mesh.faces
                ):
                    result = dict(
                        status="failed", error="Slicer altered triangle count"
                    )
                plates.append(result)
                attempt_log["slice_seconds"] += time.perf_counter() - checkpoint
            checkpoint = time.perf_counter()
            fit = assembly(parts, assembled, palette, joint, work)
            attempt_log["export_seconds"] += time.perf_counter() - checkpoint
            slicing = summarize(plates)
            attempt_log["slicing"] = slicing
            if slicing["status"] == "failed":
                if attempt == 2 and best is None:
                    raise ValueError("Slicing failed after retries")
                continue
            checkpoint = time.perf_counter()
            views = render(assembled, palette, work, joint, job.get("detail"))
            attempt_log["render_seconds"] = time.perf_counter() - checkpoint
            points = score(states, views, slicing, nearest)
            attempt_log["score"] = points
            candidate = dict(
                parts=states,
                joint=fit,
                signature=sig,
                profile=profile,
                slicing=slicing,
                assembled_mm=np.ptp(
                    np.vstack([m.bounds for m in assembled]), axis=0
                ).tolist(),
                renders=views,
                score=points,
                selected_pass=attempt,
            )
            if best is None or points["total"] > best["score"]["total"]:
                best = candidate
            # Commit under the same lock as the last novelty check. A newly
            # finished similar job can still send this one back for optimization.
            with FileLock(str(out / ".index.lock")):
                duplicate, nearest = compare(out, identifier, source["design"], sig)
                if duplicate:
                    report.update(status="duplicate", duplicate_of=duplicate)
                    break
                best["score"] = score(
                    best["parts"], best["renders"], best["slicing"], nearest
                )
                scored = best["score"]["total"] >= 85
                unavailable = slicing["status"] == "not_run"
                if not scored and attempt < (1 if unavailable else 2):
                    continue
                report.update(best)
                if unavailable:
                    report.update(status="unverified", reason="Slicer not run")
                elif scored:
                    report.update(status="review")
                    draft(job, report, task)
                else:
                    report.update(
                        status="failed", reason="Score below 85 after optimization"
                    )
                    break
                selected = task / f"pass-{best['selected_pass']}"
                for file in selected.iterdir():
                    file.rename(task / file.name)
                return finish(task, out, report, start)
        if report["status"] == "failed" and "reason" not in report:
            report.update(reason="Optimization exhausted without an acceptable result")
    except Exception as exc:
        report.update(
            status="failed", error=str(exc), traceback=traceback.format_exc(limit=5)
        )
    return finish(task, out, report, start)


def finish(task, out, report, start):
    import hashlib

    for folder in task.glob("pass-*"):
        shutil.rmtree(folder)
    if report["status"] not in ("review", "unverified"):
        for path in task.iterdir():
            if path.name != "job.json":
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
    if sys.platform.startswith("linux"):
        import resource

        report["worker_peak_rss_kib"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss
    report.update(
        seconds=time.perf_counter() - start,
        rss_end_bytes=psutil.Process().memory_info().rss,
    )
    report["artifacts"] = {
        p.relative_to(task).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in task.rglob("*")
        if p.is_file()
    }
    write(task / "report.json", report)
    dest = out / report["id"]
    if dest.exists():
        archive = out / ".history"
        archive.mkdir(exist_ok=True)
        dest.rename(archive / (report["id"] + "-" + str(time.time_ns())))
    task.rename(dest)
    return report["status"]
