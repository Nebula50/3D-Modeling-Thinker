"""Run up to thirty independent jobs per UTC day in one persistent spool."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time

from filelock import FileLock
import psutil

from . import VERSION
from .slicer import discover, digest, profiles


def capacity():
    cpu = os.cpu_count() or 1
    free = psutil.virtual_memory().available
    cgroup = Path("/sys/fs/cgroup")
    try:
        count, period = (cgroup / "cpu.max").read_text().split()
        if count != "max":
            cpu = min(cpu, max(1, int(count) // int(period)))
        maximum = (cgroup / "memory.max").read_text().strip()
        if maximum != "max":
            free = min(free, int(maximum))
    except OSError:
        pass
    return max(1, min(4, cpu, int(free / (2.25 * 2**30))))


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key_for(job, root):
    files = {}
    for key in ("mesh", "drawing", "photo", "cad", "step", "recon"):
        if key in job:
            files[key] = filehash(root / job[key])
    for i, view in enumerate(job.get("views", [])):
        for field in ("photo", "mask", "depth"):
            if field in view:
                files[f"{i}-{field}"] = filehash(root / view[field])
    for key in ("depth_model", "mask"):
        if key in job.get("parameters", {}):
            files[key] = filehash(root / job["parameters"][key])
    cli, folder = discover()
    engine = None
    if cli and folder:
        stat = Path(cli).stat()
        engine = [
            cli,
            stat.st_size,
            stat.st_mtime_ns,
            digest(
                profiles(folder, job.get("material", "PLA"), job.get("layer", 0.16), 15)
            ),
        ]
    code = {
        p.name: filehash(p)
        for p in Path(__file__).parent.iterdir()
        if p.suffix in (".py", ".tsv")
    }
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    code.update(
        {p.relative_to(scripts).as_posix(): filehash(p) for p in scripts.rglob("*.py")}
    )
    return digest([VERSION, code, job, files, engine])


def cached(dest, token):
    try:
        report = json.loads((dest / "report.json").read_text(encoding="utf8"))
        return (
            report["status"] in ("review", "unverified")
            and report["cache_key"] == token
            and bool(report["artifacts"])
            and all(
                filehash(dest / file) == expected
                for file, expected in report["artifacts"].items()
            )
        )
    except (OSError, ValueError, KeyError):
        return False


def batch(manifest, out, workers):
    from .pipeline import run, write

    jobs = json.loads(manifest.read_text(encoding="utf8"))
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= 30:
        raise ValueError("Supply 1–30 jobs")
    ids = [j["id"] for j in jobs]
    if len(set(i.lower() for i in ids)) != len(ids) or not all(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", i) for i in ids
    ):
        raise ValueError("Use distinct safe job IDs")
    out.mkdir(parents=True, exist_ok=True)
    root = manifest.resolve().parent
    started = time.perf_counter()
    with FileLock(str(out / ".queue.lock"), timeout=0):
        ledger = out / "queue.json"
        state = json.loads(ledger.read_text()) if ledger.exists() else {}
        today = datetime.now(timezone.utc).date().isoformat()
        day = state.setdefault(today, {})
        pending = []
        results = {}
        for job in jobs:
            name = job["id"]
            try:
                token = key_for(job, root)
                if "recon" not in job and cached(out / name, token):
                    old = json.loads((out / name / "report.json").read_text())
                    results[name] = (
                        "cached" if old["status"] == "review" else "unverified"
                    )
                    if name in day:
                        day[name]["status"] = old["status"]
                    continue
            except Exception:
                token = None
            if (
                name in day
                and day[name]["job"] != job
                and day[name]["status"] == "review"
            ):
                raise ValueError(
                    f"{name} already completed today. Use a distinct identifier."
                )
            if (out / name).exists() and not (out / name / "report.json").is_file():
                raise ValueError(f"{name} collides with existing unrelated output")
            day[name] = dict(key=token, status="queued", job=job, root=str(root))
            pending.append((job, token))
        if len(day) > 30:
            raise ValueError("Daily spool capacity reached (30 UTC)")
        write(ledger, state)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(run, job, root, out, token): job["id"]
                for job, token in pending
            }
            for f in as_completed(futures):
                name = futures[f]
                try:
                    result = f.result()
                except Exception as exc:
                    result = "interrupted"
                    day[name]["failure"] = str(exc)
                results[name] = day[name]["status"] = result
                write(ledger, state)
                print(name, result, flush=True)
        summary = dict(
            results=results, workers=workers, seconds=time.perf_counter() - started
        )
        write(out / "batch.json", summary)
        return summary


def main():
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=capacity())
    args = p.parse_args()
    if args.workers < 1:
        p.error("Positive worker count required")
    report = batch(args.manifest, args.output.resolve(), min(args.workers, capacity()))
    print(json.dumps(report))
    return int(any(v not in ("review", "cached") for v in report["results"].values()))


if __name__ == "__main__":
    sys.exit(main())
