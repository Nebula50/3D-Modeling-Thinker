"""Run Bambu Studio against final 3MF files in disposable, job-local directories."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

LAYERS = {0.12: "0.12mm Fine", 0.16: "0.16mm Optimal", 0.20: "0.20mm Standard"}
FILAMENT = {"PLA": "Bambu PLA Basic", "PETG": "Bambu PETG HF"}


def discover():
    cli = shutil.which(os.getenv("BAMBU_STUDIO", "bambu-studio"))
    if not cli:
        return None, None
    root = Path(cli).resolve().parent
    choices = (
        [Path(os.environ["BBL_PROFILES"])]
        if "BBL_PROFILES" in os.environ
        else [
            p / "resources/profiles/BBL"
            for p in (root, root.parent, root.parent / "share/BambuStudio")
        ]
    )
    return cli, next((p.resolve() for p in choices if (p / "machine").is_dir()), None)


def resolve(folder, name, stack=()):
    # CLI reads individual preset values but may silently ignore ancestors and templates.
    if name in stack or len(stack) > 16 or Path(name).name != name:
        raise ValueError(f"Bad profile dependency {name}")
    src = json.loads((folder / (name + ".json")).read_text(encoding="utf-8-sig"))
    bases = [src.pop("inherits")] if src.get("inherits") else []
    result = {}
    for item in bases + src.pop("include", []):
        result.update(resolve(folder, item, (*stack, name)))
    return result | src


def profiles(folder, material, layer, infill):
    machine = resolve(folder / "machine", "Bambu Lab P1S 0.4 nozzle")
    process = resolve(folder / "process", LAYERS[layer] + " @BBL X1C")
    filament = resolve(folder / "filament", FILAMENT[material] + " @BBL P1S 0.4 nozzle")
    process.update(
        enable_support="1",
        wall_loops="3",
        sparse_infill_density=f"{infill}%",
        curr_bed_type="Textured PEI Plate",
    )
    return {"machine": machine, "process": process, "filament": filament}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def read_gcode(path, material, layer, infill):
    # Positive relative E on depositing moves only, excluding prime, travel and retractions.
    settings = {}
    layers = None
    grams = None
    version = None
    support = False
    support_mm = 0.0
    relative = False
    features = set()
    with path.open(encoding="utf8", errors="replace") as stream:
        for line in stream:
            if line.startswith("; "):
                key, sep, value = line[2:].partition(" = ")
                if sep:
                    settings[key] = value.strip()
                if line.startswith("; BambuStudio "):
                    version = line.strip()[2:]
                elif line.startswith("; total layer number:"):
                    layers = int(line.split(":")[1])
                elif line.startswith("; total filament weight [g]"):
                    grams = float(line.split(":")[1])
                elif line.startswith("; FEATURE:"):
                    feature = line.split(":", 1)[1].strip()
                    features.add(feature)
                    support = feature.lower().startswith("support")
            elif line.startswith(("M82", "M83")):
                relative = line.startswith("M83")
            elif (
                support
                and line.startswith(("G1 ", "G2 ", "G3 "))
                and " E" in line
                and (" X" in line or " Y" in line)
            ):
                if not relative:
                    raise ValueError("Unsupported absolute E in support toolpaths")
                support_mm += max(
                    0.0, float(line.partition(";")[0].split(" E")[1].split()[0])
                )
    expected = {
        "printer_model": "Bambu Lab P1S",
        "nozzle_diameter": "0.4",
        "printable_area": "0x0,256x0,256x256,0x256",
        "filament_type": material,
        "wall_loops": "3",
        "sparse_infill_density": f"{infill}%",
        "enable_support": "1",
    }
    for key, value in expected.items():
        if settings.get(key) != value:
            raise ValueError(
                f"Unexpected G-code {key} {settings.get(key)} (expected {value})"
            )
    if (
        float(settings["layer_height"]) != layer
        or not version
        or not layers
        or not grams
        or not math.isfinite(grams)
        or grams <= 0
    ):
        raise ValueError("Incomplete G-code metrics or wrong layer height")
    density = float(settings["filament_density"])
    diameter = float(settings["filament_diameter"])
    if not (0 < density < 3 and diameter == 1.75):
        raise ValueError("Invalid material profile")
    support_g = (
        support_mm * math.pi * (diameter / 2) ** 2 * density / 1000
        if "Outer wall" in features
        else None
    )
    return dict(
        slicer=version,
        layers=layers,
        grams=grams,
        support_g=support_g,
        height_limit_mm=float(settings["printable_height"]),
        features=sorted(features),
    )


def slice_plate(path, dims, material, layer, infill):
    cli, folder = discover()
    if not cli or not folder:
        return dict(
            status="not_run", reason="Bambu Studio CLI or BBL profiles unavailable"
        )
    try:
        presets = profiles(folder, material, layer, infill)
        with TemporaryDirectory() as name:
            work = Path(name)
            for key, config in presets.items():
                (work / f"{key}.json").write_text(json.dumps(config))
            cmd = [
                cli,
                "--datadir",
                str(work / "settings"),
                "--debug",
                "2",
                "--load-settings",
                "machine.json;process.json",
                "--load-filaments",
                "filament.json",
                "--slice",
                "0",
                "--orient",
                "0",
                "--arrange",
                "0",
                "--info",
                "--outputdir",
                name,
                str(path.resolve()),
            ]
            run = subprocess.run(cmd, cwd=work, capture_output=True, timeout=360)
            log = (run.stdout + run.stderr).decode(errors="replace")
            if run.returncode or not (work / "result.json").exists():
                raise ValueError(f"CLI exit {run.returncode}: {log[-2000:]}")
            data = json.loads((work / "result.json").read_text())
            if data["return_code"] != 0 or len(data["sliced_plates"]) != 1:
                raise ValueError(
                    data.get("error_string", "Expected one plate per part")
                )
            plate = data["sliced_plates"][0]
            info = dict(re.findall(r"^([a-z_]+) = +([^\r\n]+)", log, re.MULTILINE))
            actual = [float(info[f"size_{k}"]) for k in "xyz"]
            if (
                info.get("manifold") != "yes"
                or int(info["number_of_parts"]) != 1
                or int(info["number_of_facets"]) != plate["triangle_count"]
            ):
                raise ValueError(
                    f"3MF import failed manifold, part or triangle check: {info}"
                )
            if any(abs(x - y) > 0.01 for x, y in zip(actual, dims)):
                raise ValueError(f"3MF import changed dimensions: {actual}")
            report = read_gcode(work / "plate_1.gcode", material, layer, infill)
            if (
                not all(math.isfinite(x) and x > 0 for x in actual)
                or actual[2] > report["height_limit_mm"] + 0.001
                or not 0 < plate["total_predication"] < 1e8
            ):
                raise ValueError("Invalid print time or preset height exceeded")
            if (
                report["support_g"] is None
                or not math.isfinite(report["support_g"])
                or report["support_g"] > report["grams"] + 0.02
            ):
                raise ValueError("Cannot verify support extrusion")
            return dict(
                status="sliced",
                seconds=plate["total_predication"],
                imported_mm=actual,
                profile_sha256=digest(presets),
                warnings=plate.get("warning_message", ""),
                triangles=plate["triangle_count"],
                **report,
            )
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        subprocess.TimeoutExpired,
    ) as exc:
        return dict(status="failed", error=str(exc))


def summarize(plates):
    status = (
        "failed"
        if any(p["status"] == "failed" for p in plates)
        else ("sliced" if all(p["status"] == "sliced" for p in plates) else "not_run")
    )
    totals = {
        key: sum(p[key] for p in plates) if status == "sliced" else None
        for key in ("seconds", "grams", "support_g", "layers")
    }
    return dict(
        status=status,
        details=plates,
        plate_count=len(plates) if status == "sliced" else None,
        **totals,
    )
