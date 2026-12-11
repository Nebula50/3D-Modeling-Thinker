"""Look up Fusion commands and execute supported solid operations using CadQuery."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import math
import unicodedata
from tempfile import TemporaryDirectory

from dimensional_precision import DEFAULT_PRECISION_MM, precision_mm


CATALOG = Path(__file__).resolve().parents[1] / "references" / "fusion-commands.json"
EDGE_SELECTORS = {"vertical": "|Z", "top": ">Z", "bottom": "<Z", "all": None}
MIRROR_PLANES = ("XY", "XZ", "YZ")


def normalize(value):
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(character for character in decomposed if character.isalnum())


def positive(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected a positive finite dimension, got {value!r}")
    return value


def planar_profile(cq, plane, spec):
    profile = cq.Workplane(plane)
    if "rectangle" in spec:
        width, depth = spec["rectangle"]
        return profile.rect(positive(width), positive(depth))
    if "circle" in spec:
        return profile.circle(positive(spec["circle"]) / 2)
    return profile.polyline(spec["polygon"]).close()


def make_primitives(cq, operation, spec):
    if operation == "box":
        return cq.Workplane("XY").box(*map(positive, spec["size"]), centered=(True, True, False)).val()
    if operation == "cylinder":
        return cq.Workplane("XY").circle(positive(spec["diameter"]) / 2).extrude(positive(spec["height"])).val()
    if operation == "sphere":
        return cq.Workplane("XY").sphere(positive(spec["radius"])).val()
    if operation == "torus":
        major, minor = positive(spec["major_radius"]), positive(spec["minor_radius"])
        if major <= minor:
            raise ValueError("Torus major radius must exceed minor radius")
        return cq.Solid.makeTorus(major, minor)
    raise ValueError(f"Operation has no primitive handler: {operation}")


def make_from_profiles(cq, operation, spec):
    if operation == "extrude":
        distance = spec["distance"]
        positive(abs(distance))
        return planar_profile(cq, "XY", spec["profile"]).extrude(distance).val()
    if operation == "revolve":
        angle = positive(spec.get("angle", 360))
        if angle > 360:
            raise ValueError("Revolve angle must be at most 360 degrees")
        return planar_profile(cq, "XZ", spec["profile"]).revolve(angle, (0, 0), (0, 1)).val()
    if operation == "sweep":
        if len(spec["path_xy"]) < 2 or spec["path_xy"][0] != [0, 0]:
            raise ValueError("Sweep requires a planar XY path beginning at [0, 0]")
        _, end = spec["path_xy"][:2]
        ux, uy = end
        length = positive(math.hypot(ux, uy))
        plane = cq.Plane(origin=(0, 0, 0), xDir=(0, 0, 1), normal=(ux / length, uy / length, 0))
        path = cq.Workplane("XY").polyline(spec["path_xy"])
        return planar_profile(cq, plane, spec["profile"]).sweep(path).val()
    if operation == "loft":
        profiles = spec["sections"]
        levels = [item["z"] for item in profiles]
        if len(levels) < 2 or not all(a < b for a, b in zip(levels, levels[1:])):
            raise ValueError("Loft requires at least two sections with strictly increasing z")
        wires = [planar_profile(cq, cq.Plane(origin=(0, 0, section["z"])), section["profile"]).val()
                 for section in profiles]
        return cq.Solid.makeLoft(wires, ruled=spec.get("ruled", False))
    raise ValueError(f"Operation has no profile handler: {operation}")


def modify(cq, operation, spec, bodies):
    source = bodies[spec["input"]]
    if operation == "combine":
        tool = bodies[spec["tool"]]
        method = {"join": source.fuse, "cut": source.cut, "intersect": source.intersect}[spec["mode"]]
        return method(tool).clean()
    if operation in ("fillet", "chamfer"):
        selector = EDGE_SELECTORS[spec["edges"]]
        edges = cq.Workplane("XY").add(source).edges(selector).vals()
        if not edges:
            raise ValueError("Edge selection is empty")
        value = positive(spec["size"])
        if operation == "fillet":
            return source.fillet(value, edges)
        return source.chamfer(value, None, edges)
    if operation == "shell":
        opening = {"top": ">Z", "bottom": "<Z"}[spec.get("open_face", "top")]
        return cq.Workplane("XY").add(source).faces(opening).shell(-positive(spec["thickness"])).val()
    if operation == "move_copy":
        return source.translate(cq.Vector(*spec["offset"]))
    if operation == "mirror":
        plane = spec["plane"]
        if plane not in MIRROR_PLANES:
            raise ValueError("Mirror plane must be XY, XZ, or YZ")
        return source.mirror(plane)
    if operation == "scale":
        return source.scale(positive(spec["factor"]))
    if operation == "hole":
        bounds = source.BoundingBox()
        cutter = (cq.Workplane("XY", origin=(spec["center"][0], spec["center"][1], bounds.zmin - 1))
                  .circle(positive(spec["diameter"]) / 2).extrude(bounds.zlen + 2).val())
        updated = source.cut(cutter).clean()
        if updated.Volume() >= source.Volume():
            raise ValueError("Through-hole cutter did not intersect the input body")
        return updated
    raise ValueError(f"Operation has no modification handler: {operation}")


PRIMITIVES = {"box", "cylinder", "sphere", "torus"}
PROFILE_OPERATIONS = {"extrude", "revolve", "sweep", "loft"}
MODIFICATIONS = {"combine", "fillet", "chamfer", "shell", "move_copy", "mirror", "scale", "hole"}
EXECUTABLE = PRIMITIVES | PROFILE_OPERATIONS | MODIFICATIONS


def resolve(value, parameters):
    if isinstance(value, dict):
        if set(value) == {"param"}:
            return parameters[value["param"]]
        return {key: resolve(entry, parameters) for key, entry in value.items()}
    if isinstance(value, list):
        return [resolve(item, parameters) for item in value]
    return value


def verify(shape, label):
    solid_count = len(shape.Solids())
    volume = shape.Volume()
    if not shape.isValid() or solid_count == 0 or not math.isfinite(volume) or volume <= 0:
        raise ValueError(f"{label} did not produce a valid positive-volume solid")
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    bounds = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape.wrapped, bounds, False, False)
    xmin, ymin, zmin, xmax, ymax, zmax = bounds.Get()
    return {"name": label, "solids": solid_count, "volume_mm3": volume,
            "bounds_mm": [xmax - xmin, ymax - ymin, zmax - zmin],
            "min_corner_mm": [xmin, ymin, zmin], "max_corner_mm": [xmax, ymax, zmax]}


def build(job_path, destination):
    import cadquery as cq

    job = json.loads(job_path.read_text())
    target = precision_mm(job.get("precision_mm", DEFAULT_PRECISION_MM))
    expected_sizes = job.get("expected_dimensions_mm", {})
    if not isinstance(expected_sizes, dict) or set(expected_sizes) - {"x", "y", "z"}:
        raise ValueError("expected_dimensions_mm must map axes x, y or z to nominal millimeter sizes")
    expected_sizes = {axis: positive(value) for axis, value in expected_sizes.items()}
    parameters = job.get("parameters", {})
    if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v)
           for v in parameters.values()):
        raise ValueError("Parameters must be finite numbers")
    bodies, reports = {}, []
    for raw in job["steps"]:
        spec = resolve(raw, parameters)
        name, operation = spec["name"], spec["operation"]
        if not isinstance(name, str) or not name.strip() or name in bodies:
            raise ValueError("Step names must be distinct and nonempty")
        try:
            if operation in PRIMITIVES:
                shape = make_primitives(cq, operation, spec)
            elif operation in PROFILE_OPERATIONS:
                shape = make_from_profiles(cq, operation, spec)
            elif operation in MODIFICATIONS:
                shape = modify(cq, operation, spec, bodies)
            else:
                raise ValueError(f"Unsupported executable operation: {operation}")
            reports.append(verify(shape, name))
            bodies[name] = shape
        except Exception as error:
            raise ValueError(f"Step {name!r} ({operation}): {error}") from error

    final = bodies[job["result"]]
    expected = job.get("expected_solids")
    summary = next(report for report in reports if report["name"] == job["result"])
    if expected is not None and summary["solids"] != expected:
        raise ValueError("Result has a different solid count than requested")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        draft = Path(temp) / destination.name
        cq.exporters.export(final, str(draft), exportType="STEP")
        reopened_shapes = cq.importers.importStep(str(draft)).vals()
        reopened_shape = (reopened_shapes[0] if len(reopened_shapes) == 1
                          else cq.Compound.makeCompound(reopened_shapes))
        reopened = verify(reopened_shape, job["result"])
        if (reopened["solids"] != summary["solids"]
                or not math.isclose(reopened["volume_mm3"], summary["volume_mm3"],
                                    rel_tol=1e-6, abs_tol=1e-7)):
            raise ValueError("Reopened STEP did not preserve solid count and volume")
        corner_error = max(abs(a - b) for key in ("min_corner_mm", "max_corner_mm")
                           for a, b in zip(reopened[key], summary[key]))
        extent_error = max(abs(a - b) for a, b in zip(reopened["bounds_mm"], summary["bounds_mm"]))
        if max(corner_error, extent_error) > target:
            raise ValueError(f"Reopened STEP envelope changed by {max(corner_error, extent_error):.9g} mm, "
                             f"exceeding the {target:.9g} mm target")
        measurements = {}
        for axis, nominal in expected_sizes.items():
            actual = reopened["bounds_mm"]["xyz".index(axis)]
            error = abs(actual - nominal)
            if error > target:
                raise ValueError(f"STEP {axis} extent differs from its nominal size by {error:.9g} mm, "
                                 f"exceeding the {target:.9g} mm target")
            measurements[axis] = {"nominal_mm": nominal, "measured_mm": actual, "abs_error_mm": error}
        from OCP.BRep import BRep_Tool
        from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX

        kernel = max(BRep_Tool.MaxTolerance_s(reopened_shape.wrapped, kind)
                     for kind in (TopAbs_VERTEX, TopAbs_EDGE, TopAbs_FACE))
        draft.replace(destination)
    return {"file": str(destination), "unit": "mm", "steps": reports, "reopened": reopened,
            "precision": {"target_mm": target, "step_envelope_status": "within_target",
                          "max_corner_axis_error_mm": corner_error, "max_extent_error_mm": extent_error,
                          "nominal_dimensions": measurements, "max_kernel_entity_tolerance_mm": kernel,
                          "kernel_entity_tolerances_within_target": kernel <= target}}



ALIASES = {
    "kvader": "box", "valec": "cylinder", "gula": "sphere", "prstenec": "torus",
    "vysunutie": "extrude", "rotacia": "revolve", "tahaniepodrahe": "sweep",
    "prechodmedziprierezmi": "loft", "zaoblenie": "fillet", "skosenie": "chamfer",
    "otvor": "hole", "dutina": "shell", "zrkadlenie": "mirror", "mierka": "scale",
    "presun": "movecopy", "spojenie": "combine",
}


@lru_cache(maxsize=1)
def _catalog_index(path, fingerprint):
    catalog = json.loads(path.read_text())
    return [(normalize(entry["name"]), normalize(entry["group"]), entry) for entry in catalog]


def read_catalog(query):
    stat = CATALOG.stat()
    index = _catalog_index(CATALOG, (stat.st_mtime_ns, stat.st_size))
    if not query:
        return [entry.copy() for _, _, entry in index]
    key = normalize(query)
    if not key:
        return []
    key = ALIASES.get(key, key)
    exact, partial = [], []
    for name, group, entry in index:
        if key == name:
            exact.append(entry.copy())
        elif key in name or key in group:
            partial.append(entry.copy())
    return exact + partial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="List documented commands and workflows")
    action.add_argument("--lookup", metavar="COMMAND", help="Find a command by name or workspace")
    action.add_argument("--build", type=Path, metavar="JOB_JSON", help="Run supported modeling operations")
    from model_tools import PROBES, discover, find_library
    action.add_argument("--tools", choices=tuple(PROBES), help="Discover libraries for one workflow")
    action.add_argument("--library", metavar="PACKAGE", help="Find one Python module or distribution")
    parser.add_argument("--online", action="store_true", help="Also query the exact public PyPI project")
    parser.add_argument("--verify", action="store_true", help="Exercise the first usable candidate for --tools")
    parser.add_argument("--output", type=Path, metavar="MODEL_STEP")
    args = parser.parse_args()
    if args.online and not args.library:
        parser.error("--online requires --library")
    if args.verify and not args.tools:
        parser.error("--verify requires --tools")
    if args.library is not None:
        try:
            result = find_library(args.library, online=args.online)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    if args.tools:
        print(json.dumps(discover(args.tools, args.verify), indent=2, ensure_ascii=False))
        return
    if args.build and (args.output is None or args.output.suffix.lower() not in (".step", ".stp")):
        parser.error("--build requires --output with a .step or .stp extension")
    try:
        result = build(args.build, args.output) if args.build else read_catalog(args.lookup)
    except (OSError, ValueError, ImportError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
