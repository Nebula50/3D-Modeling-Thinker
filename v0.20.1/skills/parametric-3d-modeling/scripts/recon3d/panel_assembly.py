"""Fit named NURBS panels in a shared frame and assemble their verified surfaces."""

import argparse
import copy
from graphlib import CycleError, TopologicalSorter
import json
from pathlib import Path
import tempfile

import numpy as np

from dimensional_precision import DEFAULT_PRECISION_MM, precision_mm

from . import util
from .camera import Camera
from .fender import load_patch, run_fender
from .mesh import Mesh, PROV_NAMES, load_mesh, save_mesh
from .render import preview_camera, rasterize, shade
from .surfaces import continuity


def _read_object(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def _panel_inputs(config, root):
    panels = config.get("panels")
    if not isinstance(panels, list) or not panels or len(panels) > 24:
        raise ValueError("An assembly needs one to 24 named panels")
    jobs = {}
    registered = {}
    for panel in panels:
        if not isinstance(panel, dict) or not isinstance(panel.get("name"), str):
            raise ValueError("Each panel needs a name and a project JSON file")
        name, path = panel["name"].strip(), panel.get("project")
        if not name or name in jobs or not isinstance(path, str) or not path:
            raise ValueError("Panel names must be distinct and project paths must be present")
        source = (root / path).resolve()
        job = _read_object(source)
        views = job.get("views")
        if (not isinstance(views, list) or not views or any(
                not isinstance(view, dict) or not (view.get("camera") or view.get("landmarks"))
                for view in views)):
            raise ValueError(f"{name}: each panel view needs a camera or landmarks in the common world frame")
        for view in views:
            if "camera" not in view:
                continue
            photo = (source.parent / view["photo"]).resolve()
            camera = {key: value for key, value in view["camera"].items() if key != "name"}
            if photo in registered and camera != registered[photo]:
                raise ValueError(f"{name}: the same photo has conflicting registered cameras across panels")
            registered[photo] = camera
        jobs[name] = (source, job)
    units = {job.get("scene_units", "relative") for _, job in jobs.values()}
    if len(units) != 1 or next(iter(units)) not in {"mm", "relative"}:
        raise ValueError("All panels must share the same scene_units and world frame")
    return jobs, next(iter(units))


def _build_order(jobs, seams):
    if not isinstance(seams, list):
        raise ValueError("seams must be an array of directed panel connections")
    graph = TopologicalSorter()
    by_panel = {name: {} for name in jobs}
    assigned = set()
    for name in jobs:
        graph.add(name)
    for connection in seams:
        if not isinstance(connection, dict):
            raise ValueError("Each seam must describe a panel and a fixed neighbor")
        name, fixed = connection.get("panel"), connection.get("fixed_panel")
        side, order = connection.get("side"), connection.get("order")
        if (not isinstance(name, str) or not isinstance(fixed, str) or name not in jobs
                or fixed not in jobs or name == fixed or side not in ("start", "end")
                or type(order) is not int or order not in (0, 1, 2)):
            raise ValueError("A seam needs two different panel names, side start/end and order 0, 1 or 2")
        other = "end" if side == "start" else "start"
        endpoints = {(name, side), (fixed, other)}
        if endpoints & assigned:
            raise ValueError("Connect each panel edge to at most one neighboring edge")
        if side in (jobs[name][1].get("seams") or {}):
            raise ValueError(f"{name}: {side} has an existing seam constraint")
        assigned.update(endpoints)
        by_panel[name][side] = (fixed, order)
        graph.add(name, fixed)
    try:
        return list(graph.static_order()), by_panel
    except CycleError as error:
        raise ValueError("The fixed-panel dependencies form a cycle") from error


def _resolve_paths(job, original_root):
    job = copy.deepcopy(job)

    def convert(item, keys):
        for key in keys:
            if isinstance(item.get(key), str):
                item[key] = str((original_root / item[key]).resolve())

    convert(job, ("surface",))
    for spec in (job.get("seams") or {}).values():
        convert(spec, ("surface",))
    for view in job["views"]:
        convert(view, ("photo", "mask", "confidence"))
        convert(view.get("parts") or {}, ("labels", "model"))
        convert(view.get("depth") or {}, ("array", "model"))
    return job


def _merge_meshes(meshes, units):
    vertices, faces, provenance, parts, colors = [], [], [], [], []
    palette = np.array([[87, 130, 180], [188, 135, 80], [95, 169, 147],
                        [161, 130, 180], [178, 179, 110], [218, 125, 139]], dtype=np.uint8)
    offset = 0
    for part, mesh in enumerate(meshes.values()):
        vertices.append(mesh.v)
        faces.append(mesh.f + offset)
        provenance.append(mesh.face_prov)
        parts.append(np.full(mesh.n_faces, part, np.int32))
        colors.append(mesh.face_rgb if mesh.face_rgb is not None else
                      np.broadcast_to(palette[part % len(palette)], (mesh.n_faces, 3)))
        offset += mesh.n_vertices
    return Mesh(np.concatenate(vertices), np.concatenate(faces), np.concatenate(provenance),
                np.concatenate(parts), np.concatenate(colors), name="Panel assembly", units=units,
                part_names=dict(enumerate(meshes)))


def _verify_mesh(path, original):
    mesh = load_mesh(path)
    if (mesh.units != original.units or mesh.part_names != original.part_names
            or not all(np.array_equal(getattr(mesh, key), getattr(original, key))
                       for key in ("v", "f", "face_part", "face_prov", "face_rgb"))):
        raise ValueError("The panel mesh changed during NPZ round trip")
    report = mesh.quality()
    if any(report[k] for k in ("nonmanifold_edges", "inconsistent_edges", "degenerate_faces")):
        raise ValueError("The assembled visual mesh has invalid triangles or edge incidence")
    rendered = rasterize(mesh, preview_camera(mesh))
    if not rendered.mask.any():
        raise ValueError("The reopened assembly did not produce visible geometry")
    util.save_image(path.parent / "assembly-preview.png", shade(mesh, rendered))
    return report


def _measure_seams(patches, by_panel, tolerances):
    checks = []
    for name, connections in by_panel.items():
        for side, (fixed, order) in connections.items():
            left, right = (fixed, name) if side == "start" else (name, fixed)
            metrics = continuity(patches[left], patches[right], samples=81)
            passed = (metrics["g0_max_gap"] <= tolerances["position"]
                      and (order < 1 or metrics["g1_max_normal_deg"] <= tolerances["normal"])
                      and (order < 2 or metrics["g2_max_curvature_difference"] <= tolerances["curvature"]))
            checks.append({"panel": name, "side": side, "fixed_panel": fixed,
                           "requested_order": order, "sample_count": 81,
                           "passed": bool(passed), **metrics})
    return checks


def _tolerances(config, units, mesh):
    screen = config.get("seam_tolerances", {})
    if not isinstance(screen, dict) or set(screen) - {"position", "normal", "curvature"}:
        raise ValueError("seam_tolerances accepts position, normal and curvature")
    extent = np.linalg.norm(np.ptp(mesh.bounds, axis=0))
    values = {"position": DEFAULT_PRECISION_MM if units == "mm" else max(1e-9, extent * 1e-6),
              "normal": .1, "curvature": 1e-5, **screen}
    if any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0
           for value in values.values()):
        raise ValueError("Seam tolerances must be finite and positive")
    return values


def _step_surface(patch, tolerance):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.Geom import Geom_BSplineSurface
    from OCP.gp import gp_Pnt
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal, TColStd_Array2OfReal

    def axis(knots):
        values, counts = np.unique(knots, return_counts=True)
        knots = TColStd_Array1OfReal(1, len(values))
        mults = TColStd_Array1OfInteger(1, len(values))
        for index, (value, count) in enumerate(zip(values, counts), 1):
            knots.SetValue(index, float(value))
            mults.SetValue(index, int(count))
        return knots, mults

    nu, nv = patch.weights.shape
    poles = TColgp_Array2OfPnt(1, nu, 1, nv)
    weights = TColStd_Array2OfReal(1, nu, 1, nv)
    for (i, j), weight in np.ndenumerate(patch.weights):
        poles.SetValue(i + 1, j + 1, gp_Pnt(*patch.control[i, j]))
        weights.SetValue(i + 1, j + 1, float(weight))
    (uk, um), (vk, vm) = (axis(knots) for knots in patch.knots)
    surface = Geom_BSplineSurface(poles, weights, uk, vk, um, vm,
                                 int(patch.degree[0]), int(patch.degree[1]), False, False)
    face = BRepBuilderAPI_MakeFace(surface, tolerance)
    if not face.IsDone():
        raise ValueError("OpenCASCADE could not build a NURBS face")
    return face.Face()


def _step_roundtrip(draft, patches, precision):
    try:
        import cadquery as cq
        from OCP.BRepBndLib import BRepBndLib
        from OCP.Bnd import Bnd_Box
    except ImportError as error:
        raise ValueError("CadQuery and OpenCASCADE are required for an open-surface STEP export") from error

    def bounds(shape):
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape.wrapped, box, False, False)
        return np.asarray(box.Get())

    tolerance = min(1e-7, precision * .1)
    faces = [cq.Face(_step_surface(patch, tolerance)) for patch in patches.values()]
    shape = cq.Compound.makeCompound(faces)
    if not shape.isValid():
        raise ValueError("The CAD kernel found an invalid surface in the assembly")
    path = draft / "panel-assembly.step"
    cq.exporters.export(shape, str(path), exportType="STEP")
    shapes = cq.importers.importStep(str(path)).vals()
    reopened = cq.Compound.makeCompound(shapes)
    if not reopened.isValid() or len(reopened.Faces()) != len(faces) or reopened.Solids():
        raise ValueError("STEP round trip did not preserve the set of valid open faces")
    area, reopened_area = shape.Area(), reopened.Area()
    deviation = float(np.max(np.abs(bounds(shape) - bounds(reopened))))
    relative_area_error = abs(area - reopened_area) / max(area, 1e-15)
    if deviation > precision or relative_area_error > 1e-5:
        raise ValueError("STEP round trip exceeded the bounds or surface area tolerance")
    return {"file": path.name, "valid": True, "faces": len(faces), "solids": 0, "units": "mm",
            "source_area_mm2": area, "reopened_area_mm2": reopened_area,
            "relative_area_error": relative_area_error, "max_bounds_deviation_mm": deviation}


def _reference_previews(camera_reports, mesh, destination):
    rendered = []
    for index, (key, camera) in enumerate(camera_reports.items(), 1):
        render = rasterize(mesh, Camera(**camera))
        if render.mask.any():
            filename = f"assembly-view-{index:02}.png"
            util.save_image(destination / filename, shade(mesh, render))
            rendered.append({"photo": str(key), "file": filename,
                             "visible_pixels": int(render.mask.sum())})
    return rendered


def run_panel_assembly(project, destination):
    """Fit the directed panel projects and atomically write an open surface assembly."""
    project, destination = Path(project).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError("Choose a new panel assembly output directory")
    config = _read_object(project)
    jobs, units = _panel_inputs(config, project.parent)
    order, by_panel = _build_order(jobs, config.get("seams", []))
    step = config.get("export_step", False)
    if not isinstance(step, bool):
        raise ValueError("export_step must be true or false")
    if step and units != "mm":
        raise ValueError("An open-surface STEP export needs a millimeter world frame")
    precision = precision_mm(config.get("precision_mm", DEFAULT_PRECISION_MM))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".panels-", dir=destination.parent) as temp:
        staging = Path(temp)
        draft = staging / "result"
        (draft / "panels").mkdir(parents=True)
        meshes, patches, reports, cameras = {}, {}, {}, {}
        # The fixed patch is fully fit before a dependent patch locks its seam rows.
        for index, name in enumerate(order, 1):
            original, job = jobs[name]
            staged = _resolve_paths(job, original.parent)
            for side, (fixed, constraint) in by_panel[name].items():
                staged.setdefault("seams", {})[side] = {"surface": str(reports[fixed]["path"] /
                                                                     "fender-surface.npz"),
                                                        "order": constraint}
            work = staging / f"panel-{index:02}.json"
            work.write_text(util.dumps(staged), encoding="utf-8")
            output = draft / "panels" / f"{index:02}"
            try:
                result = run_fender(work, output)
            except (ValueError, KeyError, OSError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
            meshes[name] = load_mesh(output / "fender-mesh.npz")
            patches[name] = load_patch(output / "fender-surface.npz")
            reports[name] = {"path": output, "result": result}
            for view, camera in zip(staged["views"], result["calibration"].get("cameras", [])):
                cameras.setdefault(Path(view["photo"]), camera["world_to_camera"])
        assembly = _merge_meshes(meshes, units)
        mesh_path = draft / "panel-assembly.npz"
        save_mesh(mesh_path, assembly)
        quality = _verify_mesh(mesh_path, assembly)
        previews = _reference_previews(cameras, load_mesh(mesh_path), draft)
        thresholds = _tolerances(config, units, assembly)
        seams = _measure_seams(patches, by_panel, thresholds)
        step_report = _step_roundtrip(draft, patches, precision) if step else None
        parts = []
        for name, entry in reports.items():
            result, output = entry["result"], entry["path"]
            mesh = meshes[name]
            parts.append({"name": name, "directory": output.relative_to(draft).as_posix(),
                          "faces": mesh.n_faces, "best_objective": result["best_objective"],
                          "views": result["views"], "feedback": result["feedback"],
                          "provenance": {label: int(np.count_nonzero(mesh.face_prov == code))
                                         for code, label in PROV_NAMES.items()}})
        report = {"units": units, "geometry": quality, "seams": seams, "seam_tolerances": thresholds,
                  "all_requested_seams_passed": bool(seams) and all(seam["passed"] for seam in seams),
                  "panels": parts, "reference_views": previews,
                  "cad_step_roundtrip": step_report,
                  "mesh_construction": "separate open panel meshes in the common frame",
                  "physical_accuracy": "unverified"}
        (draft / "report.json").write_text(util.dumps(report) + "\n", encoding="utf-8")
        draft.rename(destination)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = run_panel_assembly(args.project, args.output)
    print(util.dumps({"output": args.output, "panels": len(report["panels"]),
                      "all_requested_seams_passed": report["all_requested_seams_passed"]}))


if __name__ == "__main__":
    main()
