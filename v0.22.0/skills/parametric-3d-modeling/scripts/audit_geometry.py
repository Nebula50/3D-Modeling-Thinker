"""Audit geometry, export a verified print shell, or run the CAD round-trip regression."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import tempfile
from xml.etree import ElementTree
from zipfile import BadZipFile

import numpy as np

from cad_operations import make_primitives, modify, verify
from dimensional_precision import DEFAULT_PRECISION_MM, precision_mm
from recon3d.mesh import load_mesh
from recon3d.printing import self_intersection_screen
from recon3d.util import optional


class ValidationError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("; ".join(report["issues"]) or report["status"])


def _cadquery():
    cq = optional("cadquery")
    if cq is None:
        raise ValueError("Install CadQuery with OpenCASCADE to audit STEP geometry")
    return cq


def _step_metrics(shape, component_names):
    result = verify(shape, "STEP")
    surfaces = Counter(face.geomType() for face in shape.Faces())
    result["surface_count"] = sum(surfaces.values())
    result["surface_types"] = dict(sorted(surfaces.items()))
    result["component_names"] = component_names
    return result


def _components(assembly):
    return sorted(name for name, node in assembly.traverse() if node.obj is not None)


def _read_step(path):
    cq = _cadquery()
    try:
        assembly = cq.Assembly.importStep(str(path))
    except (ValueError, RuntimeError):
        shapes = cq.importers.importStep(str(path)).vals()
        if not shapes:
            raise ValueError("The STEP file contains no shape")
        return cq.Compound.makeCompound(shapes), None
    return assembly.toCompound(), _components(assembly)


def _dimension_check(report, dimensions, nominal, unit, tolerance):
    if nominal is None:
        return
    nominal = np.asarray(nominal, dtype=float)
    if nominal.shape != (3,) or not np.isfinite(nominal).all() or np.any(nominal <= 0):
        raise ValueError("Nominal dimensions must be three finite positive millimetre lengths")
    if unit != "mm":
        report["issues"].append("Confirm millimetre units before checking nominal dimensions")
        if report["status"] == "passed":
            report["status"] = "blocked"
        return
    error = np.abs(np.asarray(dimensions, dtype=float) - nominal)
    report["nominal_dimensions_mm"] = nominal.tolist()
    report["dimension_errors_mm"] = error.tolist()
    report["tolerance_mm"] = tolerance
    if np.max(error) > tolerance:
        report["issues"].append("The geometry exceeds nominal dimension tolerance")
        report["status"] = "failed"


def _triangle_checks(mesh, purpose):
    quality = mesh.quality()
    static_issues = []
    if not mesh.n_faces:
        static_issues.append("The mesh has no triangles")
    if quality["degenerate_faces"]:
        static_issues.append("The mesh contains degenerate triangles")
    if purpose != "print":
        return quality, {"status": "failed" if static_issues else "passed", "issues": static_issues}

    if not quality["closed_edge_manifold"]:
        static_issues.append("The mesh must have closed, consistently wound manifold edges")
    if quality["signed_volume"] <= 0:
        static_issues.append("Closed print geometry must have positive signed volume")
    if static_issues:
        return quality, {"status": "failed", "issues": static_issues}

    open3d = optional("open3d")
    if open3d is None:
        intersection = self_intersection_screen(mesh)
        quality.update(self_intersection_screen=intersection,
                       intersection_method="bounded SciPy nonadjacent-triangle screen")
        if intersection:
            return quality, {"status": "failed", "issues": ["The mesh has intersecting triangles"]}
        return quality, {"status": "blocked",
                         "issues": ["Print verification needs Open3D for vertex manifoldness and self-intersection"]}

    surface = open3d.geometry.TriangleMesh(
        open3d.utility.Vector3dVector(mesh.v),
        open3d.utility.Vector3iVector(mesh.f.astype(np.int32)))
    # Open3D's is_watertight repeats these three checks.
    vertex_manifold = bool(surface.is_vertex_manifold())
    edge_manifold = bool(surface.is_edge_manifold(allow_boundary_edges=False))
    intersecting = bool(surface.is_self_intersecting())
    quality.update(intersection_method="Open3D", vertex_manifold=vertex_manifold,
                   edge_manifold=edge_manifold, self_intersection=intersecting,
                   orientable=bool(surface.is_orientable()),
                   watertight=vertex_manifold and edge_manifold and not intersecting)
    if not quality["vertex_manifold"]:
        static_issues.append("The mesh has a non-manifold vertex")
    if quality["self_intersection"]:
        static_issues.append("The mesh has intersecting triangles")
    if not quality["orientable"]:
        static_issues.append("The mesh is not orientable")
    if not quality["edge_manifold"]:
        static_issues.append("Open3D found open or non-manifold edges")
    return quality, {"status": "failed" if static_issues else "passed", "issues": static_issues}


def _transform_rows(transform):
    result = [list(row) for row in transform.Fields]
    if not np.isfinite(result).all():
        raise ValueError("3MF contains a nonfinite transform")
    return result


def _resources(iterator):
    while iterator.MoveNext():
        yield iterator.GetCurrent()


def _three_mf_metadata(path):
    """Report retained 3MF placements and resource assignments using the native reader."""
    lib = optional("lib3mf")
    if lib is None:
        return {"status": "blocked", "reason": "Install lib3mf for the 3MF resource audit"}

    wrapper = lib.get_wrapper()
    model = wrapper.CreateModel()
    try:
        model.QueryReader("3mf").ReadFromFile(str(path))
        names = {obj.GetResourceID(): obj.GetName() for obj in _resources(model.GetObjects())}
        assets = []
        for mesh in _resources(model.GetMeshObjects()):
            group_id, slot_id, assigned = mesh.GetObjectLevelProperty()
            material = None
            if assigned and model.GetPropertyTypeByID(group_id) == lib.PropertyType.BaseMaterial:
                group = model.GetBaseMaterialGroupByID(group_id)
                rgba = group.GetDisplayColor(slot_id)
                material = {"slot": group.GetName(slot_id),
                            "rgba": [rgba.Red, rgba.Green, rgba.Blue, rgba.Alpha]}
            assets.append({"name": mesh.GetName(), "triangles": mesh.GetTriangleCount(),
                           "object_property": [group_id, slot_id] if assigned else None,
                           "base_material": material})
        builds = [{"name": names[item.GetObjectResourceID()],
                   "transform": _transform_rows(item.GetObjectTransform())}
                  for item in _resources(model.GetBuildItems())]
        assemblies = []
        for assembly in _resources(model.GetComponentsObjects()):
            children = []
            for index in range(assembly.GetComponentCount()):
                component = assembly.GetComponent(index)
                children.append({"name": names[component.GetObjectResourceID()],
                                 "transform": _transform_rows(component.GetTransform())})
            assemblies.append({"name": assembly.GetName(), "components": children})
        materials = []
        for group in _resources(model.GetBaseMaterialGroups()):
            slots = []
            for slot in group.GetAllPropertyIDs():
                rgba = group.GetDisplayColor(slot)
                slots.append({"id": slot, "name": group.GetName(slot),
                              "rgba": [rgba.Red, rgba.Green, rgba.Blue, rgba.Alpha]})
            materials.append({"id": group.GetResourceID(), "slots": slots})
        return {"status": "passed", "scope": "native read, base materials and placements",
                "unit": lib.ModelUnit(model.GetUnit()).name, "meshes": assets,
                "base_material_groups": materials, "build": builds, "assemblies": assemblies}
    except lib.ELib3MFException as error:
        return {"status": "failed", "reason": str(error)}


def inspect_geometry(path, *, purpose="visual", assume_mm=False, nominal_mm=None,
                     tolerance=DEFAULT_PRECISION_MM):
    path = Path(path)
    tolerance = precision_mm(tolerance)
    extension = path.suffix.casefold()
    if purpose not in {"visual", "print"}:
        raise ValueError("Purpose must be visual or print")
    report = {"file": str(path), "format": extension[1:].upper(), "purpose": purpose,
              "physical_fit": "unverified", "status": "passed", "issues": []}

    if extension in {".step", ".stp"}:
        if purpose == "print":
            raise ValueError("Use export-stl to create and check a printable mesh from STEP")
        shape, names = _read_step(path)
        report.update(units="mm", geometry=_step_metrics(shape, names))
        _dimension_check(report, report["geometry"]["bounds_mm"], nominal_mm, "mm", tolerance)
        return report

    mesh = load_mesh(path)
    if extension in {".obj", ".stl"}:
        units = "mm" if assume_mm else "unspecified"
    elif extension == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            units = mesh.units if "units" in archive.files else "unspecified"
        if units == "unspecified" and assume_mm:
            units = "mm"
    else:
        units = mesh.units
    quality, status = _triangle_checks(mesh, purpose)
    report.update(units=units, geometry=quality, **status)
    if purpose == "print" and units != "mm":
        report["issues"].append("Print checks require millimetre units")
        if report["status"] == "passed":
            report["status"] = "blocked"
    _dimension_check(report, quality["dimensions"], nominal_mm, units, tolerance)
    if mesh.face_rgb is not None:
        colors = np.unique(mesh.face_rgb, axis=0)
        report["colors_rgb"] = colors.tolist()
    if extension == ".3mf":
        report["attributes"] = _three_mf_metadata(path)
        if report["attributes"]["status"] == "failed":
            report["issues"].append("The native 3MF validator rejected the package")
            report["status"] = "failed"
    return report


def _checked_stl(shape, destination, tolerance):
    """Export a new file only after reimport passes the manufacturing geometry gate."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = verify(shape, "print source")
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".stl-audit-") as tmp:
        draft = Path(tmp) / destination.name
        from surface_mesh import tessellate
        from recon3d.mesh import Mesh, STL_TRIANGLE

        v, f, fidelity = tessellate(shape, source, dimension_mm=tolerance)
        records = np.zeros(len(f), dtype=STL_TRIANGLE)
        records["v"] = v[f]
        records["n"] = Mesh(v,f).face_normals()
        with draft.open("xb") as stream:
            stream.write(bytes(80) + len(f).to_bytes(4, "little"))
            records.tofile(stream)
        check = load_mesh(draft)
        shift = float(np.linalg.norm(check.v[check.f] - v[f], axis=2).max())
        if shift > tolerance:
            raise ValueError("Binary STL lost precision on a local feature")
        report = inspect_geometry(draft, purpose="print", assume_mm=True,
                                  nominal_mm=source["bounds_mm"], tolerance=tolerance)
        report["file"] = str(destination)
        report.update(fidelity=fidelity, max_vertex_displacement_mm=shift)
        if report["status"] != "passed":
            raise ValidationError(report)
        report["source_brep_volume_mm3"] = source["volume_mm3"]
        report["abs_tessellated_volume_difference_mm3"] = abs(
            source["volume_mm3"] - report["geometry"]["signed_volume"])
        os.link(draft, destination)
    return report


def export_print_stl(step, output, tolerance=DEFAULT_PRECISION_MM):
    """Fuse valid STEP solids into one body and gate the resulting STL."""
    output = Path(output)
    if output.suffix.casefold() != ".stl":
        raise ValueError("Choose an STL output path")
    shape, _ = _read_step(Path(step))
    verify(shape, "STEP before union")
    solids = shape.Solids()
    fused = solids[0] if len(solids) == 1 else solids[0].fuse(*solids[1:]).clean()
    if len(fused.Solids()) != 1:
        raise ValueError("The Boolean union did not produce one connected printable solid")
    report = _checked_stl(fused, output, precision_mm(tolerance))
    report["union"] = {"solids_before": len(solids), "solids_after": 1}
    return report


def _through_holes(shape, height):
    from OCP.BRepAdaptor import BRepAdaptor_Surface

    result = []
    for face in shape.Faces():
        if face.geomType() != "CYLINDER":
            continue
        model = BRepAdaptor_Surface(face.wrapped, True)
        cylinder = model.Cylinder()
        axis = cylinder.Axis()
        if abs(axis.Direction().Z()) < .999999 or face.BoundingBox().zlen < height - 1e-5:
            continue
        point = axis.Location()
        result.append([point.X(), point.Y(), 2 * cylinder.Radius()])
    return sorted(result)


def _test_plate(width):
    cq = _cadquery()
    depth, height, pitch = 50, 20, 44
    shape = make_primitives(cq, "box", {"size": [width, depth, height]})
    steps = [verify(shape, "box")]
    operations = [
        ("fillet", {"edges": "vertical", "size": 3}),
        ("chamfer", {"edges": "top", "size": 1}),
        ("hole", {"center": [0, 0], "diameter": 12}),
    ]
    # A two-element linear pattern of through cuts with pitch 44 mm.
    operations.extend(("hole", {"center": [-pitch / 2 + i * pitch, 0], "diameter": 5}) for i in range(2))
    for index, (operation, params) in enumerate(operations, 1):
        shape = modify(cq, operation, {"input": "active", **params}, {"active": shape})
        steps.append(verify(shape, f"{index} {operation}"))
    expected = [[-pitch / 2, 0, 5], [0, 0, 12], [pitch / 2, 0, 5]]
    return shape, steps, expected


def _cad_roundtrip(shape, path, width, expected_holes, tolerance):
    from cadquery.occ_impl.exporters.assembly import exportAssembly

    cq = _cadquery()
    assembly = cq.Assembly(name=path.stem).add(shape, name="reference-plate")
    before = _step_metrics(shape, _components(assembly))
    if not exportAssembly(assembly, str(path)):
        raise ValueError("OpenCASCADE STEP export failed")
    reopened, names = _read_step(path)
    after = _step_metrics(reopened, names)
    corner_error = max(abs(a - b) for key in ("min_corner_mm", "max_corner_mm")
                       for a, b in zip(before[key], after[key]))
    volume_error = abs(before["volume_mm3"] - after["volume_mm3"])
    holes = _through_holes(reopened, 20)
    if (after["solids"] != 1 or after["component_names"] != before["component_names"]
            or before["surface_types"] != after["surface_types"] or corner_error > tolerance
            or not math.isclose(before["volume_mm3"], after["volume_mm3"], rel_tol=1e-8, abs_tol=1e-8)
            or not np.allclose(after["bounds_mm"], [width, 50, 20], rtol=0, atol=tolerance)
            or np.shape(holes) != np.shape(expected_holes)
            or not np.allclose(holes, expected_holes, rtol=0, atol=tolerance)):
        raise ValueError(f"{path.name} did not preserve the checked STEP geometry and assembly labels")
    return {"status": "passed", "source": before, "reimport": after, "bbox_abs_error_mm": corner_error,
            "volume_abs_error_mm3": volume_error, "through_holes_x_y_diameter_mm": holes}


def _color_roundtrip(stl_paths, destination, tolerance):
    lib = optional("lib3mf")
    if lib is None:
        return {"status": "blocked", "reason": "Install lib3mf for the colored 3MF regression"}

    wrapper = lib.get_wrapper()
    model = wrapper.CreateModel()
    model.SetUnit(lib.ModelUnit.MilliMeter)
    group = model.AddBaseMaterialGroup()
    assembly = model.AddComponentsObject()
    assembly.SetName("regression-plates")
    expected = {}
    component_poses = {}
    for index, (mesh_path, rgb) in enumerate(zip(stl_paths, ([220, 48, 37], [26, 108, 196]))):
        source = load_mesh(mesh_path)
        name = f"plate-{index + 1}"
        obj = model.AddMeshObject()
        obj.SetName(name)
        obj.SetGeometry([lib.Position(tuple(v)) for v in source.v.tolist()],
                        [lib.Triangle(tuple(f)) for f in source.f.tolist()])
        slot = group.AddMaterial(name, wrapper.RGBAToColor(*rgb, 255))
        obj.SetObjectLevelProperty(group.GetResourceID(), slot)
        transform = wrapper.GetIdentityTransform()
        transform.Fields[3][1] = 65 * index
        assembly.AddComponent(obj, transform)
        expected[name] = rgb + [255]
        component_poses[name] = _transform_rows(transform)
    model.AddBuildItem(assembly, wrapper.GetIdentityTransform())
    model.QueryWriter("3mf").WriteToFile(str(destination))
    report = inspect_geometry(destination, purpose="print", nominal_mm=[100, 115, 20],
                              tolerance=tolerance)
    if report["status"] != "passed":
        raise ValidationError(report)
    attrs = report["attributes"]
    verified_colors = {mesh["name"]: mesh["base_material"]["rgba"] for mesh in attrs["meshes"]}
    placements = {child["name"]: child["transform"] for child in attrs["assemblies"][0]["components"]}
    if (attrs["unit"] != "MilliMeter" or verified_colors != expected or placements != component_poses
            or len(attrs["build"]) != 1 or attrs["build"][0]["name"] != "regression-plates"):
        raise ValueError("Reopened 3MF differs in units, material assignments or assembly placement")
    report["attribute_roundtrip"] = "passed"
    return report


def regression(destination, tolerance=DEFAULT_PRECISION_MM):
    """Build both parameter states and verify their STEP, STL and colored 3MF files."""
    destination = Path(destination).resolve()
    tolerance = precision_mm(tolerance)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    summary = {"status": "passed", "tolerance_mm": tolerance,
               "physical_fit": "unverified", "revisions": []}
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".regression-") as tmp:
        staged = Path(tmp) / "job"
        staged.mkdir()
        stl_paths = []
        for width in (80, 100):
            shape, steps, expected = _test_plate(width)
            step_path = staged / f"plate-{width}.step"
            stl_path = step_path.with_suffix(".stl")
            step = _cad_roundtrip(shape, step_path, width, expected, tolerance)
            try:
                stl = _checked_stl(shape, stl_path, tolerance)
            except ValidationError as error:
                if error.report["status"] != "blocked":
                    raise
                stl = error.report
                summary["status"] = "partial"
            else:
                stl_paths.append(stl_path)
            stl["file"] = stl_path.name if stl["status"] == "passed" else None
            summary["revisions"].append({"width_mm": width, "steps": steps, "step": step, "stl": stl})
        if len(stl_paths) == 2:
            summary["3mf"] = _color_roundtrip(stl_paths, staged / "plates.3mf", tolerance)
            if summary["3mf"]["status"] == "passed":
                summary["3mf"]["file"] = "plates.3mf"
            else:
                summary["status"] = "partial"
        else:
            summary["3mf"] = {"status": "blocked", "reason": "The STL verification did not complete"}
        (staged / "audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
        staged.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Inspect STEP, STL, triangle OBJ, 3MF or mesh NPZ")
    inspect.add_argument("file", type=Path)
    inspect.add_argument("--purpose", choices=("visual", "print"), default="visual")
    inspect.add_argument("--assume-mm", action="store_true", help="Confirm unitless STL/OBJ uses mm")
    inspect.add_argument("--dimensions-mm", nargs=3, type=float, metavar=("X", "Y", "Z"))
    export = commands.add_parser("export-stl", help="Fuse STEP and write an STL after print geometry checks")
    export.add_argument("step", type=Path)
    export.add_argument("output", type=Path)
    suite = commands.add_parser("regression", help="Build and check the two standard CAD parameter states")
    suite.add_argument("output", type=Path)
    for command in (inspect, export, suite):
        command.add_argument("--precision-mm", type=float, default=DEFAULT_PRECISION_MM)
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            report = inspect_geometry(args.file, purpose=args.purpose, assume_mm=args.assume_mm,
                                      nominal_mm=args.dimensions_mm, tolerance=args.precision_mm)
        elif args.command == "export-stl":
            report = export_print_stl(args.step, args.output, args.precision_mm)
        else:
            report = regression(args.output, args.precision_mm)
    except ValidationError as error:
        report = error.report
    except (OSError, ValueError, RuntimeError, BadZipFile, ElementTree.ParseError) as error:
        print(json.dumps({"status": "error", "operation": args.command,
                          "issues": [str(error)]}, indent=2))
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return {"passed": 0, "failed": 1, "blocked": 3, "partial": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
