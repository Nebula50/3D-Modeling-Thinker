"""Export named, pre-aligned binary STL regions as one colored 3MF assembly."""

import argparse
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

import lib3mf
import numpy as np

from dimensional_precision import DEFAULT_PRECISION_MM, precision_mm


TRIANGLE = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


def read_mesh(path):
    with path.open("rb") as stream:
        header = stream.read(84)
        if len(header) != 84:
            raise ValueError(f"{path.name}: incomplete STL header")
        count = struct.unpack_from("<I", header, 80)[0]
        if not count or path.stat().st_size != 84 + 50 * count:
            raise ValueError(f"{path.name}: expected a nonempty binary STL")
        points = np.fromfile(stream, dtype=TRIANGLE)["vertices"]
    if not np.isfinite(points).all():
        raise ValueError(f"{path.name}: nonfinite coordinates")
    a, b, c = points.transpose(1, 0, 2).astype(np.float64)
    cross = np.cross(b - a, c - a)
    if np.any(np.all(cross == 0, axis=1)):
        raise ValueError(f"{path.name}: degenerate triangles")
    if np.einsum("ij,ij->", a - a[0], np.cross(b - a[0], c - a[0])) <= 0:
        raise ValueError(f"{path.name}: mesh must have positive oriented volume")
    vertices, indices = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    return vertices, indices.reshape(-1, 3)


def parse_color(value):
    if not isinstance(value, str) or re.fullmatch(r"#[0-9A-Fa-f]{6}", value) is None:
        raise ValueError("Colors must be in #RRGGBB format")
    return value.upper()


def read_parts(spec, mode):
    description = json.loads(spec.read_text())
    if not isinstance(description, dict):
        raise ValueError("JSON root must be an object")
    parts = description.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("JSON requires a nonempty parts array")
    uniform = parse_color(description.get("uniform_color")) if mode == "uniform" else None
    names = set()
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("Every part must be a JSON object")
        name, source = part.get("name"), part.get("stl")
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            raise ValueError("Every part requires a distinct, nonempty name")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{name}: missing STL path")
        names.add(name.strip())
        yield name.strip(), spec.parent / source, uniform or parse_color(part.get("color"))


def assignment_snapshot(model):
    """Read mesh color assignments independently of resource ID allocation."""
    assignments = {}
    geometry = {}
    meshes = model.GetMeshObjects()
    while meshes.MoveNext():
        mesh = meshes.GetCurrentMeshObject()
        group_id, property_id, has_property = mesh.GetObjectLevelProperty()
        if not has_property or mesh.GetName() in assignments:
            raise ValueError("Every exported region must have a unique name and a color")
        color = model.GetBaseMaterialGroupByID(group_id).GetDisplayColor(property_id)
        assignments[mesh.GetName()] = f"#{color.Red:02X}{color.Green:02X}{color.Blue:02X}"
        geometry[mesh.GetName()] = (mesh.GetVertexCount(), mesh.GetTriangleCount())
    return assignments, geometry


def export(spec, output, mode, tolerance_mm=DEFAULT_PRECISION_MM, verification=None):
    target = precision_mm(tolerance_mm)
    wrapper = lib3mf.get_wrapper()
    model = wrapper.CreateModel()
    model.SetUnit(lib3mf.ModelUnit.MilliMeter)
    group = model.AddBaseMaterialGroup()
    assembly = model.AddComponentsObject()
    assembly.SetName("Colored model")
    identity = wrapper.GetIdentityTransform()
    palette = {}
    expected = {}
    source_vertices = {}

    for name, path, color in read_parts(spec, mode):
        vertices, triangles = read_mesh(path)
        mesh = model.AddMeshObject()
        mesh.SetName(name)
        mesh.SetGeometry([lib3mf.Position(tuple(point)) for point in vertices.tolist()],
                         [lib3mf.Triangle(tuple(face)) for face in triangles.tolist()])
        if not mesh.IsManifoldAndOriented():
            raise ValueError(f"{name}: expected a closed manifold region with consistent winding")
        if color not in palette:
            rgba = wrapper.RGBAToColor(*(int(color[i:i + 2], 16) for i in (1, 3, 5)), 255)
            palette[color] = group.AddMaterial(color, rgba)
        mesh.SetObjectLevelProperty(group.GetResourceID(), palette[color])
        assembly.AddComponent(mesh, identity)
        expected[name] = color
        source_vertices[name] = vertices

    model.AddBuildItem(assembly, identity)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / output.name
        model.QueryWriter("3mf").WriteToFile(str(draft))
        reopened = wrapper.CreateModel()
        reopened.QueryReader("3mf").ReadFromFile(str(draft))
        stored_assignments, stored_geometry = assignment_snapshot(reopened)
        _, original_geometry = assignment_snapshot(model)
        if stored_assignments != expected or stored_geometry != original_geometry:
            raise ValueError("Reopened 3MF has different names, colors, or mesh counts")
        verification_result = {}
        objects = reopened.GetMeshObjects()
        while objects.MoveNext():
            part = objects.GetCurrentMeshObject()
            name = part.GetName()
            original = source_vertices[name].astype(np.float64)
            actual = np.asarray([point.Coordinates[:] for point in part.GetVertices()], np.float64)
            vertex_error = float(np.linalg.norm(actual - original, axis=1).max())
            extent_error = float(np.max(np.abs(np.ptp(actual, axis=0) - np.ptp(original, axis=0))))
            if not np.isfinite(actual).all() or max(vertex_error, extent_error) > target:
                raise ValueError(f"{name}: 3MF coordinate or dimension change exceeds {target:.9g} mm")
            verification_result[name] = {"max_vertex_shift_mm": vertex_error,
                                         "max_extent_error_mm": extent_error}
        items = reopened.GetBuildItems()
        if not items.MoveNext():
            raise ValueError("Reopened 3MF has no build item")
        component_root = items.GetCurrent().GetObjectResource()
        reopened_assembly = reopened.GetComponentsObjectByID(component_root.GetResourceID())
        if reopened_assembly.GetComponentCount() != len(expected) or items.MoveNext():
            raise ValueError("Reopened 3MF does not contain one complete color assembly")
        draft.replace(output)
    if verification is not None:
        verification.update(target_mm=target, input="binary STL", parts=verification_result)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="JSON with named STL regions and colors")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", required=True, choices=("uniform", "multi"))
    parser.add_argument("--precision-mm", type=float, default=DEFAULT_PRECISION_MM,
                        help="Maximum allowed numeric change on 3MF reimport, in mm")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".3mf":
        parser.error("output must end in .3mf")
    try:
        verification = {}
        colors = export(args.spec, args.output, args.mode, args.precision_mm, verification)
    except (OSError, ValueError, lib3mf.ELib3MFException) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"output": str(args.output), "colors": colors, "precision": verification}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
