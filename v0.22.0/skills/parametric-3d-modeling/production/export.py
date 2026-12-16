"""Reopen all formats. Separate plate geometry from assembly coordinates."""

import json
import numpy as np


from cad_operations import verify
from export_color_3mf import export
from recon3d.normals import corners
from recon3d.mesh import write_3mf, load_mesh
from .quality import native, oriented, topology, triangle_mesh


def step(shape, path):
    import cadquery as cq

    def inspect(body):
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        data = verify(body, path.stem)
        # Adaptive integration matters for many trimmed curved surfaces.
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(body.wrapped, props, 1e-9, True)
        data["volume_mm3"] = props.Mass()
        return data

    before = inspect(shape)
    cq.exporters.export(shape, str(path))
    after = inspect(cq.importers.importStep(str(path)).val())
    delta = max(
        abs(a - b)
        for key in ("min_corner_mm", "max_corner_mm")
        for a, b in zip(before[key], after[key])
    )
    if (
        after["solids"] != 1
        or abs(after["volume_mm3"] / before["volume_mm3"] - 1) > 1e-6
        or delta > 0.001
    ):
        raise ValueError(f"STEP round trip failed: {before}, {after}")
    return dict(extent_corner_error_mm=delta, **after)


def write_obj(mesh, path):
    # OBJ has distinct indices for positions and normals. Share the actual vertices.
    table, indices = corners(mesh.vertices, mesh.faces, mesh.face_normals)
    with path.open("w", encoding="ascii") as output:
        np.savetxt(output, mesh.vertices, fmt="v %.17g %.17g %.17g")
        np.savetxt(output, table, fmt="vn %.10g %.10g %.10g")
        records = np.stack((mesh.faces, indices), axis=-1).reshape(-1, 6) + 1
        np.savetxt(output, records, fmt="f %d//%d %d//%d %d//%d")


def verify_transfer(placed, check, tolerance=0.00005):
    # The STL and OBJ writers emit faces in source order. A bounds-only check
    # would miss a dent, swapped winding or rounded-off internal feature.
    if check.faces.shape != placed.faces.shape:
        raise ValueError("Triangle count changed during export")
    peak = 0.0
    for start in range(0, len(placed.faces), 32768):
        sl = slice(start, start + 32768)
        delta = check.vertices[check.faces[sl]] - placed.vertices[placed.faces[sl]]
        if not np.isfinite(delta).all():
            raise ValueError("Invalid exported coordinates")
        peak = max(peak, float(np.linalg.norm(delta, axis=2).max()))
    if peak > tolerance:
        raise ValueError("Local distortion in exported triangles")
    return peak


def plate(part, up, folder):
    folder.mkdir()
    placed, transform = oriented(part.mesh, up)
    report = dict(name=part.name, source_to_print=transform.tolist())
    data = native(placed)
    data.name = part.name
    reopened = triangle_mesh(write_3mf(folder / "model.3mf", data))
    # RECON3D checks every vertex and triangle for exact equality on 3MF reload.
    report["3mf_exact"] = True
    for ext in ("stl", "obj"):
        path = folder / f"model.{ext}"
        if ext == "obj":
            write_obj(placed, path)
        else:
            placed.export(path)
        check = triangle_mesh(load_mesh(path))
        report[ext + "_max_displacement_mm"] = verify_transfer(placed, check)
        delta = float(np.max(abs(check.bounds - placed.bounds)))
        if (
            not check.is_volume
            or len(check.faces) != len(placed.faces)
            or delta > 0.001
            or abs(check.volume / placed.volume - 1) > 0.0001
        ):
            raise ValueError(f"{ext} round trip failed")
        if ext == "stl" and not topology(check)["valid"]:
            raise ValueError("Invalid STL after float32 conversion")
        report[ext + "_corner_error_mm"] = delta
    if part.shape is not None:
        report["step_in_assembly_frame"] = step(part.shape, folder / "design.step")
    return reopened.apply_transform(np.linalg.inv(transform)), report


def fit(meshes, joint):
    """Probe the assembled radial gap along 96 rays through the engaged section."""
    male = joint["male"]
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    directions = np.column_stack((np.cos(a), np.sin(a), np.zeros_like(a)))
    start = directions * (joint["radius_mm"] - 0.5)
    start[:, 2] = joint["sample_z_mm"]
    radii = []
    for mesh in meshes:
        loc, ix, _ = mesh.ray.intersects_location(
            start, directions, multiple_hits=False
        )
        if len(ix) != len(a):
            raise ValueError("Missing engagement surface")
        radii.append(np.linalg.norm(loc[np.argsort(ix), :2], axis=1))
    gap = radii[1 - male] - radii[male]
    if (
        abs(radii[male] - joint["radius_mm"]).max() > 0.02
        or abs(gap - joint["radial_clearance_mm"]).max() > 0.02
    ):
        raise ValueError("Joint clearance out of tolerance")
    return joint | dict(
        min_radial_mm=float(gap.min()), max_radial_mm=float(gap.max()), samples=len(gap)
    )


def assembly(parts, meshes, colors, joint, folder):
    from tempfile import TemporaryDirectory

    if len(parts) == 1:
        return None
    if joint["type"] == "dowels":
        from .joints import check_dowels

        info = check_dowels(meshes, joint)
    else:
        info = fit(meshes, joint)
        overlap = parts[0].shape.intersect(parts[1].shape).Volume()
        if overlap > 1e-6:
            raise ValueError("Assembled CAD interference")
        info["interference_mm3"] = overlap
    with TemporaryDirectory() as work:
        from pathlib import Path

        spec = Path(work) / "assembly.json"
        entries = []
        for part, mesh, color in zip(parts, meshes, colors):
            path = spec.with_name(part.name + ".stl")
            mesh.export(path)
            entries.append(dict(name=part.name, stl=path.name, color=color))
        spec.write_text(json.dumps(dict(parts=entries)))
        verification = {}
        export(spec, folder / "assembly.3mf", "multi", verification=verification)
        info["color_reimport"] = verification
    return info
