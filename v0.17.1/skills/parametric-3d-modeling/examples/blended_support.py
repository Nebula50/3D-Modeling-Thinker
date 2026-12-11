"""Generate reference solids with a sharp joint, a fillet, or a continuous loft."""

import argparse
from pathlib import Path

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface


def stepped_body():
    base = cq.Workplane("XY").circle(16).extrude(4)
    boss = cq.Workplane("XY").workplane(offset=4).circle(6.3).extrude(17)
    return base.union(boss).val()


def rounded_body(radius_mm):
    body = stepped_body()
    # The fused body has one concave seam and two convex circular rim edges.
    edges = [edge for edge in body.Edges()
             if edge.geomType() == "CIRCLE" and edge.Center().z > 0.1]
    if len(edges) != 3:
        raise ValueError(f"Expected three blend edges, found {len(edges)}")
    return body.fillet(radius_mm, edges)


def sculpted_body():
    # Height, X radius, Y radius. A gradual change creates the shoulder itself.
    profiles = [
        (0.0, 15.5, 15.0),
        (1.3, 16.0, 15.4),
        (3.3, 15.8, 15.0),
        (6.0, 12.5, 11.6),
        (10.0, 8.7, 7.9),
        (15.0, 6.8, 6.3),
        (19.5, 6.6, 6.1),
        (21.0, 5.9, 5.5),
    ]
    sections = cq.Workplane("XY")
    previous_height = 0
    for height, x_radius, y_radius in profiles:
        sections = sections.workplane(offset=height - previous_height).ellipse(x_radius, y_radius)
        previous_height = height
    return sections.loft(combine=False, ruled=False).val()


def export_and_check(shape, bore_mm, output):
    cutter = cq.Workplane("XY").workplane(offset=-1).circle(bore_mm / 2).extrude(23).val()
    part = shape.cut(cutter)
    if len(part.Solids()) != 1 or not part.isValid():
        raise ValueError("The part must contain one valid solid")
    if part.Volume() >= shape.Volume():
        raise ValueError("Bore did not remove material")

    step = output.with_suffix(".step")
    stl = output.with_suffix(".stl")
    cq.exporters.export(part, str(step))
    reopened = cq.importers.importStep(str(step)).val()
    if len(reopened.Solids()) != 1 or not reopened.isValid():
        raise ValueError(f"{step.name} did not reopen as one valid solid")
    cylinder_radii = [BRepAdaptor_Surface(face.wrapped).Cylinder().Radius()
                      for face in reopened.Faces() if face.geomType() == "CYLINDER"]
    if not any(abs(2 * radius - bore_mm) < 1e-6 for radius in cylinder_radii):
        raise ValueError(f"Could not verify the {bore_mm} mm bore in {step.name}")
    cq.exporters.export(reopened, str(stl), tolerance=0.03, angularTolerance=0.15)
    print(f"{output.name}: one valid solid after STEP reimport, bore {bore_mm:g} mm.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--bore-mm", type=float, default=4.8)
    parser.add_argument("--fillet-mm", type=float, default=1.6)
    args = parser.parse_args()
    if not 0 < args.bore_mm <= 8:
        parser.error("--bore-mm must be greater than 0 and at most 8")
    if not 0 < args.fillet_mm <= 2:
        parser.error("--fillet-mm must be greater than 0 and at most 2")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    for name, body in (("ostra-hrana", stepped_body()),
                       ("zaobleny-spoj", rounded_body(args.fillet_mm)),
                       ("plynuly-tvar", sculpted_body())):
        export_and_check(body, args.bore_mm, args.output_directory / name)


if __name__ == "__main__":
    main()
