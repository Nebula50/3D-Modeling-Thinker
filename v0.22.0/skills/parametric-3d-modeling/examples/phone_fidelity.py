"""Generate a private, approximate handset study and a STEP production manifest.

Source for nominal dimensions: Apple, iPhone 14 Pro Dimensional Drawings, sheet 1.
No logo, electronics, internal structure or fit certification. The corner interpolation,
edge transitions, sensor steps and blind openings are illustrative design choices.
"""

import argparse
import json
from pathlib import Path

import cadquery as cq

SOURCE = "https://developer.apple.com/download/files/accessories/dimensional-drawings/iphone-14-pro.pdf"
WIDTH, LENGTH, BODY = 71.45, 147.46, 7.85
RADIUS = 15.61 / 2
LENSES = [(14.28, 14.28), (14.28, 33.52), (32.12, 23.90)]


def back(x, y, z):
    return cq.Workplane("XY", origin=(x, LENGTH - y, z))


def housing():
    # Symmetric degree-7 Bezier fitted to the corner stations on sheet 1.
    # Three collinear controls at each end give zero curvature on the rails.
    # Monotone controls keep the entire contour inside the nominal envelope.
    a, b, c, d = 12.0, 8.50310265, 4.88401674, 0.32155025
    controls = [(17.32, 0), (a, 0), (b, 0), (c, d), (d, c), (0, b), (0, a), (0, 17.32)]
    w, h = WIDTH, LENGTH
    path = cq.Workplane("XY").moveTo(17.32, h)
    for i, reflect in enumerate(
        (
            lambda x, y: (x, h - y),
            lambda x, y: (y, x),
            lambda x, y: (w - x, y),
            lambda x, y: (w - y, h - x),
        )
    ):
        points = [reflect(x, y) for x, y in controls]
        if i:
            path = path.lineTo(*points[0])
        path = path.bezier(points[1:], includeCurrent=True)
    body = path.close().extrude(BODY)
    return body.faces(">Z or <Z").edges().chamfer(0.42)


def handset():
    body = housing()
    # Shallow screen indicator. The front lies flat on the bed.
    body = body.cut(
        back(WIDTH / 2, 8.10, -1).slot2D(20.69, 6.07).slot2D(19.49, 4.87).extrude(1.24)
    )
    # Controls, mirrored horizontally in rear view.
    for side, y, length, reach in (
        (1, 31.14, 5.92, 0.6),
        (1, 44.59, 11.8, 0.45),
        (1, 58.79, 11.8, 0.45),
        (-1, 55.54, 18.3, 0.45),
    ):
        plane = cq.Workplane(
            "YZ", origin=(WIDTH - 0.3 if side == 1 else 0.3, LENGTH - y, 3.92)
        )
        key = plane.slot2D(length, 2.45).extrude(side * (reach + 0.3))
        body = body.union(key.faces(">X" if side == 1 else "<X").edges().chamfer(0.14))
    # Bottom detail. Pockets are blind and intentionally omit contacts.
    bottom = cq.Workplane("XZ", origin=(0, -0.5, 3.85))
    body = body.cut(bottom.center(WIDTH / 2, 0).slot2D(8.7, 2.85).extrude(-3.65))
    for group, radius, depth in (
        ([19.11, 21.32, 23.53, 48.32, 50.53, 52.74, 54.95, 57.16], 0.65, 2.15),
        ([29.33, 42.12], 0.70, 0.9),
    ):
        body = body.cut(
            bottom.pushPoints([(x, 0) for x in group]).circle(radius).extrude(-depth)
        )
    island = (
        back(23.155, 23.90, BODY - 0.12)
        .box(41.93, 43.42, 2.12, centered=(True, True, False))
        .edges("|Z")
        .fillet(12.6)
        .faces(">Z")
        .edges()
        .chamfer(1.38)
    )
    body = body.union(island)
    for x, y in LENSES:
        # Distinct shoulder, broad rim and recessed glass with a second optical step.
        section = [
            (0, 1.8),
            (RADIUS, 1.8),
            (RADIUS, 3.94),
            (RADIUS - 0.24, 4.18),
            (6.6, 4.18),
            (6.44, 4.02),
            (6.44, 3.79),
            (4.05, 3.79),
            (3.75, 3.51),
            (0, 3.51),
        ]
        ring = (
            cq.Workplane("XZ", origin=(x, LENGTH - y, BODY))
            .polyline(section)
            .close()
            .revolve()
        )
        body = body.union(ring)
    for x, y, r, depth in [
        (32.12, 10.32, 3.45, 0.32),
        (32.12, 37.48, 3.65, 0.52),
        (37.91, 33.98, 0.62, 0.84),
    ]:
        body = body.cut(back(x, y, BODY + 2 - depth).circle(r).extrude(depth + 0.2))
    return body.clean()


def main(folder):
    folder.mkdir(parents=True, exist_ok=False)
    phone = handset()
    cq.exporters.export(phone, str(folder / "handset.step"))
    job = dict(
        id="handset",
        step="handset.step",
        colors=["#72879E"],
        expected_mm=dict(x=72.50, y=LENGTH, z=12.03),
        layer=0.12,
        detail=dict(center_mm=[22, LENGTH - 22, 10.1], width_mm=49),
        title="Handset surface study • private reference",
        sources=[SOURCE, "Illustrative geometry, rights not cleared for publication."],
        en="Exterior study using iPhone 14 Pro dimensions. Partial, inferred features. No fit certification.",
        sk="Skúšobná maketa podľa rozmerov iPhonu 14 Pro. Niektoré detaily sú odvodené. Presnosť osadenia nebola overená.",
    )
    (folder / "jobs.json").write_text(
        json.dumps([job], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
