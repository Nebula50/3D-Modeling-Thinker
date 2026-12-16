"""Parametric originals. Coordinates are in the assembled frame, dimensions in mm."""

from math import cos, sin, pi, sqrt
import cadquery as cq

from .design import solid, Part


def plane(x=0, y=0, z=0):
    return cq.Workplane("XY", origin=(x, y, z))


def block(w, d, h, x=0, y=0, z=0, r=0):
    body = plane(x, y, z).box(w, d, h, centered=(True, True, False))
    return body.edges("|Z").fillet(r) if r else body


def disk(r, h, x=0, y=0, z=0):
    return plane(x, y, z).circle(r).extrude(h)


def ring(ro, ri, h, z=0):
    return plane(z=z).circle(ro).circle(ri).extrude(h)


def radial(count, radius):
    for i in range(count):
        a = 2 * pi * i / count
        yield radius * cos(a), radius * sin(a)


def turned(points):
    return cq.Workplane("XZ").polyline(points).close().revolve()


def sideways(points, depth):
    return cq.Workplane("YZ").polyline(points).close().extrude(depth / 2, both=True)


def create(key, params, quality="fine"):
    rest = params.copy()

    def size(name, default, lo, hi):
        val = float(rest.pop(name, default))
        if not lo <= val <= hi:
            raise ValueError(f"{name} must be {lo} to {hi} mm")
        return val

    joint = None
    pair = None
    if key == "cable-comb":
        slot = size("slot", 5, 3, 7)
        a = block(68, 23, 9, r=4)
        for x in (-24, -12, 0, 12, 24):
            a = a.cut(
                disk(slot / 2 + 1, 12, x, -1, -1).union(block(slot, 12, 12, x, -8, -1))
            )
        a = a.edges(">Z").chamfer(0.45)
    elif key == "soap-deck":
        a = block(98, 66, 4, r=12)
        for x in range(-32, 33, 16):
            a = a.cut(plane(x, 0, -1).slot2D(46, 8, 90).extrude(6))
        for x in range(-40, 41, 16):
            a = a.union(block(5, 49, 3, x, 0, 4, r=2).edges(">Z").fillet(1.2))
    elif key == "funnel":
        r = size("throat", 14, 10, 22) / 2
        a = turned(
            [
                (r, 0),
                (r + 2, 0),
                (r + 2, 16),
                (34, 46),
                (34, 50),
                (31.8, 50),
                (31.8, 47),
                (r, 17),
            ]
        )
        a = a.union(ring(36, 33, 2, 48))
    elif key == "desk-tray":
        w = size("width", 110, 85, 180)
        a = block(w, 70, 19, r=9).cut(block(w - 6, 22, 20, 0, -20, 3, r=6))
        for sign in (-1, 1):
            a = a.cut(block(w / 2 - 4.5, 36, 20, sign * (w / 4 + 0.75), 13, 3, r=6))
        a = a.edges(">Z").chamfer(0.45)
    elif key == "bit-rack":
        a = block(62, 46, 15, r=6)
        tools = (
            plane(z=3)
            .pushPoints([(x, y) for x in (-21, -7, 7, 21) for y in (-14, 0, 14)])
            .polygon(6, 6.85 * 2 / sqrt(3))
            .extrude(14)
        )
        a = a.cut(tools).edges(">Z").chamfer(0.55)
    elif key == "sd-file":
        a = block(38, 51, 5, r=4)
        for i in range(5):
            y = (i - 2) * 9
            a = a.union(block(34, 9, 10 + i * 4, 0, y, 4)).cut(
                block(25.5, 3, 10, 0, y, 6 + i * 4)
            )
    elif key == "phone-rest":
        gap = size("gap", 14, 11, 20)
        a = sideways(
            [
                (-26, 0),
                (32, 0),
                (32, 5),
                (gap - 17, 5),
                (gap - 2, 64),
                (gap - 8, 64),
                (gap - 23, 5),
                (-26, 5),
            ],
            62,
        )
        for x in (-21, 21):
            a = a.union(block(19, 5, 14, x, -23.5, r=2))
        a = a.cut(block(18, 19, 10, 0, -22, -1, r=3))
    elif key == "brush-stand":
        a = block(86, 27, 7, 0, -2.5, r=6).cut(block(68, 19, 6, 0, -2, 3, r=4))
        for x in (-38, 38):
            a = a.union(block(6, 22, 55, x, 0, 5, r=2))
        a = a.union(block(82, 22, 6, 0, 0, 58, r=4))
        for x, r in zip((-26, -10, 7, 25), (5, 5.5, 6, 7)):
            a = a.cut(disk(r, 10, x, 0, 57))
    elif key == "key-rail":
        a = block(100, 30, 5, r=7)
        for x in (-41, 41):
            a = a.cut(disk(2.4, 8, x, 6, -1)).cut(disk(4.4, 3, x, 6, 3))
        for x in (-27, 0, 27):
            hook = sideways(
                [(-12, 4), (-12, 22), (1, 22), (1, 17), (-6, 17), (-6, 4)], 9
            )
            a = a.union(hook.translate((x, 0, 0)))
    elif key == "coupler":
        bore = size("bore", 8, 5, 12)
        a = turned(
            [
                (bore / 2, 0),
                (10, 0),
                (11, 1),
                (11, 11),
                (10, 12),
                (10, 24),
                (9, 25),
                (2.2, 25),
                (2.2, 12),
                (bore / 2, 12),
            ]
        )
        for z in (6, 19):
            a = a.cut(cq.Workplane("XZ", origin=(0, 0, z)).circle(1.7).extrude(15))
    elif key == "pulley":
        r = size("diameter", 44, 32, 75) / 2
        a = turned(
            [
                (3.2, 0),
                (r, 0),
                (r, 3),
                (r - 4, 7),
                (r, 11),
                (r, 14),
                (9, 14),
                (9, 18),
                (3.2, 18),
            ]
        )
        for x, y in radial(6, (r + 5) / 2):
            a = a.cut(disk((r - 12) / 4, 16, x, y, -1))
    elif key == "nut-knob":
        a = disk(15, 13)
        for x, y in radial(6, 15):
            a = a.union(disk(5.5, 13, x, y))
        a = a.edges("|Z").fillet(2).edges(">Z").fillet(1.5)
        a = a.cut(disk(2.8, 16, z=-1)).cut(plane(z=8).polygon(6, 9.8).extrude(6))
    elif key == "twist-vessel":
        from .sculpt import vessel

        if rest:
            raise ValueError(f"Unknown settings {list(rest)}")
        n, rows = (384, 96) if quality == "fine" else (576, 144)
        meta = dict(method="fluted profile", segments=n, rows=rows)
        return [Part("vessel", vessel(n, rows), fidelity=meta)], None
    elif key == "leaf-mat":
        a = plane().ellipse(35, 47).extrude(4)
        for side in (-1, 1):
            for y, length in [(-29, 17), (-16, 23), (-3, 25), (10, 21), (23, 15)]:
                a = a.cut(
                    plane(side * (4 + length * 0.43), y + 5, -1)
                    .slot2D(length, 4, side * 27)
                    .extrude(6)
                )
        a = a.cut(disk(2, 7, 0, -40, -1))
    elif key == "star-lantern":
        a = disk(27, 54).cut(disk(24.6, 55, z=3))
        for i in range(9):
            holes = (
                cq.Workplane("XZ")
                .pushPoints([(0, 10 + (i % 3) * 3), (0, 32 + (i % 4) * 4)])
                .circle(2.6)
                .extrude(33, both=True)
            )
            a = a.cut(holes.rotate((0, 0, 0), (0, 0, 1), 20 * i))
        a = a.union(turned([(26, 50), (27, 50), (28.5, 52), (28.5, 54), (26, 54)]))
    elif key in ("owl", "whale", "rabbit"):
        from .sculpt import animal

        if rest:
            raise ValueError(f"Unknown settings {list(rest)}")
        step = 0.4 if quality == "fine" else 0.30
        meta = dict(method="implicit surface", pitch_mm=step, filter_sigma_mm=0.38)
        return [Part(key, animal(key, step), fidelity=meta)], None
    elif key in ("tin", "bobbin", "flower"):
        gap = size("clearance", 0.25, 0.18, 0.4)
        if key == "tin":
            r = size("diameter", 58, 40, 90) / 2
            a = disk(r + 3, 28).cut(disk(r + gap, 28, z=3))
            b = ring(r, r - 2.5, 5, 23).union(disk(r + 3, 3, z=28))
            # Recess the crescent into the lid so the base never needs support.
            moon = disk(r * 0.57, 1.4, z=30).cut(
                disk(r * 0.52, 2, r * 0.20, r * 0.09, 29.8)
            )
            b = b.cut(moon)
            for x, y in ((0.42, 0.34), (0.25, -0.28), (0.46, -0.08), (0.10, 0.12)):
                b = b.cut(disk(1.3, 1.5, r * x, r * y, 30))
            pair = ("cup", "lid", b)
            z = 25
        elif key == "bobbin":
            r = 7
            a = (
                disk(26, 3)
                .union(disk(11, 28, z=3))
                .union(disk(r, 4, z=31))
                .cut(disk(3, 38, z=-1))
            )
            b = ring(26, r + gap, 4, 31)
            pair = ("core", "rim", b)
            z = 33
        else:
            r = 6
            a = disk(14, 4).cut(disk(r + gap, 6, z=-1))
            for x, y in radial(8, 16):
                a = a.union(disk(7, 4, x, y))
            a = a.edges("|Z").fillet(1.6)
            b = disk(r, 4).union(disk(9, 3, z=4).edges(">Z").fillet(1.8))
            pair = ("petals", "button", b)
            z = 2
        joint = dict(
            type="cylindrical slip fit",
            male=0 if key == "bobbin" else 1,
            radius_mm=r,
            radial_clearance_mm=gap,
            sample_z_mm=z,
        )
    elif key == "eyepiece":
        a = block(122, 46, 25, r=10)
        for x in (-38, 0, 38):
            a = a.cut(disk(16.25, 25, x, 0, 4))
        a = a.edges(">Z").chamfer(1)
    elif key == "focus-mask":
        r = size("diameter", 84, 74, 130) / 2
        a = disk(r, 2.4)
        for angle, side, y in [(90, -1, 0), (21, 1, r / 2), (-21, 1, -r / 2)]:
            zone = block(
                r - 2, 2 * r - 4 if not y else r - 2, 6, side * r / 2, y, -1
            ).intersect(disk(r - 4, 6, z=-1))
            bars = (
                plane(z=-1)
                .pushPoints([(0, i * 5) for i in range(-14, 15)])
                .rect(2 * r + 2, 2.5)
                .extrude(5)
            )
            bars = bars.rotate((0, 0, 0), (0, 0, 1), angle)
            a = a.cut(bars.intersect(zone))
    elif key == "dust-cap":
        r = size("diameter", 54, 24, 120) / 2 + 0.3
        a = disk(r + 4, 3).union(ring(r + 2.4, r, 14, 3))
        for x, y in radial(14, r + 2):
            a = a.union(disk(1.4, 11, x, y, 3))
    elif key == "cup-liner":
        r = size("diameter", 69, 50, 95) / 2
        a = disk(r, 2.6).union(ring(r, r - 2, 4, 2.6))
        for f in (0.35, 0.68):
            a = a.union(ring(r * f, r * f - 2, 1.3, 2.6))
        a = a.union(block(15, 3, 11, 0, r - 2, 2, r=1.3))
    elif key == "ticket-clip":
        a = sideways(
            [
                (0, 0),
                (38, 0),
                (38, 2.5),
                (4, 2.5),
                (4, 4),
                (22, 4),
                (29, 2.9),
                (32, 2.9),
                (38, 5.5),
                (38, 8),
                (31, 5.4),
                (22, 6.5),
                (0, 6.5),
            ],
            19,
        )
        a = a.cut(disk(3, 6, 0, 11, -1))
    elif key == "headrest-hook":
        a = ring(15, 9, 10).cut(block(24, 12, 14, 12, 0, -2))
        b = ring(18, 11, 10).cut(block(25, 14, 14, -12.5, 0, -2)).translate((0, -41, 0))
        a = a.union(block(7, 20, 10, 0, -19)).union(b)
    elif key == "flange":
        r = size("diameter", 64, 50, 120) / 2
        bore = size("bore", 16, 6, 22) / 2
        a = disk(r, 5).union(disk(15, 7, z=5)).cut(disk(bore, 15, z=-1))
        for x, y in radial(6, r - 6):
            a = a.cut(disk(2.3, 7, x, y, -1))
        a = a.edges(">Z").chamfer(0.7)
    elif key == "gusset":
        w = size("width", 46, 42, 90)
        a = sideways([(0, 0), (42, 0), (42, 5), (5, 5), (5, 42), (0, 42)], w)
        a = a.union(sideways([(4, 4), (36, 4), (4, 36)], 5))
        for x in (-w * 0.29, w * 0.29):
            a = a.cut(disk(2.7, 8, x, 27, -1)).cut(
                cq.Workplane("XZ", origin=(x, 6, 27)).circle(2.7).extrude(9)
            )
    elif key == "radius-gauge":
        step = size("step", 2, 1, 2.5)
        a = block(56, 44, 3, r=4)
        for i, (x, y) in enumerate([(-28, -22), (28, -22), (28, 22), (-28, 22)]):
            a = a.cut(disk(4 + i * step, 6, x, y, -1))
        a = a.cut(disk(3, 6, 0, 15, -1)).cut(plane(z=-1).slot2D(24, 7).extrude(6))
    else:
        raise ValueError(key)
    if rest:
        raise ValueError(f"Unknown settings {list(rest)}")
    if pair:
        return [solid(pair[0], a, quality), solid(pair[1], pair[2], quality)], joint
    return [solid("body", a, quality)], None
