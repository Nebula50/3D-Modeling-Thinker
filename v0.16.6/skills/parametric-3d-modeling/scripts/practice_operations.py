"""Rebuild independent parametric exercises and measure the reopened STEP geometry."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from cad_operations import EXECUTABLE, build


def exercises(s):
    """Analytic expectations use dimensions in mm; s scales the whole design."""
    pi = math.pi
    w, d, h = 20*s, 16*s, 8*s
    box = dict(name="base", operation="box", size=[w, d, h])
    pin = dict(name="pin", operation="cylinder", diameter=6*s, height=10*s)
    moved = dict(name="offset", operation="move_copy", input="pin", offset=[8*s, 0, 0])
    pin_area = pi * (3*s)**2
    box_v = w*d*h
    jobs = []

    def case(operation, fields, volume, previous=(), bounds=None, name=None):
        steps = [*previous, dict(name="result", operation=operation, **fields)]
        jobs.append((name or operation, steps, volume, bounds))

    case("box", {"size":[w,d,h]}, box_v)
    case("cylinder", {"diameter":6*s,"height":10*s}, pin_area*10*s)
    case("sphere", {"radius":5*s}, 4*pi*(5*s)**3/3)
    case("torus", {"major_radius":8*s,"minor_radius":2*s}, 2*pi*pi*(8*s)*(2*s)**2)
    case("extrude", {"profile":{"rectangle":[8*s,4*s]},"distance":-5*s}, 160*s**3,
         bounds=([-4*s,-2*s,-5*s],[4*s,2*s,0]))
    case("revolve", {"profile":{"polygon":[[3*s,0],[6*s,0],[6*s,5*s],[3*s,5*s]]},"angle":180},
         pi*((6*s)**2-(3*s)**2)*5*s/2)
    case("sweep", {"profile":{"circle":2*s},"path_xy":[[0,0],[9*s,12*s]]}, pi*s*s*15*s)
    case("loft", {"sections":[{"z":0,"profile":{"circle":12*s}},{"z":9*s,"profile":{"circle":6*s}}]},
         pi*(9*s)*((6*s)**2+(6*s)*(3*s)+(3*s)**2)/3)
    for mode, volume in (("join",box_v+pin_area*2*s),("cut",box_v-pin_area*h),("intersect",pin_area*h)):
        case("combine",{"input":"base","tool":"pin","mode":mode},volume,[box,pin],name=mode)
    case("fillet",{"input":"base","edges":"vertical","size":s},box_v-(4-pi)*s*s*h,[box])
    case("chamfer",{"input":"base","edges":"top","size":s},box_v-(w+d)*s*s+4*s**3/3,[box])
    case("shell",{"input":"base","thickness":s},box_v-(w-2*s)*(d-2*s)*(h-s),[box])
    case("move_copy",{"input":"pin","offset":[8*s,0,0]},pin_area*10*s,[pin],
         ([5*s,-3*s,0],[11*s,3*s,10*s]))
    case("mirror",{"input":"offset","plane":"YZ"},pin_area*10*s,[pin,moved],
         ([-11*s,-3*s,0],[-5*s,3*s,10*s]))
    case("scale",{"input":"base","factor":2},8*box_v,[box])
    case("hole",{"input":"base","center":[0,0],"diameter":5*s},box_v-pi*(2.5*s)**2*h,[box])
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.5, 1, 2])
    args = parser.parse_args()
    passed = 0
    covered = set()
    with TemporaryDirectory() as work:
        work = Path(work)
        for scale in args.scales:
            if not math.isfinite(scale) or scale <= 0:
                parser.error("Exercise scale must be finite and positive")
            for name, steps, expected, bounds in exercises(scale):
                job = {"steps":steps, "result":"result", "expected_solids":1}
                file = work / "exercise.json"
                file.write_text(json.dumps(job))
                destination = work / ("exercise.stp" if passed % 2 else "exercise.step")
                report = build(file, destination)["reopened"]
                if not math.isclose(report["volume_mm3"], expected, rel_tol=2e-6, abs_tol=1e-8):
                    raise ValueError(f"{name} at scale {scale}: expected volume {expected}, got {report}")
                if bounds:
                    for key, wanted in zip(("min_corner_mm","max_corner_mm"), bounds):
                        if any(not math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-6)
                               for a,b in zip(report[key],wanted)):
                            raise ValueError(f"{name} at scale {scale}: unexpected {key}")
                covered.add(steps[-1]["operation"])
                passed += 1
    if covered != EXECUTABLE:
        raise ValueError(f"Unexercised operations: {sorted(EXECUTABLE - covered)}")
    print(json.dumps({"passed":passed, "scales":args.scales, "operations":sorted(covered)}))


if __name__ == "__main__":
    main()
