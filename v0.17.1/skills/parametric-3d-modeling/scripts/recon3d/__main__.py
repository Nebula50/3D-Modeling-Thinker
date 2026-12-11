"""Run: python -m recon3d {run, analyze, preview, fit-surface} --help."""

import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy import ndimage as ndi

from . import control, features, segment, util
from .mesh import load_mesh, save_mesh
from .render import preview_camera, rasterize, shade
from .surfaces import fit_surface
from .workflow import run_job


def analyze(photo, destination, n_regions):
    rgb = segment.rgb8(util.load_image(photo))
    mask = segment.foreground_mask(rgb)
    regions = segment.part_regions(rgb, mask, n_regions)
    confidence = segment.reflection_confidence(rgb, mask)
    rings = features.contours(mask)
    axis, symmetry = segment.symmetry_axis(mask)
    destination.mkdir(parents=True, exist_ok=False)
    util.save_image(destination / "foreground.png", mask.astype(np.uint8) * 255)
    util.save_image(destination / "edges.png", features.edges(rgb).astype(np.uint8) * 255)
    util.save_image(destination / "confidence.png", (confidence * 255).astype(np.uint8))
    np.save(destination / "regions.npy", regions)
    # Use distinct flat colors so neighboring region IDs are easy to locate in the image.
    palette = np.random.default_rng(42).integers(50, 230, size=(regions.max() + 1, 3), dtype=np.uint8)
    palette[0] = 28
    region_sheet = palette[regions]
    if util.pil() is not None:
        from PIL import ImageDraw

        sheet = util.pil().fromarray(region_sheet)
        draw = ImageDraw.Draw(sheet)
        for label in np.unique(regions[mask]):
            region = regions == label
            y, x = np.unravel_index(ndi.distance_transform_edt(region).argmax(), region.shape)
            draw.text((int(x), int(y)), str(label), anchor="mm", fill="white",
                      stroke_width=2, stroke_fill="black")
        region_sheet = np.asarray(sheet)
    util.save_image(destination / "regions.png", region_sheet)
    metadata = {"symmetry_axis_x": axis, "mirror_iou": symmetry,
                "regions": {str(k): None for k in np.unique(regions[mask])},
                "contours": [features.douglas_peucker(ring, .8) for ring in rings]}
    (destination / "analysis.json").write_text(util.dumps(metadata) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Reconstruct or refine from a JSON project")
    run.add_argument("project", type=Path)
    run.add_argument("output", type=Path)
    panel = sub.add_parser("fender", help="Fit an independent body panel in registered photos")
    panel.add_argument("project", type=Path)
    panel.add_argument("output", type=Path)
    analysis = sub.add_parser("analyze", help="Analyze a foreground photograph")
    analysis.add_argument("photo", type=Path)
    analysis.add_argument("output", type=Path)
    analysis.add_argument("--regions", type=int, default=6, choices=range(1, 25))
    preview = sub.add_parser("preview", help="Render an existing exported mesh")
    preview.add_argument("mesh", type=Path)
    preview.add_argument("png", type=Path)
    surface = sub.add_parser("fit-surface", help="Fit a B-spline from UV/XYZ samples in NPZ")
    surface.add_argument("samples", type=Path)
    surface.add_argument("output", type=Path)
    surface.add_argument("--control", type=int, nargs=2, default=(5, 5))
    sub.add_parser("template", help="Print a complete job template with defaults")
    check = sub.add_parser("validate", help="Check a JSON project before running")
    check.add_argument("project", type=Path)
    digest = sub.add_parser("summary", help="Summarize a finished run's report.json")
    digest.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            report = run_job(args.project, args.output)
            print(util.dumps({"output": args.output, "best_objective": report["best"]["objective"],
                              "faces": report["geometry"]["faces"], "colors": report["colors_used"],
                              "print_package": report["print"].get("print_package")}))
        elif args.command == "template":
            print(util.dumps(control.template()))
        elif args.command == "validate":
            result = control.validate(args.project)
            print(util.dumps(result))
            sys.exit(0 if result["ok"] else 1)
        elif args.command == "summary":
            print(util.dumps(control.summary(args.output)))
        elif args.command == "fender":
            from .fender import run_fender
            report = run_fender(args.project, args.output)
            print(util.dumps({"output":args.output, "best_objective":report["best_objective"]}))
        elif args.command == "analyze":
            analyze(args.photo, args.output, args.regions)
        elif args.command == "preview":
            mesh = load_mesh(args.mesh)
            args.png.parent.mkdir(parents=True, exist_ok=True)
            util.save_image(args.png, shade(mesh, rasterize(mesh, preview_camera(mesh))))
        else:
            with np.load(args.samples, allow_pickle=False) as data:
                patch, rmse = fit_surface(data["uv"], data["xyz"], tuple(args.control),
                                          reliability=data.get("confidence"))
            args.output.mkdir(parents=True, exist_ok=False)
            np.savez_compressed(args.output / "surface.npz", control=patch.control, weights=patch.weights,
                                knots_u=patch.knots[0], knots_v=patch.knots[1], degree=patch.degree)
            model = patch.tessellate()
            path = args.output / "surface-mesh.npz"
            save_mesh(path, model)
            mesh = load_mesh(path)
            util.save_image(args.output / "preview.png", shade(mesh, rasterize(mesh, preview_camera(mesh))))
            print(util.dumps({"fit_rmse_scene_units": rmse, "output": args.output}))
    except (ValueError, KeyError, TypeError, OSError, ET.ParseError, zipfile.BadZipFile) as exc:
        print(f"recon3d: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
