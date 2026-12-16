"""Image preparation commands that write maps in the source photograph coordinates."""

import json
from pathlib import Path
import tempfile

import numpy as np

from . import photo_models, util
from .segment import rgb8


def register(subcommands):
    fetch = subcommands.add_parser("fetch-photo-models", help="Download and verify the photo inference models")
    fetch.add_argument("models", type=Path)
    depth = subcommands.add_parser("photo-depth", help="Estimate a photo's relative depth with Depth Anything V2")
    depth.add_argument("photo", type=Path)
    depth.add_argument("output", type=Path)
    depth.add_argument("--models", type=Path, required=True)
    depth.add_argument("--anchors", type=Path, help="Optional JSON array of [x,y,camera_z] measurements")
    depth.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    depth.add_argument("--side", type=int, default=518)
    parts = subcommands.add_parser("photo-parts", help="Extract named image regions using SAM 2.1 prompts")
    parts.add_argument("photo", type=Path)
    parts.add_argument("hints", type=Path)
    parts.add_argument("output", type=Path)
    parts.add_argument("--models", type=Path, required=True)
    parts.add_argument("--device", choices=("cpu", "cuda"), default="cpu")


def run(args):
    if args.command == "fetch-photo-models":
        return {"models": photo_models.fetch_models(args.models)}
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"{output} exists. Choose a new photo output directory")
    image = rgb8(util.load_image(args.photo))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".photo-") as work:
        draft = Path(work) / "output"
        draft.mkdir()
        if args.command == "photo-depth":
            raw = photo_models.depth_anything(image, args.models / photo_models.DEPTH, args.device, args.side)
            np.save(draft / "inverse-depth-relative.npy", raw)
            report = {"backend": "Depth Anything V2 Small (quantized ONNX)", "device": args.device,
                      "raw_depth_file": "inverse-depth-relative.npy", "measured": False}
            if args.anchors:
                aligned, fit = photo_models.align_depth(raw, json.loads(args.anchors.read_text(encoding="utf-8")))
                np.save(draft / "depth-calibrated-estimate.npy", aligned)
                report["alignment"] = fit
                report["depth_input"] = {"array": str(output / "depth-calibrated-estimate.npy"), "measured": False}
        else:
            hints = json.loads(args.hints.read_text(encoding="utf-8"))
            labels, masks, parts = photo_models.segment_parts(
                image, hints, args.models / photo_models.SAM, args.device)
            np.save(draft / "parts.npy", labels)
            overlay = image.copy()
            colors = np.random.default_rng(42).integers(50, 230, size=(len(parts), 3))
            for part, color in zip(parts, colors):
                label = part["id"]
                util.save_image(draft / f"part-{label}.png", masks[label].astype(np.uint8) * 255)
                visible = labels == label
                overlay[visible] = np.rint(.55 * image[visible] + .45 * color).astype(np.uint8)
            util.save_image(draft / "parts-overlay.png", overlay)
            report = {"backend": "SAM 2.1 Tiny (quantized ONNX)", "device": args.device, "parts": parts,
                      "parts_input": {"labels": str(output / "parts.npy"),
                                      "face_to_label": {str(part["id"]): part["id"] for part in parts}}}
        report["image_size"] = [image.shape[1], image.shape[0]]
        (draft / "photo-report.json").write_text(util.dumps(report) + "\n", encoding="utf-8")
        draft.rename(output)
    return {**report, "output": output}
