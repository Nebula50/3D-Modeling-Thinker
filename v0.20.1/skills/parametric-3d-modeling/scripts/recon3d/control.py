"""Machine-readable controls for an agent (ChatGPT or another client).

`template` prints a complete job, `validate` checks a project before a run, and `summary`
condenses a finished run's report into decisions. The reconstruction itself is unchanged.
"""

import json
from pathlib import Path

from . import util
from .dimensions import dimension_spec

KNOWN_TOP = {
    "assign_parts_from_photos", "axle_vertices", "bounds", "bundle_adjustment", "colors", "editable_parts",
    "editable_vertices", "reference_axes", "reference_dimensions_mm", "scale_from_dimensions", "silhouette_fallback",
    "global_fit", "iterations", "local_tolerance_px", "matches", "max_image_side", "measure_photo_reprojection",
    "mesh", "palette", "part_names", "precision_mm", "printer", "scene_units", "size_mm", "soft_silhouette",
    "stereo", "time_budget_s", "tsdf_truncation", "views", "volume_resolution",
}
KNOWN_VIEW = {
    "camera", "camera_prior", "confidence", "depth", "dist", "foreground", "K", "landmarks", "mask", "name", "parts",
    "photo", "surface_landmarks",
}

TEMPLATE = {
    "views": [
        {"photo": "left.jpg", "name": "left", "mask": "left-mask.npy"},
        {"photo": "front.jpg", "name": "front", "mask": "front-mask.npy"},
    ],
    "size_mm": 240,
    "colors": 1,
    "precision_mm": 0.001,
    "max_image_side": 560,
    "iterations": 6,
    "time_budget_s": 90,
    "volume_resolution": 96,
    "global_fit": True,
    "bounds": [[-110, -50, -40], [110, 50, 40]],
}


def template():
    return {"template": TEMPLATE,
            "notes": ["Replace photo and mask paths (relative to the project file).",
                      "bounds is a world box in the same units as the cameras; with size_mm the export is rescaled.",
                      "Remove mask only if no mask exists; without masks the foreground is estimated automatically."]}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate(project):
    project = Path(project)
    errors, warnings = [], []
    try:
        settings = json.loads(project.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "errors": [f"cannot read project JSON: {exc}"], "warnings": []}
    if not isinstance(settings, dict):
        return {"ok": False, "errors": ["top level must be a JSON object"], "warnings": []}
    root = project.parent
    try:
        dimension_spec(settings)
    except ValueError as exc:
        errors.append(str(exc))
    if settings.get("mesh") is not None and (not isinstance(settings["mesh"], str)
                                             or not (root / settings["mesh"]).is_file()):
        errors.append("mesh file not found or invalid")
    if "global_fit" in settings and type(settings["global_fit"]) is not bool:
        errors.append("global_fit must be true or false")
    for key in settings:
        if key not in KNOWN_TOP:
            warnings.append(f"unknown key '{key}' is ignored by the run; check the spelling")
    views = settings.get("views")
    depth_source = False
    if not isinstance(views, list) or not 1 <= len(views) <= 12:
        errors.append("views must be a list of 1 to 12 entries")
    else:
        for index, item in enumerate(views):
            label = f"views[{index}]"
            if not isinstance(item, dict) or not isinstance(item.get("photo"), str):
                errors.append(f"{label} needs a 'photo' path")
                continue
            for key in item:
                if key not in KNOWN_VIEW:
                    warnings.append(f"{label}: unknown key '{key}' is ignored; check the spelling")
            for key in ("photo", "mask", "confidence", "depth"):
                value = item.get(key)
                if isinstance(value, str) and not (root / value).exists():
                    errors.append(f"{label}: {key} file not found: {value}")
            for key, fields in (("depth", ("array", "model")), ("parts", ("labels", "model"))):
                spec = item.get(key)
                if spec is not None and not isinstance(spec, dict):
                    errors.append(f"{label}.{key} must be an object with a data file or model")
                if isinstance(spec, dict):
                    if sum(field in spec for field in fields) != 1:
                        errors.append(f"{label}.{key} must specify exactly one of {fields}")
                    if key == "parts" and not isinstance(spec.get("face_to_label"), dict):
                        errors.append(f"{label}.parts requires face_to_label")
                    if key == "depth" and type(spec.get("measured", False)) is not bool:
                        errors.append(f"{label}.depth.measured must be a boolean")
                    for field in fields:
                        if field in spec and (not isinstance(spec[field], str) or not (root/spec[field]).is_file()):
                            errors.append(f"{label}: {key}.{field} file not found: {spec[field]}")
            if isinstance(item.get("depth"), (dict, str)):
                depth_source = True
            if "camera" not in item and "K" not in item:
                photo = root / item["photo"]
                if photo.exists() and util.exif_focal_px(photo, (1, 1)) is None:
                    warnings.append(f"{label}: no camera, K or EXIF focal; the 55° field is assumed")
    resolution = settings.get("max_image_side", 560)
    if not _is_number(resolution) or not 96 <= resolution <= 1200:
        errors.append("max_image_side must be a number from 96 to 1200")
    colors = settings.get("colors", 1)
    if not isinstance(colors, int) or not 1 <= colors <= 16:
        errors.append("colors must be an integer from 1 to 16")
    iterations = settings.get("iterations", 6)
    if not isinstance(iterations, int) or iterations < 0:
        errors.append("iterations must be a non-negative integer")
    elif iterations == 0:
        warnings.append("iterations is 0: no local correction will run")
    budget = settings.get("time_budget_s", 90)
    if not _is_number(budget) or budget <= 0:
        errors.append("time_budget_s must be a positive number")
    automatic_pairs = (isinstance(views, list) and 2 <= len(views) <= 12
                       and all(isinstance(item, dict) and not item.get("camera")
                               and not item.get("landmarks") for item in views))
    if not (settings.get("bounds") or depth_source or settings.get("stereo")
            or settings.get("matches") or settings.get("mesh") or automatic_pairs):
        errors.append("Supply world-coordinate bounds or usable calibrated depth or two-view matches")
    if settings.get("size_mm") is None and not settings.get("scale_from_dimensions") and settings.get("scene_units") != "mm":
        warnings.append("no size_mm: the output stays in scene units; add size_mm for a printable model")
    if settings.get("global_fit", True) is False:
        warnings.append("global_fit is off: a model with a wrong overall scale will not be corrected")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "views": len(views) if isinstance(views, list) else 0}



def error_report(command, error):
    cause = str(error)
    message = cause.lower()
    if isinstance(error, FileNotFoundError) or "file not found" in message or "missing onnx model" in message:
        code = "MISSING_INPUT"
        action = "Check paths against the project directory and run recon3d validate."
    elif any(key in message for key in ("epipolar", "matching", "calibrat", "correspondence", "camera prior", "camera_prior", "register any overlapping")):
        code = "CAMERA_GEOMETRY"
        action = "Check identical vehicle/view correspondence. Register views or supply a seed and camera priors."
    elif isinstance(error, ImportError) or any(key in message for key in ("requires", "unavailable", "not installed")):
        code = "REQUIREMENT_UNMET"
        action = "Inspect the named prerequisite and run scripts/local_workstation.py --project . doctor --verify."
    else:
        code = "OPERATION_FAILED"
        action = "Review the cause, validate project inputs and retry in a new output directory."
    return {"ok": False, "code": code, "command": command, "cause": cause,
            "what_was_tried": f"RECON3D {command} entry point", "recommended_next_action": action}

def summary(output):
    output = Path(output)
    report = json.loads((output / "report.json").read_text())
    iterations = report.get("iterations", [])
    initial = iterations[0]["objective"] if iterations else None
    best = report["best"]["objective"]
    change = (initial - best) / initial * 100 if initial else None
    local = [item for item in iterations if item.get("iteration", 0) > 0]
    accepted = sum(1 for item in local if item.get("accepted"))
    global_fit_log = report.get("global_fit")
    ious = [view.get("silhouette_iou") for view in report["best"].get("views", [])]
    geometry = report.get("geometry", {})
    provenance = report.get("provenance", {})
    warnings = []
    if global_fit_log is not None and not global_fit_log.get("accepted"):
        warnings.append("global fit did not lower the objective")
    if accepted == 0:
        warnings.append("no local correction was accepted")
    elif change is not None and change < 1:
        warnings.append(f"local correction improved the objective by only {change:.2f} %")
    if ious and min(ious) < .95:
        warnings.append(f"silhouette IoU below 0.95 in a view (minimum {min(ious):.3f})")
    if not geometry.get("closed_edge_manifold", False):
        warnings.append("mesh is not a closed edge-manifold")
    if geometry.get("degenerate_faces", 0):
        warnings.append(f"{geometry['degenerate_faces']} degenerate faces")
    total = sum(provenance.values()) if provenance else 0
    measured = total - provenance.get("estimated", 0) if total else 0
    if total and measured == 0:
        warnings.append("every face is estimated: the surface is not measured or reconstructed from the photos")
    if not (output / "model.3mf").exists():
        warnings.append("model.3mf is missing")
    print_status = report.get("print", {}).get("validation_status")
    if print_status and print_status != "passed_geometry":
        warnings.append(f"print geometry status: {print_status}")
    check = report.get("print", {})
    if check.get("sampled_walls_below_limit"):
        warnings.append("one or more sampled wall thicknesses are below the requested minimum")
    if check.get("orientation_candidates") and all(v.get("fits_bed") is False for v in check["orientation_candidates"]):
        warnings.append("no checked orientation fits the specified bed")
    for name, row in ((report.get("precision", {}).get("reference_dimensions") or {}).get("values") or {}).items():
        if row.get("within_target") is not True:
            warnings.append(f"nominal {name} has not been verified within tolerance")
    return {
        "best_objective": best,
        "local_improvement_percent": None if change is None else round(change, 3),
        "local_accepted": accepted,
        "local_iterations": len(local),
        "global_fit": global_fit_log,
        "view_iou": ious,
        "geometry": geometry,
        "print_validation": print_status,
        "provenance": provenance,
        "iterations": [{"iteration": item.get("iteration"), "accepted": item.get("accepted"),
                        "objective": item.get("objective"), "protected_vertices": item.get("protected_vertices"),
                        "changed_vertices": (item.get("geometric_change") or {}).get("changed_vertices")}
                       for item in iterations],
        "warnings": warnings,
        "clean": not warnings,
    }
