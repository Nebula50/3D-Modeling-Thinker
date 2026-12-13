"""Use independent nominal vehicle dimensions as an optional uniform scale and audit."""

import numpy as np


MEASUREMENTS = ("length", "width", "height", "wheelbase")


def dimension_spec(settings):
    specs = settings.get("reference_dimensions_mm")
    axes = settings.get("reference_axes", "xyz")
    scale_from = settings.get("scale_from_dimensions", False)
    axles = settings.get("axle_vertices")
    if specs is None and (scale_from or axles is not None):
        raise ValueError("Provide reference_dimensions_mm to use vehicle dimension controls")
    if specs is None:
        return None
    if not isinstance(specs, dict) or not specs or set(specs) - set(MEASUREMENTS):
        raise ValueError("reference_dimensions_mm needs length, width, height or wheelbase")
    for value in specs.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError("Reference dimensions must be finite positive millimeters")
    if not isinstance(axes, str) or sorted(axes) != list("xyz"):
        raise ValueError("reference_axes must be the length/width/height axis order, for example 'xyz'")
    if not isinstance(scale_from, bool):
        raise ValueError("scale_from_dimensions must be true or false")
    if scale_from and settings.get("size_mm") is not None:
        raise ValueError("Choose either scale_from_dimensions or size_mm")
    if axles is not None and (not isinstance(axles, list) or len(axles) != 2 or axles[0] == axles[1]
                              or any(type(i) is not int or i < 0 for i in axles)):
        raise ValueError("axle_vertices needs two distinct nonnegative vertex indices")
    if axles is not None and not settings.get("mesh"):
        raise ValueError("axle_vertices needs an input mesh with fixed vertex indices")
    return specs, tuple("xyz".index(axis) for axis in axes), scale_from, axles


def _measure(mesh, spec):
    _, axes, _, axles = spec
    spans = np.ptp(mesh.bounds, axis=0)
    measured = {name: float(spans[axis]) for name, axis in zip(MEASUREMENTS, axes)}
    if axles is not None:
        if max(axles) >= len(mesh.v):
            raise ValueError("axle_vertices contains an index outside the mesh")
        measured["wheelbase"] = float(abs(mesh.v[axles[0], axes[0]] - mesh.v[axles[1], axes[0]]))
    return measured


def scale_target(mesh, spec):
    """Fit one scale with equal weight on relative dimension errors."""
    if spec is None or not spec[2]:
        return None
    nominal = spec[0]
    measured = _measure(mesh, spec)
    ratios = np.array([measured[k] / value for k, value in nominal.items() if measured.get(k, 0) > 0])
    if not len(ratios):
        raise ValueError("No compatible model dimensions are available for scale calibration")
    factor = ratios.sum() / np.dot(ratios, ratios)
    return float(np.ptp(mesh.bounds, axis=0).max() * factor)


def audit_dimensions(mesh, spec, tolerance):
    if spec is None:
        return None
    nominal, axes, used_to_scale, _ = spec
    available = _measure(mesh, spec) if mesh.units == "mm" else {}
    records = {}
    for key, target in nominal.items():
        value = available.get(key)
        error = None if value is None else value - target
        records[key] = {"nominal_mm": target, "exported_mm": value, "signed_error_mm": error,
                        "within_target": None if error is None else abs(error) <= tolerance}
    return {"axis_order": "".join("xyz"[i] for i in axes), "used_to_set_uniform_scale": used_to_scale,
            "tolerance_mm": tolerance, "values": records}
