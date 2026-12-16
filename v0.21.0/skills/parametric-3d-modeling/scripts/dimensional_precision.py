"""Shared dimensional target for millimeter-based modeling and export."""

import math


DEFAULT_PRECISION_MM = 0.001


def precision_mm(value=DEFAULT_PRECISION_MM, *, name="precision_mm"):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be a positive finite number in millimeters")
    return float(value)
