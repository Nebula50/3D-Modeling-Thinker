#!/usr/bin/env python3
"""Estimate binary STL coordinate rounding for a proposed export."""

import argparse
import json
import math


FLOAT32_MAX = (2.0 - 2.0 ** -23) * 2.0 ** 127
FLOAT32_SUBNORMAL_STEP = 2.0 ** -149


def finite_nonnegative(value):
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return number


def finite_positive(value):
    number = finite_nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def coordinate_spacing(coordinate):
    # frexp returns one exponent above the binade's base exponent.
    _, exponent = math.frexp(coordinate)
    if coordinate == 0:
        return FLOAT32_SUBNORMAL_STEP
    return max(FLOAT32_SUBNORMAL_STEP, math.ldexp(1.0, exponent - 24))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-coordinate", "--max-coordinate-mm", type=finite_nonnegative, required=True,
                        help="Largest absolute coordinate among the exported vertices.")
    parser.add_argument("--min-feature", "--min-feature-mm", type=finite_positive, required=True,
                        help="Smallest functional detail, in the same units as the coordinates.")
    parser.add_argument("--tolerance", "--tolerance-mm", type=finite_positive,
                        help="Absolute tolerance for a measured length, in the same units.")
    args = parser.parse_args()
    if args.max_coordinate > FLOAT32_MAX:
        parser.error("coordinate is outside the finite binary STL float32 range")

    spacing = coordinate_spacing(args.max_coordinate)
    if args.min_feature <= spacing or (args.tolerance is not None and args.tolerance <= spacing):
        status = "precision_risk"
    elif args.tolerance is None:
        status = "tolerance_unspecified"
    else:
        status = "rounding_budget_ok"

    print(json.dumps({
        "coordinate_spacing": spacing,
        "max_axis_length_rounding_error": spacing,
        "min_feature": args.min_feature,
        "absolute_tolerance": args.tolerance,
        "status": status,
    }, indent=2))


if __name__ == "__main__":
    main()
