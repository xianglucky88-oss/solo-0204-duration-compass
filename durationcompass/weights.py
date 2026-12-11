"""Validate user probability rows and canonicalize harmless normalization error."""

from math import fsum, isfinite


def normalized(items):
    values = tuple(map(float, items))
    if not values or any(v < 0 or not isfinite(v) for v in values):
        raise ValueError("invalid probability row")
    total = fsum(values)
    if abs(total - 1) > 1e-12:
        raise ValueError("probabilities must sum to one")
    return tuple(x / total for x in values)
