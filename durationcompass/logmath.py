"""Compute finite-state sums without exponentiating unscaled path weights."""

from math import exp, fsum, log

ZERO = float("-inf")


def total(values):
    values = tuple(values)
    high = max(values, default=ZERO)
    if high == ZERO:
        return ZERO
    return high + log(fsum(exp(x - high) for x in values))


def logarithms(probabilities):
    return tuple(log(x) if x else ZERO for x in probabilities)
