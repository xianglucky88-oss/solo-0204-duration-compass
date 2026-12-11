"""Project segment endings to probabilities at every frame boundary."""

from math import fsum

from .posterior import weights


def probabilities(messages):
    bins = [[] for _ in range(messages.prepared.length + 1)]
    for _, end, _, mass in weights(messages):
        bins[end].append(mass)
    return (1.0,) + tuple(min(1, fsum(bucket)) for bucket in bins[1:])
