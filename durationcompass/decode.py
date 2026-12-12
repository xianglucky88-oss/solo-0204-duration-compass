"""Expose best-path inference for public model and observation objects."""

from .prepare import build
from .viterbi import best


def decode(model, sequence, boundaries=()):
    return best(build(model, sequence, boundaries))
