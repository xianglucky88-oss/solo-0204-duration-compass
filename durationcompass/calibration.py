"""Measure truth-aligned predictive frame and boundary squared errors."""

from dataclasses import dataclass
from math import fsum

from .boundaries import probabilities as edge_probabilities
from .occupancies import probabilities as state_probabilities
from .pathscore import score


@dataclass(frozen=True)
class Accuracy:
    state_brier: float
    boundary_brier: float | None


def report(messages, path):
    path = tuple(path)
    p = messages.prepared
    score(p, path)
    expected = [piece.state for piece in path for _ in range(piece.start, piece.end)]
    state = state_probabilities(messages)
    errors = (
        fsum(
            (mass - (label == truth)) ** 2
            for row, truth in zip(state, expected)
            for label, mass in zip(p.model.states, row)
        )
        / p.length
    )
    if p.length == 1:
        return Accuracy(errors, None)
    endpoints = {piece.end for piece in path}
    boundary = fsum(
        (mass - (i in endpoints)) ** 2
        for i, mass in enumerate(edge_probabilities(messages)[1:-1], 1)
    )
    return Accuracy(errors, boundary / (p.length - 1))
