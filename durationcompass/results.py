"""Package exact-end sequence inference into a single version-coherent result."""

from dataclasses import dataclass

from .boundaries import probabilities as edge_probabilities
from .likelihood import analyze
from .occupancies import probabilities as state_probabilities
from .viterbi import best


@dataclass(frozen=True)
class Inference:
    path: tuple
    score: float
    log_mass: float
    boundaries: tuple
    occupancies: tuple


def infer(model, sequence, boundaries=()):
    messages = analyze(model, sequence, boundaries)
    path, score = best(messages.prepared)
    return Inference(
        path,
        score,
        messages.log_mass,
        edge_probabilities(messages),
        state_probabilities(messages),
    )
