"""Bind concrete observations and numerical transition/duration tables."""

from dataclasses import dataclass

from .emission import prefix
from .logmath import logarithms


@dataclass(frozen=True)
class Prepared:
    model: object
    sequence: tuple
    init: tuple
    trans: tuple
    duration: tuple
    emission: tuple
    boundaries: frozenset = frozenset()

    @property
    def length(self):
        return len(self.sequence)

    @property
    def states(self):
        return range(len(self.model.states))


def build(model, observations, boundaries=()):
    index = {symbol: i for i, symbol in enumerate(model.symbols)}
    observations = tuple(observations)
    if not observations:
        raise ValueError("an observation window must be nonempty")
    try:
        observations = tuple(
            None if item is None else index[item] for item in observations
        )
    except KeyError as exc:
        raise ValueError(f"unknown observation {exc.args[0]!r}") from exc
    fixed = frozenset(int(boundary) for boundary in boundaries)
    if any(not 0 < boundary < len(observations) for boundary in fixed):
        raise ValueError("segment boundaries must fall inside the window")
    return Prepared(
        model,
        observations,
        logarithms(model.initial),
        tuple(map(logarithms, model.transition)),
        tuple(map(logarithms, model.durations)),
        prefix(model, observations),
        fixed,
    )
