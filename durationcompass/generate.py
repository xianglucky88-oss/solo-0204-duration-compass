"""Draw complete segments and return both observed symbols and hidden truth."""

from random import Random

from .sample import categorical
from .traceback import Segment


def simulate(model, count, seed):
    if type(count) is not int or count < 1:
        raise ValueError("segment count must be positive")
    rng = Random(seed)
    state = categorical(model.initial, rng)
    observations, truth = [], []
    for index in range(count):
        length = 1 + categorical(model.durations[state], rng)
        start = len(observations)
        symbols = (
            model.symbols[categorical(model.emissions[state], rng)]
            for _ in range(length)
        )
        observations.extend(symbols)
        truth.append(Segment(start, len(observations), model.states[state]))
        if index + 1 < count:
            state = categorical(model.transition[state], rng)
    return tuple(observations), tuple(truth)
