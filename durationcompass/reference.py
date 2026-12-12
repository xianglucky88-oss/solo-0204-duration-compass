"""Enumerate complete short-window paths without dynamic programming."""

from math import prod

from .traceback import Segment


def enumerate_paths(model, sequence, limit=100000, boundaries=()):
    if len(sequence) > 16 or not sequence or limit < 1:
        raise ValueError("reference requires a bounded nonempty sequence")
    symbols = {label: i for i, label in enumerate(model.symbols)}
    output = []
    examined = 0

    def explore(start, prior, path, score):
        nonlocal examined
        examined += 1
        if examined > limit:
            raise ValueError("reference path limit exceeded")
        if start == len(sequence):
            output.append((path, score))
            return
        for state, probability in enumerate(prior):
            if not probability:
                continue
            for length, weight in enumerate(model.durations[state], 1):
                end = start + length
                if not weight or end > len(sequence):
                    continue
                if any(start < boundary < end for boundary in boundaries):
                    continue
                reading = prod(
                    model.emissions[state][symbols[x]]
                    for x in sequence[start:end]
                    if x is not None
                )
                if reading:
                    label = model.states[state]
                    explore(
                        end,
                        model.transition[state],
                        path + (Segment(start, end, label),),
                        score * probability * weight * reading,
                    )

    explore(0, model.initial, (), 1.0)
    return tuple(output)
