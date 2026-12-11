"""Handle impossible observations without subtracting two negative infinities."""

from math import log

from .logmath import ZERO


def prefix(model, observations):
    packed = []
    for probabilities in model.emissions:
        scores, missing = [0.0], [0]
        for token in observations:
            p = 1 if token is None else probabilities[token]
            scores.append(scores[-1] + (log(p) if p else 0.0))
            missing.append(missing[-1] + (not p))
        packed.append((tuple(scores), tuple(missing)))
    return tuple(packed)


def window(packed, start, end):
    scores, impossible = packed
    if impossible[end] != impossible[start]:
        return ZERO
    return scores[end] - scores[start]
