"""Enumerate exact-end segment transitions from a given frame or endpoint."""

from .emission import window
from .logmath import ZERO


def crosses(prepared, start, end):
    """Report whether a segment would cut through a confirmed boundary."""
    return any(start < boundary < end for boundary in prepared.boundaries)


def starts(prepared, start, state):
    stop = min(len(prepared.duration[state]), prepared.length - start)
    for length, prior in enumerate(prepared.duration[state][:stop], 1):
        end = start + length
        if crosses(prepared, start, end):
            continue
        score = prior + window(prepared.emission[state], start, end)
        if score != ZERO:
            yield end, score


def ends(prepared, end, state):
    for length, prior in enumerate(prepared.duration[state][:end], 1):
        start = end - length
        if crosses(prepared, start, end):
            continue
        score = prior + window(prepared.emission[state], start, end)
        if score != ZERO:
            yield start, score
