"""Enumerate exact-end segment transitions from a given frame or endpoint."""

from .emission import window
from .logmath import ZERO


def starts(prepared, start, state):
    stop = min(len(prepared.duration[state]), prepared.length - start)
    for length, prior in enumerate(prepared.duration[state][:stop], 1):
        end = start + length
        score = prior + window(prepared.emission[state], start, end)
        if score != ZERO:
            yield end, score


def ends(prepared, end, state):
    for length, prior in enumerate(prepared.duration[state][:end], 1):
        start = end - length
        score = prior + window(prepared.emission[state], start, end)
        if score != ZERO:
            yield start, score
