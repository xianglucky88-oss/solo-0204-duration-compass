"""Marginalize suffixes after each possible previous segment state."""

from .logmath import total
from .segments import starts


def compute(prepared):
    next_state = [None] * (prepared.length + 1)
    after = [None] * (prepared.length + 1)
    after[-1] = tuple(0.0 for _ in prepared.states)
    for start in reversed(range(prepared.length)):
        mass = tuple(
            total(weight + after[end][s] for end, weight in starts(prepared, start, s))
            for s in prepared.states
        )
        next_state[start] = mass
        after[start] = tuple(
            total(prepared.trans[k][s] + mass[s] for s in prepared.states)
            for k in prepared.states
        )
    return tuple(next_state), tuple(after)
