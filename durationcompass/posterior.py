"""Enumerate normalized segment masses conditional on an exact-end window."""

from math import exp

from .logmath import ZERO
from .segments import starts


def weights(messages):
    if messages.log_mass == ZERO:
        raise ValueError("observation window has no feasible segmentation")
    p = messages.prepared
    for start in range(p.length):
        for state in p.states:
            for end, weight in starts(p, start, state):
                path_mass = (
                    messages.enter[start][state] + weight + messages.after[end][state]
                )
                if path_mass != ZERO:
                    yield start, end, state, exp(path_mass - messages.log_mass)
