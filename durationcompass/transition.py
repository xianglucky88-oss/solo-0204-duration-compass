"""Query the joint posterior of a specific transition across a boundary."""

from math import exp

from .logmath import ZERO


def at(messages, boundary, before, after):
    p = messages.prepared
    if not 0 < boundary < p.length or messages.log_mass == ZERO:
        raise ValueError("transition query needs an internal supported boundary")
    i, j = p.model.states.index(before), p.model.states.index(after)
    return exp(
        messages.finish[boundary][i]
        + p.trans[i][j]
        + messages.next_state[boundary][j]
        - messages.log_mass
    )
