"""Marginalize all prefixes whose last segment ends at each frame boundary."""

from .logmath import ZERO, total
from .segments import ends


def compute(prepared):
    enter = [prepared.init]
    finish = [tuple(ZERO for _ in prepared.states)]
    for end in range(1, prepared.length + 1):
        mass = tuple(
            total(enter[start][s] + weight for start, weight in ends(prepared, end, s))
            for s in prepared.states
        )
        finish.append(mass)
        enter.append(
            tuple(
                total(mass[k] + prepared.trans[k][s] for k in prepared.states)
                for s in prepared.states
            )
        )
    return tuple(enter), tuple(finish)
