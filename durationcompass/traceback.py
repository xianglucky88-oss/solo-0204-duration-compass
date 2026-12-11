"""Recover a label-preserving half-open segment sequence from best predecessors."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    state: str


def recover(prepared, pointers, state):
    end = prepared.length
    pieces = []
    while end:
        start, previous = pointers[end][state]
        pieces.append(Segment(start, end, prepared.model.states[state]))
        end, state = start, previous
    return tuple(reversed(pieces))
