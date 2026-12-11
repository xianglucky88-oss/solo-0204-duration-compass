"""Accumulate EM sufficient statistics while preserving structural zero cells."""

from dataclasses import dataclass
from math import exp

from .logmath import ZERO
from .posterior import weights


@dataclass
class Counts:
    initial: list
    transition: list
    durations: list
    emissions: list


def empty(model):
    return Counts(
        [0.0] * len(model.initial),
        *(
            [[0.0] * len(row) for row in rows]
            for rows in (model.transition, model.durations, model.emissions)
        ),
    )


def add(counts, messages):
    p = messages.prepared
    for start, end, state, mass in weights(messages):
        if start == 0:
            counts.initial[state] += mass
        counts.durations[state][end - start - 1] += mass
        for symbol in p.sequence[start:end]:
            if symbol is not None:
                counts.emissions[state][symbol] += mass
    for start in range(1, p.length):
        for previous in p.states:
            for state in p.states:
                value = (
                    messages.finish[start][previous]
                    + p.trans[previous][state]
                    + messages.next_state[start][state]
                )
                if value != ZERO:
                    counts.transition[previous][state] += exp(value - messages.log_mass)
