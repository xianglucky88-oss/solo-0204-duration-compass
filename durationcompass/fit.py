"""Reestimate from full windows and publish an auditable evidence sequence."""

from dataclasses import dataclass
from math import fsum

from .likelihood import analyze
from .logmath import ZERO
from .maximize import estimate
from .stats import add, empty


@dataclass(frozen=True)
class Training:
    model: object
    history: tuple


def calibrate(model, sequences, steps):
    samples = tuple(tuple(sequence) for sequence in sequences)
    if not samples or type(steps) is not int or steps < 0:
        raise ValueError("training needs observations and nonnegative iteration count")
    history = []
    for i in range(steps + 1):
        messages = tuple(analyze(model, sequence) for sequence in samples)
        objective = fsum(report.log_mass for report in messages)
        if objective == ZERO:
            raise ValueError("batch contains an impossible training window")
        if history and objective < history[-1] - 1e-9 * max(1, abs(history[-1])):
            raise ArithmeticError("training likelihood decreased")
        history.append(objective)
        if i < steps:
            counts = empty(model)
            for report in messages:
                add(counts, report)
            model = estimate(model, counts)
    return Training(model, tuple(history))
