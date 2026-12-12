"""Collect forward/backward messages and their common observed-window evidence."""

from dataclasses import dataclass
from math import isclose

from . import backward, forward
from .logmath import total
from .prepare import build


@dataclass(frozen=True)
class Messages:
    prepared: object
    enter: tuple
    finish: tuple
    next_state: tuple
    after: tuple
    log_mass: float


def analyze(model, sequence, boundaries=()):
    prepared = build(model, sequence, boundaries)
    enter, finish = forward.compute(prepared)
    following, after = backward.compute(prepared)
    left = total(finish[-1])
    right = total(a + b for a, b in zip(prepared.init, following[0]))
    if not isclose(left, right, rel_tol=2e-12, abs_tol=2e-12):
        raise ArithmeticError("prefix and suffix likelihood disagree")
    return Messages(prepared, enter, finish, following, after, left)
