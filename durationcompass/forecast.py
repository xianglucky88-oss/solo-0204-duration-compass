"""Read unconditional cumulative duration support for model inspection."""

from math import fsum


def survival(model, state, length):
    if type(length) is not int or length < 1:
        raise ValueError("duration threshold must be a positive integer")
    index = model.states.index(state)
    return fsum(model.durations[index][length - 1 :])
