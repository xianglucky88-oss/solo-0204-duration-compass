"""Re-estimate each row and retain its prior when it has no observed opportunity."""

from math import fsum

from .model import Model


def estimate(model, counts):
    def update(previous, expected):
        scale = fsum(expected)
        return tuple(v / scale for v in expected) if scale else previous

    updated = [
        tuple(update(old, row) for old, row in zip(prior, stat))
        for prior, stat in (
            (model.transition, counts.transition),
            (model.durations, counts.durations),
            (model.emissions, counts.emissions),
        )
    ]
    return Model(
        model.states, model.symbols, update(model.initial, counts.initial), *updated
    )
