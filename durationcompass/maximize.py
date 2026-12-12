"""Reestimate each row and retain its prior when it has no observed opportunity."""

from math import fsum

from .model import Model


def _update(previous, expected):
    scale = fsum(expected)
    return tuple(v / scale for v in expected) if scale else previous


def _duration(previous, expected):
    """Re-estimate a duration row while refusing to leave any allowed length at zero.

    Lengths that attracted expected mass are renormalized. Lengths that stayed at
    zero keep a proportional share of the prior, so a supported law never
    collapses a length out of its allowance. A row with no mass anywhere keeps
    its prior distribution unchanged.
    """
    total = fsum(expected)
    if not total:
        return previous
    combined = tuple(
        value if value else prior * total for value, prior in zip(expected, previous)
    )
    scale = fsum(combined)
    if not scale:
        return previous
    return tuple(value / scale for value in combined)


def estimate(model, counts, opportunity=None):
    """Refresh every parameter row, honoring duration-sharing groups.

    ``opportunity`` names the states that any positive-probability segmentation
    of the batch may contain. A duration group with no opportunity keeps its
    previous-round distribution even if stray expected counts exist; otherwise
    the group pools its expected counts and publishes one shared law to every
    member.
    """
    index = {state: i for i, state in enumerate(model.states)}
    pooled = [tuple(counts.durations[i]) for i in range(len(model.states))]

    for group in model.groups:
        members = [index[state] for state in group]
        width = len(model.durations[members[0]])
        if opportunity is not None and not any(state in opportunity for state in group):
            shared = model.durations[members[0]]
        else:
            pooled_counts = [
                fsum(counts.durations[member][length] for member in members)
                for length in range(width)
            ]
            shared = _duration(model.durations[members[0]], pooled_counts)
        for member in members:
            pooled[member] = shared

    def refresh(prior, stat, is_duration):
        return tuple(
            _duration(old, row) if is_duration else _update(old, row)
            for old, row in zip(prior, stat)
        )

    return Model(
        model.states,
        model.symbols,
        _update(model.initial, counts.initial),
        refresh(model.transition, counts.transition, False),
        refresh(model.durations, pooled, True),
        refresh(model.emissions, counts.emissions, False),
        groups=model.groups,
    )
