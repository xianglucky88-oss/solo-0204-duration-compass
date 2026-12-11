"""Read conditional counts of durations from normalized segment posteriors."""

from math import fsum

from .posterior import weights


def counts(messages):
    rows = [[[] for _ in row] for row in messages.prepared.duration]
    for start, end, state, p in weights(messages):
        rows[state][end - start - 1].append(p)
    return tuple(tuple(fsum(values) for values in row) for row in rows)
