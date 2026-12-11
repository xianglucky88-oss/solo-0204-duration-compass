"""Project segment posterior mass onto each original frame and state."""

from math import fsum

from .posterior import weights


def probabilities(messages):
    p = messages.prepared
    increments = [[[] for _ in p.states] for _ in range(p.length + 1)]
    for start, end, state, mass in weights(messages):
        increments[start][state].append(mass)
        increments[end][state].append(-mass)
    live = [0.0 for _ in p.states]
    result = []
    for index in range(p.length):
        for state in p.states:
            live[state] = fsum((live[state], *increments[index][state]))
        result.append(tuple(min(1, max(0, mass)) for mass in live))
    return tuple(result)
