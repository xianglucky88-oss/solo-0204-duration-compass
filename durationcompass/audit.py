"""Check best-path, boundary and occupancy behavior against exhaustive paths."""

from math import exp, fsum, isclose

from .boundaries import probabilities as edge_probabilities
from .decode import decode
from .likelihood import analyze
from .occupancies import probabilities as state_probabilities
from .reference import enumerate_paths
from .verify import marginals


def verify(model, sequence, boundaries=(), tol=1e-10):
    boundaries = tuple(boundaries)
    paths = enumerate_paths(model, sequence, boundaries=boundaries)
    messages = analyze(model, sequence, boundaries)
    if not paths:
        return messages.log_mass == float("-inf")
    frames, edges = marginals(model, sequence, paths)
    state = state_probabilities(messages)
    boundary = edge_probabilities(messages)
    path, score = decode(model, sequence, boundaries)

    def close(a, b):
        return isclose(a, b, rel_tol=tol, abs_tol=tol)

    return (
        close(exp(messages.log_mass), fsum(p for _, p in paths))
        and close(exp(score), max(p for _, p in paths))
        and path in dict(paths)
        and all(close(a, b) for px, py in zip(frames, state) for a, b in zip(px, py))
        and all(close(a, b) for a, b in zip(edges, boundary))
    )
