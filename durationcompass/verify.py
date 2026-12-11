"""Project exhaustive small-window paths to conditional frame/boundary results."""

from math import fsum


def marginals(model, sequence, paths):
    total = fsum(prob for _, prob in paths)
    if not total:
        raise ValueError("no reference mass")
    frames = tuple(
        tuple(
            fsum(
                prob
                for path, prob in paths
                if any(
                    segment.start <= i < segment.end and segment.state == label
                    for segment in path
                )
            )
            / total
            for label in model.states
        )
        for i in range(len(sequence))
    )
    edges = (1.0,) + tuple(
        fsum(prob for path, prob in paths if any(seg.end == i for seg in path)) / total
        for i in range(1, len(sequence) + 1)
    )
    return frames, edges
