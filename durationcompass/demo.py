"""Apply the complete-window model to partially observed sequences."""

import sys
from math import exp, isclose

from .annotations import AnnotationError, admit, unpublishable
from .audit import verify
from .boundaries import probabilities
from .calibration import report
from .decode import decode
from .duration_histogram import counts
from .fit import audit_rounds, calibrate, compare, federated
from .forecast import survival
from .generate import simulate
from .likelihood import analyze
from .logmath import ZERO
from .model import Model
from .pathscore import score
from .posterior import weights
from .reference import enumerate_paths
from .results import infer
from .stats import add, empty
from .transition import at


def example():
    return Model(
        ("idle", "active"),
        ("quiet", "pulse"),
        (0.6, 0.4),
        ((0, 1), (1, 0)),
        ((0.25, 0.6, 0.15), (0.4, 0.6)),
        ((0.9, 0.1), (0.15, 0.85)),
    )


def representative():
    """A small batch exercising sharing, no-opportunity and pinned windows.

    - ``s0``/``s1``, ``s2``/``s3`` and ``s4``/``s5`` share one duration law each.
    - ``s6``/``s7`` share a law but no reading ever lets them enter, so the group
      has no opportunity and must keep its initial distribution.
    - Window 0 (``o3 o3 o0``) is pinned uniquely by its readings and annotation
      bound at frame 2.
    - Window 1 (``o1`` x5) is pinned by an annotation at frame 2 that invalidates
      the unconstrained best path (0..1,1..5) yet stays feasible.
    """
    model = Model(
        ("s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"),
        ("o0", "o1", "o2", "o3"),
        (0.34, 0.33, 0.33, 0, 0, 0, 0, 0),
        (
            (0, 0, 0.6, 0.4, 0, 0, 0, 0),
            (0, 0, 0.6, 0.4, 0, 0, 0, 0),
            (0, 0, 0, 0, 0.6, 0.4, 0, 0),
            (0, 0, 0, 0, 0.6, 0.4, 0, 0),
            (0.6, 0.4, 0, 0, 0, 0, 0, 0),
            (0.6, 0.4, 0, 0, 0, 0, 0, 0),
            (0.6, 0.4, 0, 0, 0, 0, 0, 0),
            (0.6, 0.4, 0, 0, 0, 0, 0, 0),
        ),
        ((0.25, 0.25, 0.25, 0.25),) * 8,
        (
            (0, 0, 0, 1.0),
            (0.6, 0.35, 0.05, 0),
            (0, 1.0, 0, 0),
            (0.1, 0.8, 0.1, 0),
            (1.0, 0, 0, 0),
            (0.35, 0.15, 0.5, 0),
            (0.7, 0.3, 0, 0),
            (0.7, 0.3, 0, 0),
        ),
        groups=(("s0", "s1"), ("s2", "s3"), ("s4", "s5"), ("s6", "s7")),
    )
    sequences = (
        ("o3", "o3", "o0"),
        ("o1", "o1", "o1", "o1", "o1"),
        ("o2", "o2", "o2", "o2"),
        ("o3", "o2", "o2", "o3"),
    )
    annotations = {0: ("pin-zero", (2,)), 1: ("pin-one", (2,))}
    return model, sequences, annotations, 6


def _rounds_flow(model, sequences, annotations, steps):
    samples, per_window, faults = admit(model, sequences, annotations)
    assert not faults, faults
    training = calibrate(model, samples, steps, annotations=annotations, minimum=-20.49)
    # Every published round must be re-derived from its own model and windows.
    for published in training.rounds:
        rebuilt = tuple(
            analyze(published.model, sequence, boundary)
            for sequence, boundary in zip(samples, per_window)
        )
        joint = sum(message.log_mass for message in rebuilt)
        assert isclose(joint, published.evidence, rel_tol=1e-9, abs_tol=1e-9)
    assert all(
        b >= a - 1e-9 * max(1, abs(a))
        for a, b in zip(training.history, training.history[1:])
    )
    assert training.final_evidence >= -20.49 - 1e-9
    audit_rounds(training, samples, per_window)
    for group in training.model.groups:
        rows = [training.model.durations[training.model.states.index(s)] for s in group]
        assert all(row == rows[0] for row in rows), group
    assert tuple(map(len, training.model.durations)) == tuple(
        map(len, model.durations)
    )
    return samples, per_window, training


def main(flow):
    model = example()
    data = ("quiet", None, "pulse", "pulse", "quiet")
    messages = analyze(model, data)
    if flow == "decode":
        result = infer(model, data)
        assert result.path[0].start == 0 and result.path[-1].end == len(data)
        assert isclose(
            result.score, score(messages.prepared, result.path), abs_tol=1e-12
        )
    elif flow == "posterior":
        result = infer(model, data)
        assert all(isclose(sum(row), 1, abs_tol=1e-12) for row in result.occupancies)
        for i, mass in enumerate(result.boundaries[1:-1], 1):
            assert isclose(
                mass,
                at(messages, i, "idle", "active") + at(messages, i, "active", "idle"),
                abs_tol=1e-12,
            )
        assert isclose(
            sum(map(sum, counts(messages))),
            sum(probabilities(messages)[1:]),
            abs_tol=1e-12,
        )
    elif flow == "likelihood":
        assert isclose(
            exp(messages.log_mass),
            sum(p for _, p in enumerate_paths(model, data)),
            abs_tol=1e-12,
        )
        blocked = Model(
            ("a", "b"),
            ("a", "b"),
            (1, 0),
            ((0, 1), (1, 0)),
            ((1,), (1,)),
            ((1, 0), (0, 1)),
        )
        assert analyze(blocked, ("b",)).log_mass == float("-inf")
    elif flow == "calibrate":
        trained = calibrate(model, (data, ("quiet", "quiet", "pulse")), 4)
        assert trained.history[-1] > trained.history[0] and all(
            a <= b + 1e-12 for a, b in zip(trained.history, trained.history[1:])
        )
    elif flow == "simulate":
        sample, truth = simulate(model, 3, 37)
        assert (sample, truth) == simulate(model, 3, 37) and survival(
            model, "idle", 2
        ) == 0.75
        quality = report(analyze(model, sample), truth)
        assert quality.state_brier >= 0 and 0 <= quality.boundary_brier <= 1
    elif flow == "audit":
        assert verify(model, data) and verify(model, (None, None, None))
    elif flow == "transition_mass":
        for i in range(1, len(data)):
            mass = sum(
                at(messages, i, a, b) for a in model.states for b in model.states
            )
            assert isclose(mass, probabilities(messages)[i], abs_tol=1e-12)
            assert all(at(messages, i, a, a) == 0 for a in model.states)
    elif flow == "duration_counts":
        histogram = counts(messages)
        expected_frames = sum(
            length * weight for row in histogram for length, weight in enumerate(row, 1)
        )
        assert isclose(expected_frames, len(data), abs_tol=1e-12)
        accumulated = empty(model)
        add(accumulated, messages)
        assert all(
            isclose(a, b, abs_tol=1e-12)
            for left, right in zip(histogram, accumulated.durations)
            for a, b in zip(left, right)
        )
    elif flow == "missing_symbols":
        wildcard = analyze(model, (None, "quiet", "pulse"))
        exact = sum(
            exp(analyze(model, (symbol, "quiet", "pulse")).log_mass)
            for symbol in model.symbols
        )
        assert isclose(exp(wildcard.log_mass), exact, abs_tol=1e-12)
        assert verify(model, (None, "quiet", "pulse"))
    elif flow == "structural_zeros":
        trained = calibrate(model, (data, ("pulse", "pulse", "quiet")), 2).model
        assert all(row[i] == 0 for i, row in enumerate(trained.transition))
        assert tuple(map(len, trained.durations)) == tuple(map(len, model.durations))
        assert verify(trained, data)
    elif flow == "grouped_training":
        grouped, sequences, annotations, steps = representative()
        samples, per_window, training = _rounds_flow(
            grouped, sequences, annotations, steps
        )
        seen, unreachable = set(), set()
        for sequence, boundary in zip(samples, per_window):
            for _, _, state, _ in weights(analyze(grouped, sequence, boundary)):
                seen.add(grouped.states[state])
        for group in grouped.groups:
            if not seen.intersection(group):
                unreachable.add(group)
        assert ("s6", "s7") in unreachable
        for group in unreachable:
            index = grouped.states.index(group[0])
            assert (
                training.model.durations[index] == grouped.durations[index]
            ), f"no-opportunity group {group} changed"
        # Window 1 annotation invalidates the unconstrained best path yet is legal.
        plain = analyze(grouped, sequences[1])
        best, _ = decode(grouped, sequences[1])
        assert any(
            piece.start < 2 < piece.end for piece in best
        )
        assert analyze(grouped, sequences[1], (2,)).log_mass != ZERO
        # Window 0 is pinned uniquely by its readings and annotation.
        assert len(enumerate_paths(grouped, sequences[0], boundaries=(2,))) == 1
        # The preannounced floor must sit above the initial evidence.
        assert training.final_evidence > training.history[0] >= -38.04
        assert training.final_evidence >= -20.49
        # Errors: an impossible annotation batch is refused and named.
        try:
            calibrate(
                grouped, sequences, 2, annotations={1: ("bad", (6,))}
            )
        except AnnotationError as error:
            assert "window 1" in str(error) and "bad" in str(error)
        else:
            raise AssertionError("contradictory annotation batch was not refused")
        # Same trainer, same input: centralized vs two allocations match per round.
        centralized = calibrate(
            grouped, samples, steps, annotations=annotations
        )
        for allocation in ("block", "stripe"):
            distributed = federated(
                grouped,
                samples,
                steps,
                annotations=annotations,
                stations=2,
                allocation=allocation,
            )
            assert compare(centralized, distributed)
    else:
        raise ValueError(flow)
    print(f"{flow} PASS (joint log mass {messages.log_mass:.9f})")


if __name__ == "__main__":
    main(sys.argv[1])
