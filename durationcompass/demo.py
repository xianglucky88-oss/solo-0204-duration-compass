"""Apply the complete-window model to partially observed sequences."""

import sys
from math import exp, isclose

from .audit import verify
from .boundaries import probabilities
from .calibration import report
from .duration_histogram import counts
from .fit import calibrate
from .forecast import survival
from .generate import simulate
from .likelihood import analyze
from .model import Model
from .pathscore import score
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
    elif flow == "patrol":
        from .patrol.acceptance import run_acceptance

        patrol_report = run_acceptance(quick=True, verbose=True)
        if patrol_report["status"] != "PASS":
            raise AssertionError(
                "patrol acceptance failed: " + "; ".join(patrol_report["failures"])
            )
        print(f"patrol PASS ({len(patrol_report['checks'])} checks)")
    else:
        raise ValueError(flow)
    print(f"{flow} PASS (joint log mass {messages.log_mass:.9f})")


if __name__ == "__main__":
    main(sys.argv[1])
