"""Apply the complete-window model to partially observed sequences."""

import sys
from math import exp, isclose

from .audit import verify
from .boundaries import probabilities
from .calibration import report
from .changeover import Candidate, Receipt, Window, correct, deliver, prepare
from .duration_histogram import counts
from .fit import calibrate
from .forecast import survival
from .generate import simulate
from .likelihood import analyze
from .model import Model
from .pathscore import score
from .reference import enumerate_paths
from .results import infer
from .revision import Revision, bind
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
    elif flow == "changeover":
        assert changeover_workflow(model)
        print("changeover PASS")
        return
    else:
        raise ValueError(flow)
    print(f"{flow} PASS (joint log mass {messages.log_mass:.9f})")


def changeover_workflow(base):
    """Deliver changeover and boundary posteriors and check their invariants."""
    revised = Revision(base, ((0.2, 0.8), (0.7, 0.3)))
    binding = bind(revised, ("quiet", None, "pulse", "pulse", "quiet"))
    window = Window(
        "window",
        binding,
        (Candidate(1, "early"), Candidate(2, "middle"), Candidate(3, "late")),
    )
    preparation = prepare(window)
    # candidates whose frozen evidence is finite are the ones with support
    supported = [frame for frame in window.frames if preparation.supported(frame)]
    assert supported, "the sample window needs at least one supported candidate"

    receipts = {
        frame: Receipt(version, None if frame not in supported else 1.0 + frame)
        for frame, version in zip(window.frames, ("early", "middle", "late"))
    }
    outcome = deliver(preparation, tuple(receipts.values()))
    assert outcome.ready, outcome
    assert isclose(sum(mass for _, mass in outcome.moments), 1.0, abs_tol=1e-12)
    assert outcome.boundaries[0] == 1.0 and outcome.boundaries[-1] == 1.0
    assert all(0.0 <= value <= 1.0 for value in outcome.boundaries)
    for frame, joint in outcome.joint:
        assert 0.0 <= joint <= 1.0
    assert outcome.crossing is not None and 0.0 <= outcome.crossing <= 1.0
    # a correction from exclusion to approval restores a candidate's support
    closed = {frame: Receipt(version, None) for frame, version in zip(window.frames, ("early", "middle", "late"))}
    fixed = correct(
        preparation,
        tuple(closed.values()),
        (Receipt("restored", 2.0, correction_of="early"),),
    )
    assert fixed.status in ("ready", "unsupported"), fixed.status
    if fixed.ready:
        assert isclose(sum(mass for _, mass in fixed.moments), 1.0, abs_tol=1e-12)
    return True


if __name__ == "__main__":
    main(sys.argv[1])
