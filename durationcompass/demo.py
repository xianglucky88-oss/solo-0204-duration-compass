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
from .prepare import build
from .reference import enumerate_paths
from .results import infer
from .rulebook import RuleBook
from .rulecheck import (
    COMPLETE,
    COMPLETABLE,
    DEAD,
    cross_check,
    legal_physical_paths,
    review,
)
from .ruleinfer import infer as rule_infer
from .stats import add, empty
from .traceback import Segment
from .transition import at
from .workorder import WindowOrder, accept_batch


def example():
    return Model(
        ("idle", "active"),
        ("quiet", "pulse"),
        (0.6, 0.4),
        ((0, 1), (1, 0)),
        ((0.25, 0.6, 0.15), (0.4, 0.6)),
        ((0.9, 0.1), (0.15, 0.85)),
    )


def rule_book():
    # Two clauses per state so a physical segment can carry several
    # interpretations while its probability is still counted exactly once.
    return RuleBook(
        ("open_idle", "hold_idle", "run_active", "warm_active"),
        ("idle", "idle", "active", "active"),
        ("open_idle", "hold_idle"),
        (
            ("open_idle", "run_active"),
            ("open_idle", "warm_active"),
            ("hold_idle", "run_active"),
            ("hold_idle", "warm_active"),
            ("run_active", "open_idle"),
            ("run_active", "hold_idle"),
            ("warm_active", "open_idle"),
            ("warm_active", "hold_idle"),
        ),
        ("open_idle", "hold_idle"),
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
    elif flow == "rule_infer":
        rule = rule_book()
        prepared = build(model, data)
        result = rule_infer(rule, prepared)
        assert result.legal and result.path[0].start == 0
        assert result.path[-1].end == len(data)
        checked = cross_check(rule, model, data)
        assert isclose(result.mass, checked["mass"], rel_tol=1e-9)
        assert result.path == checked["best"]
        # A physical segment with multiple clause interpretations counts once.
        physical = legal_physical_paths(rule, model, data)
        assert checked["enumerated"] == len(physical)
        messages = analyze(model, data)
        assert isclose(score(messages.prepared, result.path), result.score, abs_tol=1e-12)
    elif flow == "rule_review":
        rule = rule_book()
        complete = review(rule, model, data, rule_infer(rule, build(model, data)).path)
        assert complete.status == COMPLETE and complete.legal
        prefix = (Segment(0, 2, "idle"),)
        assert review(rule, model, data, prefix).status == COMPLETABLE
        strict = RuleBook(
            ("a", "b"),
            ("idle", "active"),
            ("a",),
            (("a", "b"), ("b", "a")),
            ("b",),
        )
        # A full cover ending in idle cannot satisfy an active end clause.
        bad_full = (
            Segment(0, 2, "idle"),
            Segment(2, 4, "active"),
            Segment(4, 5, "idle"),
        )
        assert review(strict, model, data, bad_full).status == DEAD
        # Deterministic model where a prefix loses every legal completion.
        deterministic = Model(
            ("a", "b"), ("x", "y"), (1, 0),
            ((0, 1), (1, 0)), ((1,), (1,)), ((1, 0), (0, 1)),
        )
        dead_rule = RuleBook(
            ("ca", "cb"), ("a", "b"), ("ca",),
            (("ca", "cb"), ("cb", "ca")), ("ca",),
        )
        dead_window = ("x", "y", "x", "y")
        dead_prefix = (Segment(0, 1, "a"), Segment(1, 2, "b"), Segment(2, 3, "a"))
        assert review(dead_rule, deterministic, dead_window, dead_prefix).status == DEAD
        messages = analyze(model, data)
    elif flow == "rule_batch":
        rule = rule_book()
        orders = (
            WindowOrder("small", data, 512 * 1024 * 1024),
            WindowOrder(
                "partial",
                data,
                512 * 1024 * 1024,
                draft=(Segment(0, 2, "idle"),),
            ),
        )
        batch = accept_batch(orders, model, rule)
        assert not batch["rejected_windows"]
        assert not batch["memory_breaches"]
        dp, enumeration = batch["allocation_results"]
        for left, right in zip(dp, enumeration):
            assert left.legal == right.legal
            assert tuple((s.start, s.end, s.state) for s in left.best) == tuple(
                (s.start, s.end, s.state) for s in right.best
            )
            assert isclose(left.mass, right.mass, rel_tol=1e-9)
        messages = analyze(model, data)
    else:
        raise ValueError(flow)
    print(f"{flow} PASS (joint log mass {messages.log_mass:.9f})")


if __name__ == "__main__":
    main(sys.argv[1])
