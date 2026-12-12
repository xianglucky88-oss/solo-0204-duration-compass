"""Reestimate from full windows and publish an auditable evidence sequence.

A training run may carry confirmed interior boundaries on some windows. Those
boundaries constrain every inference the run performs -- initial evidence, EM
expectations and the published evidence -- so a batch whose annotations
contradict, or leave a window without a legal segmentation under a round's input
model, is refused in full with the window and annotation identities named. A
state group with no opportunity anywhere in the batch keeps its previous-round
duration distribution.
"""

from dataclasses import dataclass
from math import fsum, isclose

from .annotations import AnnotationError, admit, unpublishable
from .likelihood import analyze
from .logmath import ZERO
from .maximize import estimate
from .posterior import weights
from .stats import add, empty

EVIDENCE_TOL = 1e-9


@dataclass(frozen=True)
class Round:
    """One published round: the model, its joint evidence and per-window evidence."""

    index: int
    model: object
    evidence: float
    per_window: tuple


@dataclass(frozen=True)
class Training:
    model: object
    history: tuple
    rounds: tuple
    boundaries: tuple

    @property
    def final_evidence(self):
        return self.history[-1]


def _default_publish(index, model, evidence, per_window_evidence):
    return Round(index, model, evidence, per_window_evidence)


def _evidence(model, sequences, per_window, annotations):
    messages = tuple(
        analyze(model, sequence, boundaries)
        for sequence, boundaries in zip(sequences, per_window)
    )
    if any(message.log_mass == ZERO for message in messages):
        faults = unpublishable(model, sequences, per_window, annotations)
        if faults:
            raise AnnotationError(faults)
        raise ValueError("batch contains an impossible training window")
    return messages, fsum(message.log_mass for message in messages)


def _opportunity(messages):
    """Observer-state labels appearing in a positive-probability segment."""
    seen = set()
    for message in messages:
        labels = message.prepared.model.states
        for _, _, state, _ in weights(message):
            seen.add(labels[state])
    return frozenset(seen)


def _assert_monotone(history, objective):
    if not history:
        return
    previous = history[-1]
    if objective < previous - EVIDENCE_TOL * max(1.0, abs(previous)):
        raise ArithmeticError(
            f"training evidence decreased from {previous} to {objective}"
        )


def _assert_minimum(history, minimum):
    if minimum is None:
        return
    if history[-1] < minimum - EVIDENCE_TOL * max(1.0, abs(minimum)):
        raise ArithmeticError(
            f"final evidence {history[-1]} misses the preannounced minimum {minimum}"
        )


def _shards(count, stations, allocation):
    if allocation == "block":
        return partition(count, stations)
    if allocation == "stripe":
        if type(stations) is not int or stations < 1:
            raise ValueError("station count must be a positive integer")
        if stations > count:
            raise ValueError("cannot shard more stations than windows")
        return tuple(tuple(range(index, count, stations)) for index in range(stations))
    raise ValueError(f"unknown allocation {allocation!r}")


def _local(model, sequences, per_window, shard):
    counts = empty(model)
    for window in shard:
        add(counts, analyze(model, sequences[window], per_window[window]))
    return counts


def _merge(model, partials):
    merged = empty(model)
    merged.initial[:] = [fsum(rows) for rows in zip(*[p.initial for p in partials])]
    for field in ("transition", "durations", "emissions"):
        target = getattr(merged, field)
        for row_index, row in enumerate(target):
            for slot in range(len(row)):
                row[slot] = fsum(
                    getattr(partial, field)[row_index][slot] for partial in partials
                )
    return merged


def _train(model, sequences, per_window, annotations, steps, publish, shards, minimum):
    publish = publish or _default_publish
    history, rounds = [], []
    current = model
    for index in range(steps + 1):
        messages, objective = _evidence(current, sequences, per_window, annotations)
        _assert_monotone(history, objective)
        history.append(objective)
        rounds.append(
            publish(index, current, objective, tuple(m.log_mass for m in messages))
        )
        if index == steps:
            break
        opportunity = _opportunity(messages)
        if shards is None:
            counts = empty(current)
            for message in messages:
                add(counts, message)
        else:
            counts = _merge(
                current,
                [_local(current, sequences, per_window, shard) for shard in shards],
            )
        current = estimate(current, counts, opportunity=opportunity)
    _assert_minimum(history, minimum)
    return Training(current, tuple(history), tuple(rounds), per_window)


def _validate(model, sequences, steps, annotations):
    if not sequences:
        raise ValueError("training needs observations")
    if type(steps) is not int or steps < 0:
        raise ValueError("training needs nonnegative iteration count")
    samples, per_window, faults = admit(model, sequences, annotations)
    if faults:
        raise AnnotationError(faults)
    blocked = unpublishable(model, samples, per_window, annotations)
    if blocked:
        raise AnnotationError(blocked)
    return samples, per_window


def calibrate(model, sequences, steps, annotations=None, publish=None, minimum=None):
    """Train on full observation windows, honoring optional boundary annotations.

    ``annotations`` maps window indices to one annotation or a sequence of
    annotations. ``publish`` is an optional callable invoked once per round with
    ``(index, model, evidence, per_window_evidence)``; its return values form
    ``Training.rounds``. ``minimum`` is the preannounced final evidence floor.
    """
    samples, per_window = _validate(model, sequences, steps, annotations)
    return _train(
        model, samples, per_window, annotations, steps, publish, None, minimum
    )


def partition(count, stations):
    """Split window indices into ``stations`` contiguous, near-equal shards."""
    if type(stations) is not int or stations < 1:
        raise ValueError("station count must be a positive integer")
    if stations > count:
        raise ValueError("cannot shard more stations than windows")
    base, extra = divmod(count, stations)
    shards, start = [], 0
    for index in range(stations):
        stop = start + base + (1 if index < extra else 0)
        shards.append(tuple(range(start, stop)))
        start = stop
    return tuple(shards)


def federated(
    model,
    sequences,
    steps,
    annotations=None,
    stations=2,
    allocation="block",
    publish=None,
    minimum=None,
):
    """Same trainer and inputs, but each station sees only its own windows.

    Every round each station accumulates expected counts from its assigned
    windows, the counts are merged centrally, and one shared model is published.
    With the same initial model and round count this reproduces the centralized
    trajectory, because expected counts add across windows. ``allocation`` is
    ``"block"`` (contiguous shards) or ``"stripe"`` (interleaved windows).
    """
    samples, per_window = _validate(model, sequences, steps, annotations)
    shards = _shards(len(samples), stations, allocation)
    return _train(
        model, samples, per_window, annotations, steps, publish, shards, minimum
    )


def parameter_gap(left, right):
    """Largest absolute difference between two models' published parameters."""
    gap = 0.0
    for a, b in zip(left.initial, right.initial):
        gap = max(gap, abs(a - b))
    for field in ("transition", "durations", "emissions"):
        for a_row, b_row in zip(getattr(left, field), getattr(right, field)):
            for a, b in zip(a_row, b_row):
                gap = max(gap, abs(a - b))
    return gap


def evidence_gap(central, other):
    """Per-round evidence discrepancy against the centralized value."""
    return tuple(abs(a.evidence - b.evidence) for a, b in zip(central.rounds, other.rounds))


def audit_rounds(training, sequences, per_window, tol=EVIDENCE_TOL):
    """Re-derive every round's evidence from that round's own published model.

    Each published round is checked against the same-version windows; the final
    round is additionally compared with ``training.final_evidence``.
    """
    recomputed = []
    for published in training.rounds:
        joint = fsum(
            analyze(published.model, sequence, boundaries).log_mass
            for sequence, boundaries in zip(sequences, per_window)
        )
        allowed = max(tol, tol * abs(published.evidence))
        if abs(joint - published.evidence) > allowed:
            raise ArithmeticError(
                f"round {published.index} evidence {published.evidence} does not "
                f"match recomputation {joint} from its own model"
            )
        recomputed.append(joint)
    if not isclose(
        recomputed[-1], training.final_evidence, rel_tol=tol, abs_tol=tol
    ):
        raise ArithmeticError(
            f"final published evidence {training.final_evidence} does not match "
            f"the recomputation {recomputed[-1]}"
        )
    return tuple(recomputed)


def compare(central, other, evidence_tol=EVIDENCE_TOL, parameter_tol=EVIDENCE_TOL):
    """Confirm two trajectories agree round by round within the stated tolerances.

    A finite evidence error may not exceed ``max(evidence_tol, evidence_tol *
    |central evidence|)``; parameters must stay within ``parameter_tol``.
    """
    if len(central.rounds) != len(other.rounds):
        raise ArithmeticError("training trajectories publish different round counts")
    for left, right in zip(central.rounds, other.rounds):
        allowed = max(evidence_tol, evidence_tol * abs(left.evidence))
        if abs(left.evidence - right.evidence) > allowed:
            raise ArithmeticError(
                f"round {left.index} evidence differs by "
                f"{abs(left.evidence - right.evidence)} beyond {allowed}"
            )
        if parameter_gap(left.model, right.model) > parameter_tol:
            raise ArithmeticError(
                f"round {left.index} parameters differ beyond {parameter_tol}"
            )
    return True
