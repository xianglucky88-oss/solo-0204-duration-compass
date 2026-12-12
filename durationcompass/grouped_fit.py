"""EM training for shared-duration grouped models with boundary annotations.

The E-step uses the annotation-constrained forward/backward messages in
:mod:`durationcompass.annotated`.  Duration sufficient statistics are pooled
across every state in a duration group; all other parameter rows remain
state-specific.  A group with zero expected segment mass keeps its previous
duration law.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, log
from typing import Mapping, Sequence

from .annotated import (
    AnnotationIssue,
    AnnotatedAnalysis,
    BatchRejected,
    Window,
    analyze_annotated,
)
from .grouped import DurationGroup, GroupedModel
from .logmath import ZERO


EVIDENCE_TOLERANCE = 1e-9


def evidence_tolerance(value: float) -> float:
    """Finite-evidence comparison tolerance requested by the work order."""

    return max(EVIDENCE_TOLERANCE, EVIDENCE_TOLERANCE * abs(value))


@dataclass
class GroupedCounts:
    initial: list[float]
    transition: list[list[float]]
    duration: list[list[float]]
    emissions: list[list[float]]

    def add(self, other: "GroupedCounts") -> None:
        for i, value in enumerate(other.initial):
            self.initial[i] += value
        for i, rows in enumerate(other.transition):
            for j, value in enumerate(rows):
                self.transition[i][j] += value
        for i, rows in enumerate(other.duration):
            for j, value in enumerate(rows):
                self.duration[i][j] += value
        for i, rows in enumerate(other.emissions):
            for j, value in enumerate(rows):
                self.emissions[i][j] += value


def empty_counts(model: GroupedModel) -> GroupedCounts:
    return GroupedCounts(
        [0.0] * model.n_states,
        [[0.0] * model.n_states for _ in range(model.n_states)],
        [[0.0] * len(group.lengths) for group in model.groups],
        [[0.0] * len(model.symbols) for _ in range(model.n_states)],
    )


@dataclass(frozen=True)
class WindowEvaluation:
    window: Window
    analysis: AnnotatedAnalysis
    counts: GroupedCounts


@dataclass(frozen=True)
class BatchEvaluation:
    windows: tuple[Window, ...]
    evaluations: tuple[WindowEvaluation, ...]
    counts: GroupedCounts
    window_log_evidence: tuple[tuple[str, float], ...]
    log_evidence: float
    group_opportunity: tuple[bool, ...]


def counts_from_analysis(model: GroupedModel, analysis: AnnotatedAnalysis) -> GroupedCounts:
    counts = empty_counts(model)
    for segment in analysis.segment_masses:
        if segment.start == 0:
            counts.initial[segment.state] += segment.mass
        counts.duration[segment.group][segment.length_index] += segment.mass
        for position in range(segment.start, segment.end):
            token = analysis.tokens[position]
            if token is not None:
                counts.emissions[segment.state][token] += segment.mass

    log_mass = analysis.log_mass
    length = analysis.length
    for boundary in range(1, length):
        for previous in range(model.n_states):
            forward = analysis.finish[boundary][previous]
            if forward == ZERO:
                continue
            for state in range(model.n_states):
                transition_probability = model.transition[previous][state]
                backward = analysis.next_state[boundary][state]
                if transition_probability <= 0.0 or backward == ZERO:
                    continue
                joint = forward + log(transition_probability) + backward
                if joint == ZERO:
                    continue
                counts.transition[previous][state] += exp(joint - log_mass)
    return counts


def evaluate_window(model: GroupedModel, window: Window) -> WindowEvaluation:
    analysis = analyze_annotated(model, window)
    counts = (
        counts_from_analysis(model, analysis)
        if analysis.log_mass != ZERO
        else empty_counts(model)
    )
    return WindowEvaluation(window, analysis, counts)


def evaluate_windows(model: GroupedModel, windows: Sequence[Window]) -> BatchEvaluation:
    ordered = tuple(windows)
    evaluations: list[WindowEvaluation] = []
    counts = empty_counts(model)
    window_logs: list[tuple[str, float]] = []
    for window in ordered:
        evaluation = evaluate_window(model, window)
        evaluations.append(evaluation)
        counts.add(evaluation.counts)
        window_logs.append((window.id, evaluation.analysis.log_mass))

    total_log = fsum(value for _, value in window_logs)
    group_opportunity = tuple(fsum(row) > 0.0 for row in counts.duration)
    return BatchEvaluation(
        windows=ordered,
        evaluations=tuple(evaluations),
        counts=counts,
        window_log_evidence=tuple(window_logs),
        log_evidence=total_log,
        group_opportunity=group_opportunity,
    )


def _update_probability_row(previous: Sequence[float], expected: Sequence[float]) -> tuple[float, ...]:
    scale = fsum(expected)
    if scale == 0.0:
        return tuple(previous)
    return tuple(value / scale for value in expected)


def update_grouped_model(model: GroupedModel, counts: GroupedCounts) -> GroupedModel:
    initial = _update_probability_row(model.initial, counts.initial)
    transition = tuple(
        _update_probability_row(model.transition[source], counts.transition[source])
        for source in range(model.n_states)
    )
    emissions = tuple(
        _update_probability_row(model.emissions[state], counts.emissions[state])
        for state in range(model.n_states)
    )

    groups: list[DurationGroup] = []
    for group_index, group in enumerate(model.groups):
        expected_duration = counts.duration[group_index]
        duration_scale = fsum(expected_duration)
        if duration_scale == 0.0:
            # Explicit work-order rule: a group with no feasible segment keeps
            # the previous round's shared duration law.
            new_duration = group.duration
        else:
            new_duration = tuple(value / duration_scale for value in expected_duration)
        groups.append(
            DurationGroup(
                id=group.id,
                state_indices=group.state_indices,
                lengths=group.lengths,
                duration=new_duration,
            )
        )

    return GroupedModel(
        states=model.states,
        symbols=model.symbols,
        initial=initial,
        transition=transition,
        emissions=emissions,
        groups=tuple(groups),
    )


@dataclass(frozen=True)
class RoundRecord:
    round: int
    model: GroupedModel
    log_evidence: float
    window_log_evidence: tuple[tuple[str, float], ...]
    group_opportunity: tuple[bool, ...]


@dataclass(frozen=True)
class GroupedTraining:
    work_order_id: str
    rounds: int
    initial_model: GroupedModel
    records: tuple[RoundRecord, ...]

    @property
    def final_model(self) -> GroupedModel:
        return self.records[-1].model

    @property
    def evidence_history(self) -> tuple[float, ...]:
        return tuple(record.log_evidence for record in self.records)


def _reject_impossible(evaluation: BatchEvaluation) -> None:
    bad = [
        item
        for item in evaluation.evaluations
        if item.analysis.log_mass == ZERO
    ]
    if not bad:
        return
    issues = [
        AnnotationIssue(
            window_id=item.window.id,
            annotation_ids=tuple(annotation.id for annotation in item.window.annotations),
            reason="window_has_no_positive_annotated_segmentation",
            details={
                "observations": list(item.window.observations),
                "forced_boundaries": list(item.analysis.forced_boundaries),
            },
        )
        for item in bad
    ]
    raise BatchRejected(issues)


def _check_monotonic(history: Sequence[float], new_evidence: float) -> None:
    if not history:
        return
    previous = history[-1]
    tolerance = evidence_tolerance(previous)
    if new_evidence < previous - tolerance:
        raise ArithmeticError(
            f"annotated batch evidence decreased: {previous!r} -> {new_evidence!r} "
            f"(tolerance {tolerance!r})"
        )


def train_grouped(
    model: GroupedModel,
    windows: Sequence[Window],
    rounds: int,
    work_order_id: str = "central",
) -> GroupedTraining:
    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    if not tuple(windows):
        raise ValueError("training requires at least one window")

    records: list[RoundRecord] = []
    current = model
    history: list[float] = []
    for round_index in range(rounds + 1):
        evaluation = evaluate_windows(current, windows)
        _reject_impossible(evaluation)
        _check_monotonic(history, evaluation.log_evidence)
        history.append(evaluation.log_evidence)
        records.append(
            RoundRecord(
                round=round_index,
                model=current,
                log_evidence=evaluation.log_evidence,
                window_log_evidence=evaluation.window_log_evidence,
                group_opportunity=evaluation.group_opportunity,
            )
        )
        if round_index < rounds:
            current = update_grouped_model(current, evaluation.counts)

    return GroupedTraining(work_order_id, rounds, model, tuple(records))


@dataclass(frozen=True)
class StationContribution:
    station_id: str
    window_ids: tuple[str, ...]
    evaluation: BatchEvaluation
    counts: GroupedCounts


def evaluate_station_partition(
    model: GroupedModel,
    assignment: Mapping[str, Sequence[Window]],
) -> tuple[StationContribution, ...]:
    contributions: list[StationContribution] = []
    for station_id, station_windows in assignment.items():
        evaluation = evaluate_windows(model, station_windows)
        contributions.append(
            StationContribution(
                station_id=str(station_id),
                window_ids=tuple(window.id for window in station_windows),
                evaluation=evaluation,
                counts=evaluation.counts,
            )
        )
    return tuple(contributions)


def merge_station_counts(
    model: GroupedModel, contributions: Sequence[StationContribution]
) -> GroupedCounts:
    merged = empty_counts(model)
    for contribution in contributions:
        merged.add(contribution.counts)
    return merged


def train_partitioned(
    model: GroupedModel,
    windows: Sequence[Window],
    rounds: int,
    assignments: Mapping[str, Sequence[str]],
    windows_by_id: Mapping[str, Window],
    allocation_id: str,
) -> GroupedTraining:
    """Run the same EM trainer using whole-window station assignments.

    Each station evaluates its complete windows with the shared trainer; the
    coordinator merges sufficient statistics in station order and performs the
    identical grouped M-step.  Evidence is reduced from per-window values in
    canonical batch order.
    """

    if type(rounds) is not int or rounds < 0:
        raise ValueError("rounds must be a nonnegative integer")
    ordered_windows = tuple(windows)
    ordered_ids = tuple(window.id for window in ordered_windows)
    assigned_ids = tuple(
        window_id
        for station_ids in assignments.values()
        for window_id in station_ids
    )
    if sorted(assigned_ids) != sorted(ordered_ids) or len(assigned_ids) != len(set(assigned_ids)):
        raise ValueError("station assignment must partition every whole window exactly once")

    records: list[RoundRecord] = []
    history: list[float] = []
    current = model
    for round_index in range(rounds + 1):
        station_assignments: dict[str, tuple[Window, ...]] = {}
        for station_id, ids in assignments.items():
            station_assignments[station_id] = tuple(windows_by_id[window_id] for window_id in ids)
        contributions = evaluate_station_partition(current, station_assignments)
        counts = merge_station_counts(current, contributions)

        window_logs_by_id = {
            window_id: evidence
            for contribution in contributions
            for window_id, evidence in contribution.evaluation.window_log_evidence
        }
        window_log_evidence = tuple(
            (window_id, window_logs_by_id[window_id]) for window_id in ordered_ids
        )
        total_log = fsum(value for _, value in window_log_evidence)
        group_opportunity = tuple(fsum(row) > 0.0 for row in counts.duration)

        bad = [
            contribution.evaluation
            for contribution in contributions
            if contribution.evaluation.log_evidence == ZERO
            or any(item.analysis.log_mass == ZERO for item in contribution.evaluation.evaluations)
        ]
        if bad:
            issues = []
            for evaluation in bad:
                for item in evaluation.evaluations:
                    if item.analysis.log_mass == ZERO:
                        issues.append(AnnotationIssue(
                            window_id=item.window.id,
                            annotation_ids=tuple(a.id for a in item.window.annotations),
                            reason="window_has_no_positive_annotated_segmentation",
                            details={"forced_boundaries": list(item.analysis.forced_boundaries)},
                        ))
            raise BatchRejected(issues)

        _check_monotonic(history, total_log)
        history.append(total_log)
        records.append(RoundRecord(
            round=round_index,
            model=current,
            log_evidence=total_log,
            window_log_evidence=window_log_evidence,
            group_opportunity=group_opportunity,
        ))
        if round_index < rounds:
            current = update_grouped_model(current, counts)

    return GroupedTraining(allocation_id, rounds, model, tuple(records))
