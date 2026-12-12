"""Boundary-annotated inference for :class:`GroupedModel`.

Annotations are integer frame boundaries in half-open window coordinates.
Every accepted annotation is a mandatory segment ending/starting boundary.
The forward/backward equations are evaluated separately between consecutive
mandatory boundaries and composed with the ordinary state transition law at
those boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import exp, log
from typing import Any, Optional, Sequence
from collections.abc import Mapping

from .emission import prefix as emission_prefix, window as emission_window
from .grouped import GroupedModel
from .logmath import ZERO, logarithms, total


@dataclass(frozen=True)
class Annotation:
    id: str
    boundary: int


@dataclass(frozen=True)
class Window:
    id: str
    observations: tuple[Optional[str], ...]
    annotations: tuple[Annotation, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Window":
        if not isinstance(data, Mapping):
            raise ValueError("window must be an object")
        window_id = str(data.get("id", data.get("window_id", "")))
        if not window_id:
            raise ValueError("window requires a nonempty id")
        raw_observations = data.get("observations", data.get("readings"))
        if raw_observations is None or not isinstance(raw_observations, (list, tuple)):
            raise ValueError(f"window {window_id!r} requires an observations list")
        observations = tuple(
            None if item is None else str(item) for item in raw_observations
        )
        raw_annotations = data.get("annotations", data.get("boundary_annotations", ()))
        if raw_annotations is None:
            raw_annotations = ()
        if not isinstance(raw_annotations, (list, tuple)):
            raise ValueError(f"window {window_id!r} annotations must be a list")
        annotations = tuple(annotation_from_dict(item, window_id, index)
                           for index, item in enumerate(raw_annotations))
        return cls(window_id, observations, annotations)


def annotation_from_dict(item: Any, window_id: str, index: int) -> Annotation:
    if isinstance(item, Annotation):
        return item
    if isinstance(item, Mapping):
        raw_id = item.get("id", item.get("annotation_id", item.get("identity")))
        if raw_id is None:
            raw_id = f"{window_id}:annotation-{index + 1}"
        annotation_id = str(raw_id)
        raw_boundary = item.get(
            "boundary", item.get("frame", item.get("position", item.get("index")))
        )
    elif isinstance(item, (list, tuple)) and len(item) == 2:
        annotation_id, raw_boundary = item
        annotation_id = str(annotation_id)
    else:
        raise AnnotationRejected(
            (AnnotationIssue(
                window_id=window_id,
                annotation_ids=(f"<annotation-{index + 1}>",),
                reason="malformed_annotation",
                details={"index": index, "value": repr(item)},
            ),)
        )
    if not annotation_id:
        raise AnnotationRejected(
            (AnnotationIssue(
                window_id=window_id,
                annotation_ids=(f"<annotation-{index + 1}>",),
                reason="empty_annotation_id",
                details={"index": index},
            ),)
        )
    # bool is a subclass of int but is not an integer frame registration.
    if isinstance(raw_boundary, bool) or not isinstance(raw_boundary, int):
        raise AnnotationRejected(
            (AnnotationIssue(
                window_id=window_id,
                annotation_ids=(annotation_id,),
                reason="boundary_not_integer",
                details={"boundary": raw_boundary},
            ),)
        )
    return Annotation(annotation_id, raw_boundary)


@dataclass(frozen=True)
class AnnotationIssue:
    window_id: str
    annotation_ids: tuple[str, ...]
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def message(self) -> str:
        ids = ", ".join(self.annotation_ids)
        return (
            f"window {self.window_id!r}: {self.reason} for annotation(s) "
            f"[{ids}] details={self.details}"
        )


class AnnotationRejected(ValueError):
    """One or more annotation registrations are contradictory or invalid."""

    def __init__(self, issues: Sequence[AnnotationIssue]):
        self.issues = tuple(issues)
        super().__init__("; ".join(issue.message() for issue in self.issues))


class BatchRejected(ValueError):
    """A batch cannot be published because its annotations/windows are infeasible."""

    def __init__(self, issues: Sequence[AnnotationIssue]):
        self.issues = tuple(issues)
        super().__init__("; ".join(issue.message() for issue in self.issues))


def validate_all_annotations(windows: Sequence[Window]) -> None:
    """Validate every window and aggregate all registration issues."""

    issues: list[AnnotationIssue] = []
    for window in windows:
        try:
            validate_annotations(window, len(window.observations))
        except AnnotationRejected as error:
            issues.extend(error.issues)
    if issues:
        raise AnnotationRejected(issues)


def validate_annotations(window: Window, length: int) -> tuple[int, ...]:
    """Validate registration and return sorted unique interior forced boundaries."""

    issues: list[AnnotationIssue] = []
    seen: dict[str, int] = {}
    boundaries: list[int] = []
    for annotation in window.annotations:
        aid = annotation.id
        boundary = annotation.boundary
        if aid in seen:
            if seen[aid] == boundary:
                issues.append(AnnotationIssue(
                    window.id, (aid,), "duplicate_annotation_identity",
                    {"boundary": boundary},
                ))
            else:
                issues.append(AnnotationIssue(
                    window.id, (aid,), "conflicting_annotation_boundaries",
                    {"boundaries": [seen[aid], boundary]},
                ))
            continue
        if boundary < 0 or boundary > length:
            issues.append(AnnotationIssue(
                window.id, (aid,), "boundary_out_of_window",
                {"boundary": boundary, "window_length": length},
            ))
            continue
        seen[aid] = boundary
        boundaries.append(boundary)
    if issues:
        raise AnnotationRejected(issues)
    return tuple(sorted({b for b in boundaries if 0 < b < length}))


@dataclass(frozen=True)
class SegmentMass:
    start: int
    end: int
    state: int
    group: int
    length_index: int
    mass: float

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class AnnotatedAnalysis:
    window: Window
    tokens: tuple[Optional[int], ...]
    forced_boundaries: tuple[int, ...]
    log_mass: float
    enter: tuple[tuple[float, ...], ...]
    finish: tuple[tuple[float, ...], ...]
    next_state: tuple[tuple[float, ...], ...]
    after: tuple[tuple[float, ...], ...]
    segment_masses: tuple[SegmentMass, ...]

    @property
    def length(self) -> int:
        return len(self.tokens)


def bind_tokens(model: GroupedModel, observations: Sequence[Optional[str]]) -> tuple[Optional[int], ...]:
    alphabet = {symbol: i for i, symbol in enumerate(model.symbols)}
    tokens: list[Optional[int]] = []
    for item in observations:
        if item is None:
            tokens.append(None)
        else:
            try:
                tokens.append(alphabet[item])
            except KeyError as exc:
                raise ValueError(
                    f"window {getattr(observations, 'window_id', '<unknown>')!r}: "
                    f"unknown observation symbol {item!r}"
                ) from exc
    return tuple(tokens)


def _segment_log_score(
    model: GroupedModel,
    tokens: Sequence[Optional[int]],
    emission_packed: tuple[tuple[float, tuple[int, ...]], ...],
    duration_logs: tuple[tuple[float, ...], ...],
    length_index_by_state: tuple[dict[int, int], ...],
    state: int,
    start: int,
    end: int,
) -> float:
    length = end - start
    length_index = length_index_by_state[state].get(length)
    if length_index is None:
        return ZERO
    duration_score = duration_logs[model.group_of_state[state]][length_index]
    reading_score = emission_window(emission_packed[state], start, end)
    return duration_score + reading_score


def analyze_annotated(model: GroupedModel, window: Window) -> AnnotatedAnalysis:
    if not window.id:
        raise ValueError("window id is required")
    length = len(window.observations)
    if length == 0:
        raise ValueError(f"window {window.id!r} must be nonempty")
    forced = validate_annotations(window, length)
    tokens = bind_tokens(model, window.observations)

    state_count = model.n_states
    init_log = logarithms(model.initial)
    trans_log = tuple(logarithms(row) for row in model.transition)
    duration_logs = tuple(logarithms(group.duration) for group in model.groups)
    emission_packed = emission_prefix(model, tokens)
    length_index_by_state = tuple(
        {length: index for index, length in enumerate(model.group_for_state(s).lengths)}
        for s in range(state_count)
    )

    def score(state: int, start: int, end: int) -> float:
        return _segment_log_score(
            model, tokens, emission_packed, duration_logs,
            length_index_by_state, state, start, end,
        )

    anchors = (0,) + forced + (length,)
    enter = [[ZERO for _ in range(state_count)] for _ in range(length + 1)]
    finish = [[ZERO for _ in range(state_count)] for _ in range(length + 1)]
    next_state = [[ZERO for _ in range(state_count)] for _ in range(length + 1)]
    after = [[ZERO for _ in range(state_count)] for _ in range(length + 1)]

    # Forward composition over mandatory-boundary blocks.
    block_ends: list[tuple[int, tuple[float, ...]]] = []
    for block_index, (left, right) in enumerate(zip(anchors[:-1], anchors[1:])):
        if block_index == 0:
            q = init_log
        else:
            previous_end_state = tuple(finish[left][s] for s in range(state_count))
            q = tuple(
                total(previous_end_state[k] + trans_log[k][s] for k in range(state_count))
                for s in range(state_count)
            )
        enter[left] = tuple(q)

        for end in range(left + 1, right + 1):
            for state in range(state_count):
                candidates = []
                for length_value in model.group_for_state(state).lengths:
                    start = end - length_value
                    if start < left:
                        continue
                    value = enter[start][state] + score(state, start, end)
                    if value != ZERO:
                        candidates.append(value)
                finish[end][state] = total(candidates)
            if end < right:
                enter[end] = tuple(
                    total(finish[end][k] + trans_log[k][s] for k in range(state_count))
                    for s in range(state_count)
                )
        block_ends.append((right, tuple(finish[right])))

    log_mass = total(finish[length])

    # Backward composition, processing blocks from the final window end backwards.
    external_after = (0.0,) * state_count
    for block_index in range(len(anchors) - 2, -1, -1):
        left, right = anchors[block_index], anchors[block_index + 1]
        after[right] = tuple(external_after)
        for start in range(right - 1, left - 1, -1):
            for state in range(state_count):
                candidates = []
                for length_value in model.group_for_state(state).lengths:
                    end = start + length_value
                    if end > right:
                        continue
                    value = score(state, start, end) + after[end][state]
                    if value != ZERO:
                        candidates.append(value)
                next_state[start][state] = total(candidates)
            after[start] = tuple(
                total(next_state[start][state] + trans_log[k][state]
                      for state in range(state_count))
                for k in range(state_count)
            )
        external_after = tuple(after[left])

    if log_mass == ZERO:
        return AnnotatedAnalysis(
            window=window, tokens=tokens, forced_boundaries=forced,
            log_mass=ZERO,
            enter=tuple(tuple(row) for row in enter),
            finish=tuple(tuple(row) for row in finish),
            next_state=tuple(tuple(row) for row in next_state),
            after=tuple(tuple(row) for row in after),
            segment_masses=(),
        )

    segment_masses: list[SegmentMass] = []
    for left, right in zip(anchors[:-1], anchors[1:]):
        for start in range(left, right):
            for state in range(state_count):
                group = model.group_of_state[state]
                for length_index, length_value in enumerate(model.groups[group].lengths):
                    end = start + length_value
                    if end > right:
                        continue
                    joint = enter[start][state] + score(state, start, end) + after[end][state]
                    if joint == ZERO:
                        continue
                    mass = exp(joint - log_mass)
                    if mass > 0.0:
                        segment_masses.append(
                            SegmentMass(start, end, state, group, length_index, mass)
                        )

    return AnnotatedAnalysis(
        window=window, tokens=tokens, forced_boundaries=forced,
        log_mass=log_mass,
        enter=tuple(tuple(row) for row in enter),
        finish=tuple(tuple(row) for row in finish),
        next_state=tuple(tuple(row) for row in next_state),
        after=tuple(tuple(row) for row in after),
        segment_masses=tuple(segment_masses),
    )


def annotated_evidence(model: GroupedModel, window: Window) -> float:
    return analyze_annotated(model, window).log_mass


def enumerate_annotated_paths(
    model: GroupedModel,
    window: Window,
    limit: int = 100_000,
) -> tuple[tuple[tuple[tuple[int, int, int], ...], float], ...]:
    """Independent exhaustive enumeration for small annotated windows.

    Returns ``(segments, log_joint_score)`` where each segment is
    ``(start, end, state_index)``.
    """

    length = len(window.observations)
    forced = set(validate_annotations(window, length))
    tokens = bind_tokens(model, window.observations)
    results: list[tuple[tuple[tuple[int, int, int], ...], float]] = []
    examined = 0

    def emission_log(state: int, start: int, end: int) -> float:
        total_log = 0.0
        for pos in range(start, end):
            token = tokens[pos]
            if token is None:
                continue
            probability = model.emissions[state][token]
            if probability <= 0.0:
                return ZERO
            total_log += log(probability)
        return total_log

    def explore(start: int, previous: Optional[int], path: tuple, score: float) -> None:
        nonlocal examined
        examined += 1
        if examined > limit:
            raise ValueError("annotated reference path limit exceeded")
        if start == length:
            results.append((path, score))
            return
        for state in range(model.n_states):
            start_factor = (
                model.initial[state] if previous is None
                else model.transition[previous][state]
            )
            if start_factor <= 0.0:
                continue
            group = model.group_for_state(state)
            for length_index, duration_probability in enumerate(group.duration):
                duration = group.lengths[length_index]
                end = start + duration
                if end > length or duration_probability <= 0.0:
                    continue
                if any(start < boundary < end for boundary in forced):
                    continue
                reading = emission_log(state, start, end)
                if reading == ZERO:
                    continue
                next_score = (
                    score + log(start_factor) + log(duration_probability) + reading
                )
                explore(
                    end, state,
                    path + ((start, end, state),),
                    next_score,
                )

    explore(0, None, (), 0.0)
    return tuple(results)
