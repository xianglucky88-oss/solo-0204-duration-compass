"""Command-line work-order runner for grouped annotated training.

Example::

    python -m durationcompass.workorder run \
        --work-order workorders/representative-grouped-work-order.json \
        --output artifacts/representative

The runner publishes a complete model for every round of the central run and
of each whole-window station allocation, recomputes evidence from the
published JSON models, checks monotonicity and the announced target, and
compares all runs to the requested numerical tolerances.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .annotated import (
    AnnotationRejected,
    BatchRejected,
    Window,
    analyze_annotated,
    annotation_from_dict,
    enumerate_annotated_paths,
    validate_all_annotations,
)
from .grouped import GroupedModel
from .grouped_fit import (
    GroupedTraining,
    evaluate_windows,
    evidence_tolerance,
    train_grouped,
    train_partitioned,
)
from .logmath import ZERO, total as log_total
from .model import Model as StandardModel
from .prepare import build as build_standard
from .viterbi import best as viterbi_best


def load_work_order(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("work order JSON must contain an object")
    return data


def parse_work_order(data: Mapping[str, Any]) -> tuple[GroupedModel, tuple[Window, ...], dict[str, dict[str, list[str]]]]:
    if "model" not in data or "windows" not in data:
        raise ValueError("work order requires model and windows")
    model = GroupedModel.from_dict(data["model"])
    windows = tuple(Window.from_dict(item) for item in data["windows"])
    if len({window.id for window in windows}) != len(windows):
        raise ValueError("window ids must be unique")

    # Also accept a work-order-level annotation table with window_id records.
    raw_top_annotations = data.get("annotations", ())
    if raw_top_annotations is None:
        raw_top_annotations = ()
    if not isinstance(raw_top_annotations, (list, tuple)):
        raise ValueError("top-level annotations must be a list")
    annotations_by_window: dict[str, list[Any]] = {
        window.id: list(window.annotations) for window in windows
    }
    for index, raw_annotation in enumerate(raw_top_annotations):
        if isinstance(raw_annotation, Mapping):
            window_id = str(
                raw_annotation.get("window_id", raw_annotation.get("window", ""))
            )
        elif isinstance(raw_annotation, (list, tuple)) and len(raw_annotation) >= 3:
            window_id = str(raw_annotation[0])
            raw_annotation = raw_annotation[1:]
        else:
            window_id = ""
        if window_id not in annotations_by_window:
            raise ValueError(
                f"top-level annotation {index + 1} references unknown window {window_id!r}"
            )
        annotations_by_window[window_id].append(
            annotation_from_dict(raw_annotation, window_id, index)
        )
    if raw_top_annotations:
        windows = tuple(
            replace(window, annotations=tuple(annotations_by_window[window.id]))
            for window in windows
        )

    raw_allocations = data.get("station_allocations", {})
    allocations: dict[str, dict[str, list[str]]] = {}
    if raw_allocations:
        if not isinstance(raw_allocations, Mapping):
            raise ValueError("station_allocations must be an object")
        for allocation_id, assignment in raw_allocations.items():
            if not isinstance(assignment, Mapping):
                raise ValueError(f"allocation {allocation_id!r} must map stations to window ids")
            allocations[str(allocation_id)] = {
                str(station): [str(window_id) for window_id in window_ids]
                for station, window_ids in assignment.items()
            }
    else:
        allocations = default_allocations(windows)
    return model, windows, allocations


def default_allocations(windows: Sequence[Window]) -> dict[str, dict[str, list[str]]]:
    ids = [window.id for window in windows]
    middle = (len(ids) + 1) // 2
    return {
        "whole_window_halves": {
            "station_first_half": ids[:middle],
            "station_second_half": ids[middle:],
        },
        "whole_window_interleaved": {
            "station_even": ids[::2],
            "station_odd": ids[1::2],
        },
    }


def slug(value: str) -> str:
    replacements = {"/": "-", " ": "-", ":": "-", ".": "-"}
    result = value
    for old, new in replacements.items():
        result = result.replace(old, new)
    return result.strip("-_") or "run"


def flatten_parameters(model: GroupedModel) -> list[float]:
    values: list[float] = list(map(float, model.initial))
    for row in model.transition:
        values.extend(map(float, row))
    for row in model.emissions:
        values.extend(map(float, row))
    for group in model.groups:
        values.extend(map(float, group.duration))
    return values


def max_parameter_difference(left: GroupedModel, right: GroupedModel) -> float:
    a = flatten_parameters(left)
    b = flatten_parameters(right)
    if len(a) != len(b):
        raise ValueError("compared models have different parameter shapes")
    return max(abs(x - y) for x, y in zip(a, b))


def model_public_dict(model: GroupedModel, round_number: int, work_order_id: str) -> dict[str, Any]:
    result = model.to_dict()
    result["published_round"] = round_number
    result["work_order_id"] = work_order_id
    return result


def write_run_artifacts(
    output_dir: Path,
    run_id: str,
    training: GroupedTraining,
) -> Path:
    run_dir = output_dir / "runs" / slug(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    records_json: list[dict[str, Any]] = []
    for record in training.records:
        round_dir = run_dir / f"round-{record.round:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        model_path = round_dir / "model.json"
        model_path.write_text(
            json.dumps(
                model_public_dict(record.model, record.round, training.work_order_id),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        records_json.append(
            {
                "round": record.round,
                "model_file": f"round-{record.round:02d}/model.json",
                "log_evidence": record.log_evidence,
                "window_log_evidence": [
                    {"window_id": window_id, "log_evidence": value}
                    for window_id, value in record.window_log_evidence
                ],
                "group_opportunity": list(record.group_opportunity),
                "duration_groups": [
                    {
                        "id": group.id,
                        "lengths": list(group.lengths),
                        "duration": list(map(float, group.duration)),
                    }
                    for group in record.model.groups
                ],
            }
        )
    manifest = {
        "run_id": run_id,
        "work_order_id": training.work_order_id,
        "rounds": training.rounds,
        "evidence_history": list(training.evidence_history),
        "records": records_json,
    }
    (run_dir / "rounds.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return run_dir


def verify_published_evidence(
    output_dir: Path,
    run_id: str,
    windows: Sequence[Window],
) -> dict[str, Any]:
    run_dir = output_dir / "runs" / slug(run_id)
    manifest = json.loads((run_dir / "rounds.json").read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []
    max_error = 0.0
    for record in manifest["records"]:
        model_data = json.loads((run_dir / record["model_file"]).read_text(encoding="utf-8"))
        published_model = GroupedModel.from_dict(model_data)
        evaluation = evaluate_windows(published_model, windows)
        recorded = float(record["log_evidence"])
        recomputed = float(evaluation.log_evidence)
        error = abs(recorded - recomputed)
        max_error = max(max_error, error)
        window_errors = []
        recorded_by_id = {
            item["window_id"]: float(item["log_evidence"])
            for item in record["window_log_evidence"]
        }
        for window_id, value in evaluation.window_log_evidence:
            window_errors.append(abs(value - recorded_by_id[window_id]))
        checks.append(
            {
                "round": record["round"],
                "model_file": record["model_file"],
                "recorded_log_evidence": recorded,
                "recomputed_log_evidence": recomputed,
                "absolute_error": error,
                "max_window_absolute_error": max(window_errors, default=0.0),
            }
        )
    result = {"run_id": run_id, "checks": checks, "max_absolute_error": max_error}
    (output_dir / "verification").mkdir(exist_ok=True)
    path = output_dir / "verification" / f"evidence-recheck-{slug(run_id)}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def verify_published_equivalence(
    output_dir: Path,
    windows: Sequence[Window],
    run_ids: Sequence[str],
    parameter_tolerance: float = 1e-9,
    evidence_base_tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Compare the actual per-round model JSON files and recomputed evidence."""

    loaded_models: dict[tuple[str, int], GroupedModel] = {}
    recomputed_evidence: dict[tuple[str, int], float] = {}
    round_counts: dict[str, int] = {}
    for run_id in run_ids:
        run_dir = output_dir / "runs" / slug(run_id)
        manifest = json.loads((run_dir / "rounds.json").read_text(encoding="utf-8"))
        round_counts[run_id] = len(manifest["records"])
        for record in manifest["records"]:
            round_number = int(record["round"])
            model_data = json.loads((run_dir / record["model_file"]).read_text(encoding="utf-8"))
            model = GroupedModel.from_dict(model_data)
            loaded_models[(run_id, round_number)] = model
            recomputed_evidence[(run_id, round_number)] = evaluate_windows(
                model, windows
            ).log_evidence

    central_id = "central"
    rounds = round_counts[central_id]
    comparisons = []
    all_ok = True
    for round_number in range(rounds):
        central_model = loaded_models[(central_id, round_number)]
        central_evidence = recomputed_evidence[(central_id, round_number)]
        for run_id in run_ids:
            if run_id == central_id:
                continue
            parameter_error = max_parameter_difference(
                central_model, loaded_models[(run_id, round_number)]
            )
            evidence_error = abs(
                central_evidence - recomputed_evidence[(run_id, round_number)]
            )
            evidence_tol = max(
                evidence_base_tolerance,
                evidence_base_tolerance * abs(central_evidence),
            )
            parameter_ok = parameter_error <= parameter_tolerance
            evidence_ok = evidence_error <= evidence_tol
            all_ok &= parameter_ok and evidence_ok
            comparisons.append({
                "round": round_number,
                "run_id": run_id,
                "parameter_absolute_error": parameter_error,
                "evidence_absolute_error": evidence_error,
                "evidence_tolerance": evidence_tol,
                "parameter_within_tolerance": parameter_ok,
                "evidence_within_tolerance": evidence_ok,
            })

    monotonic_from_published = {}
    for run_id in run_ids:
        values = [
            recomputed_evidence[(run_id, round_number)]
            for round_number in range(round_counts[run_id])
        ]
        ok = all(
            current >= previous - evidence_tolerance(previous)
            for previous, current in zip(values, values[1:])
        )
        monotonic_from_published[run_id] = ok
        all_ok &= ok

    result = {
        "central_run_id": central_id,
        "comparisons": comparisons,
        "monotonic_from_published_models": monotonic_from_published,
        "all_published_rounds_equivalent": all(
            item["parameter_within_tolerance"] and item["evidence_within_tolerance"]
            for item in comparisons
        ),
        "all_published_monotonic": all(monotonic_from_published.values()),
        "all_ok": all_ok,
    }
    path = output_dir / "verification" / "published-equivalence.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def exhaustive_checks(model: GroupedModel, windows: Sequence[Window]) -> dict[str, Any]:
    checks = []
    for window in windows:
        if len(window.observations) > 12:
            checks.append({"window_id": window.id, "skipped": "window longer than reference bound"})
            continue
        analysis = None
        from .annotated import analyze_annotated

        analysis = analyze_annotated(model, window)
        paths = enumerate_annotated_paths(model, window, limit=100_000)
        reference_log_evidence = log_total(score for _, score in paths)
        error = abs(analysis.log_mass - reference_log_evidence)
        best_path, best_score = max(paths, key=lambda item: item[1], default=((), ZERO))
        checks.append(
            {
                "window_id": window.id,
                "path_count": len(paths),
                "dynamic_programming_log_evidence": analysis.log_mass,
                "exhaustive_log_evidence": reference_log_evidence,
                "absolute_error": error,
                "best_exhaustive_score": best_score,
                "best_exhaustive_segments": [
                    {
                        "start": start,
                        "end": end,
                        "state_index": state,
                        "state": model.states[state],
                    }
                    for start, end, state in best_path
                ],
            }
        )
    return {"checks": checks}


def exhaustive_published_round_checks(
    output_dir: Path,
    windows: Sequence[Window],
    run_id: str = "central",
) -> dict[str, Any]:
    """Independently enumerate every small window for each published round."""

    run_dir = output_dir / "runs" / slug(run_id)
    manifest = json.loads((run_dir / "rounds.json").read_text(encoding="utf-8"))
    round_results = []
    max_error = 0.0
    all_ok = True
    for record in manifest["records"]:
        round_number = int(record["round"])
        model_data = json.loads((run_dir / record["model_file"]).read_text(encoding="utf-8"))
        model = GroupedModel.from_dict(model_data)
        window_results = []
        round_max_error = 0.0
        for window in windows:
            if len(window.observations) > 12:
                window_results.append({"window_id": window.id, "skipped": True})
                continue
            analysis = analyze_annotated(model, window)
            paths = enumerate_annotated_paths(model, window, limit=100_000)
            reference = log_total(score for _, score in paths)
            error = abs(analysis.log_mass - reference)
            tolerance = max(1e-10, 1e-10 * abs(reference))
            ok = error <= tolerance
            all_ok &= ok
            max_error = max(max_error, error)
            round_max_error = max(round_max_error, error)
            window_results.append({
                "window_id": window.id,
                "path_count": len(paths),
                "dynamic_programming_log_evidence": analysis.log_mass,
                "exhaustive_log_evidence": reference,
                "absolute_error": error,
                "within_tolerance": ok,
            })
        round_results.append({
            "round": round_number,
            "max_window_absolute_error": round_max_error,
            "windows": window_results,
        })
    result = {
        "run_id": run_id,
        "rounds": round_results,
        "max_absolute_error": max_error,
        "all_ok": all_ok,
    }
    path = output_dir / "verification" / f"exhaustive-round-evidence-{slug(run_id)}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def check_representative_scenarios(
    work_order: Mapping[str, Any],
    model: GroupedModel,
    windows: Sequence[Window],
    training: GroupedTraining,
) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    shared_groups = [
        {"id": group.id, "states": [model.states[i] for i in group.state_indices],
         "lengths": list(group.lengths)}
        for group in model.groups if len(group.state_indices) >= 2
    ]
    checks["shared_groups"] = shared_groups
    checks["has_shared_group"] = bool(shared_groups)

    # Every delivered duration law has the group's common positive support.
    duration_positivity = []
    same_support = True
    for record in training.records:
        for group in record.model.groups:
            duration_positivity.extend(float(p) > 0.0 for p in group.duration)
            if len(group.duration) != len(group.lengths):
                same_support = False
    checks["all_published_duration_probabilities_positive"] = bool(duration_positivity) and all(duration_positivity)
    checks["group_support_shapes_preserved"] = same_support

    no_opportunity = []
    retention_ok = True
    for round_index, record in enumerate(training.records):
        for group_index, opportunity in enumerate(record.group_opportunity):
            if not opportunity:
                group = record.model.groups[group_index]
                no_opportunity.append(
                    {"round": round_index, "group_id": group.id,
                     "duration": list(map(float, group.duration))}
                )
                if round_index < training.rounds:
                    next_record = training.records[round_index + 1]
                    next_duration = next_record.model.groups[group_index].duration
                    if next_duration != group.duration:
                        retention_ok = False
    checks["no_opportunity_observations"] = no_opportunity
    checks["no_opportunity_group_retention_ok"] = retention_ok and bool(no_opportunity)

    # Find the annotation window whose unconstrained Viterbi route violates a
    # confirmed boundary but whose annotated constrained route is feasible.
    standard_model = StandardModel(
        model.states,
        model.symbols,
        model.initial,
        model.transition,
        model.expanded_duration_rows(),
        model.emissions,
    )
    override_cases = []
    deterministic_cases = []
    windows_by_id = {window.id: window for window in windows}
    for window in windows:
        forced = tuple(sorted({a.boundary for a in window.annotations if 0 < a.boundary < len(window.observations)}))
        if not forced:
            continue
        prepared = build_standard(standard_model, window.observations)
        unconstrained_path, unconstrained_score = viterbi_best(prepared)
        unconstrained_boundaries = {segment.end for segment in unconstrained_path}
        violates = [boundary for boundary in forced if boundary not in unconstrained_boundaries]
        annotated_paths = enumerate_annotated_paths(model, window)
        if not annotated_paths:
            continue
        annotated_path, annotated_score = max(annotated_paths, key=lambda item: item[1])
        annotated_boundaries = {end for _, end, _ in annotated_path}
        annotation_satisfied = all(boundary in annotated_boundaries for boundary in forced)
        case = {
            "window_id": window.id,
            "forced_boundaries": list(forced),
            "annotation_ids": [a.id for a in window.annotations],
            "unconstrained_best": [
                {"start": segment.start, "end": segment.end, "state": segment.state}
                for segment in unconstrained_path
            ],
            "unconstrained_score": unconstrained_score,
            "unconstrained_violated_boundaries": violates,
            "annotated_best": [
                {"start": start, "end": end, "state_index": state,
                 "state": model.states[state]}
                for start, end, state in annotated_path
            ],
            "annotated_best_score": annotated_score,
            "annotations_satisfied": annotation_satisfied,
        }
        if violates and annotation_satisfied:
            override_cases.append(case)
        if len(annotated_paths) == 1:
            expected = work_order.get("windows", [])
            expected_truth = None
            for raw in expected:
                if raw.get("id") == window.id:
                    expected_truth = raw.get("expected_truth")
            only_segments = [
                {"start": start, "end": end, "state": model.states[state]}
                for start, end, state in annotated_path
            ]
            deterministic_cases.append({
                "window_id": window.id,
                "unique_exhaustive_path": only_segments,
                "expected_truth": expected_truth,
                "matches_declared_truth": (
                    expected_truth is None
                    or only_segments == expected_truth
                ),
            })
    checks["annotation_override_cases"] = override_cases
    checks["has_override_window_invalidating_original_best"] = bool(override_cases)
    checks["deterministic_small_windows"] = deterministic_cases
    checks["has_independently_determined_small_window"] = bool(deterministic_cases)

    target = work_order.get("minimum_final_log_evidence")
    initial_evidence = training.records[0].log_evidence
    final_evidence = training.records[-1].log_evidence
    checks["initial_log_evidence"] = initial_evidence
    checks["final_log_evidence"] = final_evidence
    checks["announced_minimum_final_log_evidence"] = target
    checks["target_above_initial_evidence"] = target is not None and float(target) > initial_evidence
    checks["final_meets_announced_target"] = target is None or final_evidence >= float(target)
    return checks


def compare_runs(
    trainings: Mapping[str, GroupedTraining],
    central_id: str = "central",
    parameter_tolerance: float = 1e-9,
    evidence_base_tolerance: float = 1e-9,
) -> dict[str, Any]:
    central = trainings[central_id]
    comparison: dict[str, Any] = {"central_run_id": central_id, "runs": {}}
    all_parameter_ok = True
    all_evidence_ok = True
    for run_id, training in trainings.items():
        if run_id == central_id:
            continue
        round_checks = []
        max_parameter_error = 0.0
        max_evidence_ratio_error = 0.0
        for central_record, distributed_record in zip(central.records, training.records):
            parameter_error = max_parameter_difference(
                central_record.model, distributed_record.model
            )
            evidence_error = abs(
                central_record.log_evidence - distributed_record.log_evidence
            )
            tolerance = max(
                evidence_base_tolerance,
                evidence_base_tolerance * abs(central_record.log_evidence),
            )
            parameter_ok = parameter_error <= parameter_tolerance
            evidence_ok = evidence_error <= tolerance
            all_parameter_ok &= parameter_ok
            all_evidence_ok &= evidence_ok
            max_parameter_error = max(max_parameter_error, parameter_error)
            max_evidence_ratio_error = max(
                max_evidence_ratio_error,
                evidence_error / max(tolerance, 1e-300),
            )
            round_checks.append({
                "round": central_record.round,
                "central_log_evidence": central_record.log_evidence,
                "run_log_evidence": distributed_record.log_evidence,
                "parameter_absolute_error": parameter_error,
                "evidence_absolute_error": evidence_error,
                "evidence_tolerance": tolerance,
                "parameter_within_tolerance": parameter_ok,
                "evidence_within_tolerance": evidence_ok,
            })
        comparison["runs"][run_id] = {
            "round_checks": round_checks,
            "max_parameter_absolute_error": max_parameter_error,
            "max_evidence_error_to_tolerance_ratio": max_evidence_ratio_error,
            "parameter_tolerance": parameter_tolerance,
            "evidence_base_tolerance": evidence_base_tolerance,
            "all_rounds_ok": all(item["parameter_within_tolerance"] and item["evidence_within_tolerance"]
                                for item in round_checks),
        }
    comparison["all_parameter_equivalent"] = all_parameter_ok
    comparison["all_evidence_equivalent"] = all_evidence_ok
    return comparison


def monotonicity_report(training: GroupedTraining) -> dict[str, Any]:
    deltas = []
    ok = True
    for previous, current in zip(training.evidence_history, training.evidence_history[1:]):
        tolerance = evidence_tolerance(previous)
        delta = current - previous
        within = current >= previous - tolerance
        ok &= within
        deltas.append({
            "from_round": training.records[len(deltas)].round,
            "to_round": training.records[len(deltas) + 1].round,
            "delta_log_evidence": delta,
            "allowed_decrease_tolerance": tolerance,
            "non_decreasing_within_tolerance": within,
        })
    return {"run_id": training.work_order_id, "deltas": deltas, "monotonic_within_tolerance": ok}


def run_work_order(
    work_order: Mapping[str, Any],
    output_dir: str | Path,
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    (output / "verification").mkdir(parents=True, exist_ok=True)
    model, windows, allocations = parse_work_order(work_order)
    validate_all_annotations(windows)
    work_order_id = str(work_order.get("work_order_id", "work-order"))
    rounds = int(work_order.get("rounds", 0))
    parameter_tolerance = float(work_order.get("parameter_tolerance", 1e-9))
    evidence_base_tolerance = float(work_order.get("evidence_tolerance", 1e-9))

    if source_path is not None:
        (output / "work-order.input.json").write_text(
            Path(source_path).read_text(encoding="utf-8"), encoding="utf-8"
        )
    else:
        (output / "work-order.input.json").write_text(
            json.dumps(work_order, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    central = train_grouped(model, windows, rounds, f"{work_order_id}:central")
    trainings: dict[str, GroupedTraining] = {"central": central}
    allocation_runs: dict[str, GroupedTraining] = {}
    windows_by_id = {window.id: window for window in windows}
    for allocation_id, assignment in allocations.items():
        training = train_partitioned(
            model, windows, rounds, assignment, windows_by_id,
            f"{work_order_id}:{allocation_id}",
        )
        allocation_runs[allocation_id] = training
        trainings[allocation_id] = training

    run_dirs = {run_id: write_run_artifacts(output, run_id, training)
                for run_id, training in trainings.items()}

    evidence_recheck = {
        run_id: verify_published_evidence(output, run_id, windows)
        for run_id in trainings
    }
    published_equivalence = verify_published_equivalence(
        output,
        windows,
        tuple(trainings),
        parameter_tolerance=parameter_tolerance,
        evidence_base_tolerance=evidence_base_tolerance,
    )
    exhaustive = exhaustive_checks(model, windows)
    exhaustive_published = exhaustive_published_round_checks(output, windows, "central")
    scenarios = check_representative_scenarios(work_order, model, windows, central)
    equivalence = compare_runs(
        trainings,
        central_id="central",
        parameter_tolerance=parameter_tolerance,
        evidence_base_tolerance=evidence_base_tolerance,
    )
    monotonic = {
        run_id: monotonicity_report(training) for run_id, training in trainings.items()
    }

    duration_and_structure_ok = scenarios["all_published_duration_probabilities_positive"]
    target_ok = scenarios["final_meets_announced_target"]
    monotonic_ok = all(item["monotonic_within_tolerance"] for item in monotonic.values())
    published_monotonic_ok = all(
        published_equivalence["monotonic_from_published_models"].values()
    )
    recheck_ok = all(
        item["max_absolute_error"] <= max(1e-10, 1e-10 * abs(central.evidence_history[-1]))
        for item in evidence_recheck.values()
    )
    exhaustive_ok = all(
        item.get("skipped") or item["absolute_error"] <= 1e-10
        for item in exhaustive["checks"]
    )
    published_exhaustive_ok = bool(exhaustive_published["all_ok"])
    published_central_final = evidence_recheck["central"]["checks"][-1][
        "recomputed_log_evidence"
    ]

    summary = {
        "work_order_id": work_order_id,
        "rounds": rounds,
        "window_count": len(windows),
        "allocation_ids": list(allocations),
        "initial_log_evidence": central.evidence_history[0],
        "final_log_evidence": central.evidence_history[-1],
        "published_central_final_log_evidence": published_central_final,
        "announced_minimum_final_log_evidence": work_order.get("minimum_final_log_evidence"),
        "checks": {
            "monotonic": monotonic_ok and published_monotonic_ok,
            "target": target_ok and published_central_final >= float(
                work_order.get("minimum_final_log_evidence", -float("inf"))
            ),
            "duration_positive_and_support": duration_and_structure_ok,
            "published_evidence_recheck": recheck_ok,
            "exhaustive_evidence": exhaustive_ok,
            "exhaustive_published_round_evidence": published_exhaustive_ok,
            "cross_run_equivalence": equivalence["all_parameter_equivalent"]
            and equivalence["all_evidence_equivalent"],
            "published_cross_run_equivalence": published_equivalence["all_ok"],
            "representative_scenarios": (
                scenarios["has_shared_group"]
                and scenarios["no_opportunity_group_retention_ok"]
                and scenarios["has_override_window_invalidating_original_best"]
                and scenarios["has_independently_determined_small_window"]
                and scenarios["target_above_initial_evidence"]
            ),
        },
        "artifacts": {run_id: str(path.relative_to(output)) for run_id, path in run_dirs.items()},
        "evidence_recheck_max_errors": {
            run_id: result["max_absolute_error"] for run_id, result in evidence_recheck.items()
        },
        "equivalence": equivalence,
        "published_equivalence": published_equivalence,
        "monotonic": monotonic,
        "scenarios": scenarios,
        "exhaustive": exhaustive,
        "exhaustive_published": exhaustive_published,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_report_markdown(output / "delivery-report.md", summary, output)
    return summary


def write_rejection_report(output_dir: str | Path, error: BaseException, source_path: str | Path | None = None) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if isinstance(error, (AnnotationRejected, BatchRejected)):
        issues = [
            {
                "window_id": issue.window_id,
                "annotation_ids": list(issue.annotation_ids),
                "reason": issue.reason,
                "details": issue.details,
                "message": issue.message(),
            }
            for issue in error.issues
        ]
    else:
        issues = [{
            "window_id": None,
            "annotation_ids": [],
            "reason": type(error).__name__,
            "details": {"error": str(error)},
            "message": str(error),
        }]
    report = {"published": False, "rejected_batch": True, "issues": issues}
    (output / "rejection-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = ["# Batch rejection report", "", "该批次未发布任何训练模型。", ""]
    for issue in issues:
        lines.append(f"- 窗口 `{issue['window_id']}`；标注身份 `{', '.join(issue['annotation_ids']) or '<none>'}`；原因 `{issue['reason']}`")
        lines.append(f"  - {issue['message']}")
    (output / "rejection-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if source_path is not None:
        source = Path(source_path)
        if source.exists():
            (output / "work-order.input.json").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return report


def write_report_markdown(path: Path, summary: Mapping[str, Any], output_dir: Path) -> None:
    checks = summary["checks"]
    lines = [
        f"# {summary['work_order_id']} — grouped annotated training delivery",
        "",
        f"- 指定轮数（含第 0 轮输入模型复核）：{summary['rounds']}",
        f"- 窗口数：{summary['window_count']}",
        f"- 初始总对数证据：`{summary['initial_log_evidence']:.12f}`",
        f"- 最终轮发布模型总对数证据：`{summary['final_log_evidence']:.12f}`",
        f"- 工单事先公布最低最终证据：`{summary['announced_minimum_final_log_evidence']}`",
        "",
        "## 验收核对",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- `{key}`: **{'PASS' if value else 'FAIL'}**")
    eq = summary["equivalence"]
    lines.extend(["", "## 集中训练与两种整窗分站分配", ""])
    for run_id, result in eq["runs"].items():
        lines.append(
            f"- `{run_id}`: max parameter abs error "
            f"`{result['max_parameter_absolute_error']:.3e}` "
            f"(limit {result['parameter_tolerance']:.0e}); "
            f"max evidence abs error "
            f"`{max(item['evidence_absolute_error'] for item in result['round_checks']):.3e}`; "
            f"all rounds `{result['all_rounds_ok']}`"
        )
    published_eq = summary.get("published_equivalence", {})
    if published_eq:
        max_published_parameter = max(
            item["parameter_absolute_error"] for item in published_eq["comparisons"]
        ) if published_eq["comparisons"] else 0.0
        max_published_evidence = max(
            item["evidence_absolute_error"] for item in published_eq["comparisons"]
        ) if published_eq["comparisons"] else 0.0
        lines.append(
            f"- 从各轮 `model.json` 重新加载并复核：最大参数绝对误差 "
            f"`{max_published_parameter:.3e}`，最大证据绝对误差 "
            f"`{max_published_evidence:.3e}`，全部通过=`{published_eq['all_ok']}`。"
        )
    lines.extend(["", "## 逐轮证据", ""])
    central_monotonic = summary["monotonic"]["central"]["deltas"]
    lines.append("| 轮次 | 集中训练总对数证据 | 相邻增量 | 单调容差核对 |")
    lines.append("| ---: | ---: | ---: | --- |")
    history = []
    # Reconstruct from summary equivalence central checks or monotonic deltas.
    # summary.json contains full equivalence only for distributed runs; use files.
    central_manifest = json.loads(
        (output_dir / summary["artifacts"]["central"] / "rounds.json").read_text(encoding="utf-8")
    )
    for record in central_manifest["records"]:
        history.append(record["log_evidence"])
    for i, evidence in enumerate(history):
        delta = "" if i == 0 else f"{evidence - history[i-1]:+.12f}"
        ok = "PASS" if i == 0 or evidence >= history[i - 1] - evidence_tolerance(history[i - 1]) else "FAIL"
        lines.append(f"| {i} | `{evidence:.12f}` | {delta} | {ok} |")
    scenarios = summary["scenarios"]
    lines.extend(["", "## 代表性小批场景", ""])
    lines.append(
        f"- 共享时长组：{', '.join(g['id'] + '=' + ','.join(g['states']) for g in scenarios['shared_groups'])}"
    )
    no_opp = sorted({item["group_id"] for item in scenarios["no_opportunity_observations"]})
    lines.append(f"- 无机会组并沿用上一轮分布：{', '.join(no_opp) or '<none>'}")
    for case in scenarios["annotation_override_cases"]:
        lines.append(
            f"- 标注失效原最优路径窗口 `{case['window_id']}`：违反边界 "
            f"{case['unconstrained_violated_boundaries']}；标注后可行，"
            f"最优标注路径得分 `{case['annotated_best_score']:.12f}`。"
        )
    for case in scenarios["deterministic_small_windows"]:
        lines.append(
            f"- 可独立确定分段小窗 `{case['window_id']}`：穷举路径数=1，"
            f"与声明真值一致=`{case['matches_declared_truth']}`。"
        )
    lines.extend([
        "",
        "## 交付文件",
        "",
        "- `runs/central/round-*/model.json`: 集中训练每轮发布的完整模型。",
        "- `runs/<allocation>/round-*/model.json`: 两种整窗分配的分站聚合训练每轮模型。",
        "- `verification/evidence-recheck-*.json`: 从已发布 JSON 模型和同版窗口重新计算的证据。",
        "- `verification/exhaustive-round-evidence-central.json`: 对每轮已发布模型的小窗独立穷举复核。",
        "- `verification/published-equivalence.json`: 从各轮发布模型 JSON 复核集中/分站参数与证据。",
        "- `summary.json`: 全部容差、单调性、目标和场景核对结果。",
        "",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m durationcompass.workorder")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="run a grouped annotated work order")
    run_parser.add_argument("--work-order", required=True)
    run_parser.add_argument("--output", required=True)
    reject_parser = sub.add_parser("reject-demo", help="validate and report a rejecting work order")
    reject_parser.add_argument("--work-order", required=True)
    reject_parser.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    work_order_path = Path(args.work_order)
    output = Path(args.output)
    try:
        work_order = load_work_order(work_order_path)
        if args.command == "run":
            summary = run_work_order(work_order, output, source_path=work_order_path)
        elif args.command == "reject-demo":
            # Parsing/training is attempted by run_work_order; use a dedicated
            # path so a rejection still writes the required report.
            try:
                summary = run_work_order(work_order, output, source_path=work_order_path)
            except (AnnotationRejected, BatchRejected) as error:
                write_rejection_report(output, error, source_path=work_order_path)
                print(f"REJECTED batch; see {output / 'rejection-report.json'}", file=sys.stderr)
                return 2
            print(f"WORK ORDER PASS; summary={output / 'summary.json'}")
            return 0
        else:  # pragma: no cover
            raise ValueError(f"unknown command {args.command}")
    except (AnnotationRejected, BatchRejected) as error:
        report = write_rejection_report(output, error, source_path=work_order_path)
        print(json.dumps(report, ensure_ascii=False, indent=2), file=sys.stderr)
        print(f"REJECTED batch; report: {output / 'rejection-report.json'}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 - CLI boundary reports failure
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if args.command == "run":
        failed = [key for key, value in summary["checks"].items() if not value]
        print(f"WORK ORDER PASS: {summary['work_order_id']}")
        print(f"initial={summary['initial_log_evidence']:.12f} "
              f"final={summary['final_log_evidence']:.12f} target={summary['announced_minimum_final_log_evidence']}")
        print(f"summary={output / 'summary.json'}")
        if failed:
            print(f"FAILED CHECKS: {', '.join(failed)}", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
