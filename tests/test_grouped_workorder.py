import json
import tempfile
import unittest
from pathlib import Path

from durationcompass.annotated import (
    AnnotationRejected,
    BatchRejected,
    Window,
    analyze_annotated,
    enumerate_annotated_paths,
    validate_all_annotations,
)
from durationcompass.grouped import GroupedModel
from durationcompass.grouped_fit import (
    evidence_tolerance,
    train_grouped,
    train_partitioned,
)
from durationcompass.logmath import total
from durationcompass.workorder import load_work_order, parse_work_order, run_work_order

ROOT = Path(__file__).resolve().parents[1]
WORK_ORDER = ROOT / "workorders" / "representative-grouped-work-order.json"
CONFLICT_ORDER = ROOT / "workorders" / "annotation-rejection.json"
INFEASIBLE_ORDER = ROOT / "workorders" / "infeasible-annotation.json"


def load_representative():
    data = load_work_order(WORK_ORDER)
    model, windows, allocations = parse_work_order(data)
    return data, model, windows, allocations


class GroupedAnnotationTests(unittest.TestCase):
    def test_group_partition_and_json_roundtrip(self):
        _, model, _, _ = load_representative()
        self.assertEqual(
            [g.id for g in model.groups],
            ["shared_alpha_beta_duration", "bridge_x_duration", "dormant_unobserved_group"],
        )
        shared = model.groups[0]
        self.assertEqual(shared.state_indices, (0, 1))
        self.assertEqual(shared.lengths, (1, 2, 3))
        for state in shared.state_indices:
            self.assertIs(model.group_for_state(state), shared)

        restored = GroupedModel.from_dict(model.to_dict())
        self.assertEqual(restored.to_dict(), model.to_dict())
        for group in restored.groups:
            self.assertTrue(all(p > 0.0 for p in group.duration))

    def test_dp_matches_independent_exhaustive_enumeration(self):
        _, model, windows, _ = load_representative()
        for window in windows:
            with self.subTest(window=window.id):
                analysis = analyze_annotated(model, window)
                paths = enumerate_annotated_paths(model, window)
                reference = total(score for _, score in paths)
                self.assertAlmostEqual(analysis.log_mass, reference, delta=1e-10)

    def test_annotation_conflict_reports_window_and_identities(self):
        data = load_work_order(CONFLICT_ORDER)
        _, windows, _ = parse_work_order(data)
        with self.assertRaises(AnnotationRejected) as context:
            validate_all_annotations(windows)
        issues = context.exception.issues
        by_window = {issue.window_id: issue for issue in issues}
        self.assertIn("W-CONFLICTING-IDENTITY", by_window)
        self.assertIn("W-BOUNDARY-OUT-OF-RANGE", by_window)
        self.assertIn("ANN-DUP-001", by_window["W-CONFLICTING-IDENTITY"].annotation_ids)
        self.assertIn("ANN-RANGE-999", by_window["W-BOUNDARY-OUT-OF-RANGE"].annotation_ids)

    def test_annotation_caused_infeasibility_rejects_batch(self):
        data = load_work_order(INFEASIBLE_ORDER)
        model, windows, _ = parse_work_order(data)
        validate_all_annotations(windows)
        with self.assertRaises(BatchRejected) as context:
            train_grouped(model, windows, rounds=1)
        issue = context.exception.issues[0]
        self.assertEqual(issue.window_id, "W-ANNOTATION-FORCES-IMPOSSIBLE-SPLIT")
        self.assertEqual(issue.annotation_ids, ("ANN-FORCE-B1",))
        self.assertEqual(issue.reason, "window_has_no_positive_annotated_segmentation")

    def test_central_and_two_partitions_match_tolerances(self):
        data, model, windows, allocations = load_representative()
        rounds = 3
        central = train_grouped(model, windows, rounds, "central-test")
        by_id = {window.id: window for window in windows}
        for allocation_id, assignment in allocations.items():
            distributed = train_partitioned(
                model, windows, rounds, assignment, by_id, allocation_id
            )
            self.assertEqual(len(distributed.records), rounds + 1)
            for central_record, distributed_record in zip(
                central.records, distributed.records
            ):
                central_flat = []
                distributed_flat = []
                for source, target in (
                    (central_record.model.initial, distributed_record.model.initial),
                ):
                    central_flat.extend(source)
                    distributed_flat.extend(target)
                for rows_c, rows_d in (
                    (central_record.model.transition, distributed_record.model.transition),
                    (central_record.model.emissions, distributed_record.model.emissions),
                ):
                    for row_c, row_d in zip(rows_c, rows_d):
                        central_flat.extend(row_c)
                        distributed_flat.extend(row_d)
                for group_c, group_d in zip(
                    central_record.model.groups, distributed_record.model.groups
                ):
                    central_flat.extend(group_c.duration)
                    distributed_flat.extend(group_d.duration)
                parameter_error = max(
                    abs(a - b) for a, b in zip(central_flat, distributed_flat)
                )
                evidence_error = abs(
                    central_record.log_evidence - distributed_record.log_evidence
                )
                self.assertLessEqual(parameter_error, 1e-9)
                self.assertLessEqual(
                    evidence_error,
                    max(1e-9, 1e-9 * abs(central_record.log_evidence)),
                )
            for previous, current in zip(
                distributed.evidence_history, distributed.evidence_history[1:]
            ):
                self.assertGreaterEqual(
                    current, previous - evidence_tolerance(previous)
                )

    def test_no_opportunity_group_retains_duration(self):
        _, model, windows, _ = load_representative()
        training = train_grouped(model, windows, rounds=2)
        dormant_index = 2
        self.assertFalse(training.records[0].group_opportunity[dormant_index])
        for record in training.records:
            self.assertEqual(
                record.model.groups[dormant_index].duration,
                (0.6, 0.4),
            )
        for round_index in range(training.rounds):
            if not training.records[round_index].group_opportunity[dormant_index]:
                self.assertEqual(
                    training.records[round_index + 1].model.groups[dormant_index].duration,
                    training.records[round_index].model.groups[dormant_index].duration,
                )

    def test_end_to_end_work_order_publishes_and_verifies(self):
        data = load_work_order(WORK_ORDER)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "delivery"
            summary = run_work_order(data, output, source_path=WORK_ORDER)
            self.assertTrue(all(summary["checks"].values()))
            self.assertGreater(
                summary["final_log_evidence"],
                summary["announced_minimum_final_log_evidence"],
            )
            self.assertGreater(
                summary["announced_minimum_final_log_evidence"],
                summary["initial_log_evidence"],
            )
            for run_id in ("central", "whole_window_halves", "whole_window_interleaved"):
                run_dir = output / "runs" / run_id
                self.assertTrue((run_dir / "rounds.json").exists())
                for round_number in range(data["rounds"] + 1):
                    self.assertTrue(
                        (run_dir / f"round-{round_number:02d}" / "model.json").exists()
                    )
            recheck = json.loads(
                (output / "verification" / "evidence-recheck-central.json").read_text()
            )
            self.assertEqual(recheck["max_absolute_error"], 0.0)
            report = (output / "delivery-report.md").read_text(encoding="utf-8")
            self.assertIn("PASS", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
