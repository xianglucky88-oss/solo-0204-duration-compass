"""Regression suite for the multi-station patrol archive layer.

Run from the project root with either::

    python3 -m unittest discover -s tests -v
    python3 -m pytest tests -q

The suite is standard library only.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from durationcompass import Model as LegacyModel, analyze as legacy_analyze  # noqa: E402
from durationcompass.patrol import (  # noqa: E402
    AffineFrame,
    ArchiveInterface,
    ChannelSpec,
    Engine,
    PatrolModel,
    Receipt,
    WorkOrder,
    canonical_model,
    decimal_reference,
    exhaustive_reference,
    fuse,
    reconcile,
    run_acceptance,
)
from durationcompass.patrol.archive import (  # noqa: E402
    BASE_SIZE,
    RECORD_SIZE,
    unpack_base,
)
from durationcompass.patrol.scenario import generate_window  # noqa: E402
from durationcompass.patrol.service import deliver_window  # noqa: E402


def make_two_channel_model() -> PatrolModel:
    return PatrolModel(
        name="unit-two-channel",
        states=("A", "B"),
        initial=(1.0, 0.0),
        transition=((0.0, 1.0), (1.0, 0.0)),
        durations=((1.0,), (1.0,)),
        channels=(
            ChannelSpec("c1", ("x", "y"),
                        ((0.9, 0.1), (0.2, 0.8)), AffineFrame(0, 1)),
            ChannelSpec("c2", ("p", "q"),
                        ((0.8, 0.2), (0.3, 0.7)), AffineFrame(1000, 1000)),
        ),
    )


class TestFrameConversion(unittest.TestCase):
    def test_affine_exact_integer_clocks(self):
        conv = AffineFrame(origin=1_700_000_000_000, step=1000, rounding="floor")
        self.assertEqual(conv.to_frame(1_700_000_000_000), 0)
        self.assertEqual(conv.to_frame(1_700_000_004_500), 4)
        conv_sec = AffineFrame(origin=1_700_000_000, step=1, rounding="floor")
        self.assertEqual(conv_sec.to_frame("1700000007"), 7)

    def test_rounding_rules(self):
        self.assertEqual(AffineFrame(0, 2, "floor").to_frame(3), 1)
        self.assertEqual(AffineFrame(0, 2, "nearest").to_frame(3), 2)
        self.assertEqual(AffineFrame(0, 2, "ceil").to_frame(1), 1)
        exact = AffineFrame(0, 2, "exact")
        self.assertEqual(exact.to_frame(4), 2)
        with self.assertRaises(Exception):
            exact.to_frame(3)

    def test_bad_timestamps(self):
        conv = AffineFrame(0, 1)
        for bad in ("not-a-time", "", float("nan"), float("inf"), None, object()):
            with self.assertRaises(Exception):
                conv.to_frame(bad)
        with self.assertRaises(ValueError):
            AffineFrame(0, 0)


class TestReconciliation(unittest.TestCase):
    def setUp(self):
        self.model = make_two_channel_model()

    def _receipts(self):
        return [
            # same identity+content duplicated across two stations
            Receipt("r1", "w", "c1", "north", 0, "x"),
            Receipt("r1", "w", "c1", "south", 0, "x"),
            Receipt("r2", "w", "c1", "north", 1, "y"),
            # same identity with conflicting content
            Receipt("conf", "w", "c1", "north", 2, "x"),
            Receipt("conf", "w", "c1", "south", 2, "y"),
            # bad timestamp
            Receipt("bad", "w", "c1", "north", "garbage", "x"),
            # out of range frame
            Receipt("oor", "w", "c1", "north", 999, "x"),
            # unknown content
            Receipt("unk", "w", "c1", "north", 0, "zzz"),
            # second channel at same frame 0 (same-instant joint evidence)
            Receipt("r3", "w", "c2", "east", 1000, "p"),
            Receipt("r4", "w", "c2", "east", 3000, "q"),
        ]

    def test_dedup_conflict_bad_reports(self):
        recon = reconcile(self._receipts(), self.model, "w", 5)
        self.assertEqual(recon.raw_count, 10)
        rids = {r.rid for r in recon.clean}
        self.assertIn("r1", rids)
        self.assertIn("r2", rids)
        self.assertIn("r3", rids)
        self.assertIn("r4", rids)
        self.assertNotIn("conf", rids)
        self.assertEqual(len(recon.duplicates), 1)
        self.assertEqual(recon.duplicates[0].occurrences, 2)
        reasons = {b.reason for b in recon.bad}
        self.assertIn("bad_timestamp", reasons)
        self.assertIn("frame_out_of_range", reasons)
        self.assertIn("unknown_content", reasons)
        self.assertEqual(len(recon.conflicts), 1)
        self.assertEqual(recon.conflicts[0].rid, "conf")

    def test_sharding_partitions_are_invariant(self):
        receipts = self._receipts()
        flat = reconcile(receipts, self.model, "w", 5)
        by_station = {}
        for r in receipts:
            by_station.setdefault(r.station, []).append(r)
        station = reconcile(by_station.values(), self.model, "w", 5)
        # hash sharding by rid
        from hashlib import sha1

        buckets = {"a": [], "b": []}
        for r in receipts:
            buckets["a" if sha1(r.rid.encode()).digest()[0] % 2 == 0 else "b"].append(r)
        hashed = reconcile(list(buckets.values()), self.model, "w", 5)
        key = lambda rc: tuple(sorted((r.rid, r.channel, r.frame, r.content)
                                      for r in rc.clean))
        self.assertEqual(key(flat), key(station))
        self.assertEqual(key(flat), key(hashed))
        self.assertEqual(
            {len(x.bad) for x in (flat, station, hashed)}, {len(flat.bad)}
        )
        self.assertEqual(
            {len(x.conflicts) for x in (flat, station, hashed)},
            {len(flat.conflicts)},
        )


class TestFusionAndEngine(unittest.TestCase):
    def test_same_frame_products_and_missing_frames(self):
        model = make_two_channel_model()
        receipts = [
            Receipt("a", "w", "c1", "s", 0, "x"),  # P(x|A)=0.9 P(x|B)=0.2
            Receipt("b", "w", "c2", "s", 1000, "p"),  # frame 0: P(p|A)=0.8
            # frame 1 only c1 y
            Receipt("c", "w", "c1", "s", 1, "y"),
        ]
        recon = reconcile(receipts, model, "w", 3)  # frame 2 fully missing
        fusion = fuse(model, recon)
        # frame 0 under state A: log(0.9*0.8)
        self.assertAlmostEqual(
            fusion.log_factor[0][0], __import__("math").log(0.9 * 0.8), places=14
        )
        # frame 0 under state B: log(0.2*0.3)
        self.assertAlmostEqual(
            fusion.log_factor[1][0], __import__("math").log(0.2 * 0.3), places=14
        )
        # missing frame 2 contributes log factor zero
        self.assertEqual(fusion.log_factor[0][2], 0.0)
        self.assertEqual(fusion.log_factor[1][2], 0.0)
        # pairs: c1 has readings frames 0,1 -> one pair (0,1); c2 only one
        self.assertEqual(len(fusion.pairs), 1)

    def test_k1_matches_legacy_single_channel_engine(self):
        # Same shared model tables but only one channel -> must reproduce the
        # trusted durationcompass entry exactly.
        legacy = LegacyModel(
            ("A", "B"), ("x", "y"), (1.0, 0.0),
            ((0.0, 1.0), (1.0, 0.0)), ((1.0,), (1.0,)),
            ((0.9, 0.1), (0.2, 0.8)),
        )
        sequence = ("x", None, "y", "x")
        messages = legacy_analyze(legacy, sequence)

        patrol_model = PatrolModel(
            name="k1", states=("A", "B"), initial=(1.0, 0.0),
            transition=((0.0, 1.0), (1.0, 0.0)),
            durations=((1.0,), (1.0,)),
            channels=(ChannelSpec("c1", ("x", "y"),
                                  ((0.9, 0.1), (0.2, 0.8)), AffineFrame(0, 1)),),
        )
        receipts = [
            Receipt("r0", "w", "c1", "s", 0, "x"),
            Receipt("r2", "w", "c1", "s", 2, "y"),
            Receipt("r3", "w", "c1", "s", 3, "x"),
        ]
        recon = reconcile(receipts, patrol_model, "w", 4)
        fusion = fuse(patrol_model, recon)
        engine = Engine(fusion)
        self.assertAlmostEqual(engine.log_mass, messages.log_mass, delta=1e-12)

        # The consecutive pair at frames 2->3 brackets boundary coordinate 3;
        # its event probability equals the legacy boundary posterior at k=3.
        from durationcompass.boundaries import probabilities as edge_probs

        edges = edge_probs(messages)
        pair = fusion.pairs[1]  # readings at frames 2 and 3
        answer = engine.interval(pair)
        import math

        self.assertTrue(
            math.isclose(answer.probability, edges[3], rel_tol=1e-12, abs_tol=1e-12),
            (answer.probability, edges[3]),
        )

    def test_same_frame_pair_is_exact_zero(self):
        from durationcompass.patrol.model import canonical_model

        model = canonical_model()
        gen = generate_window("same-frame-unit", 6, 42, model, inject=True)
        delivery = deliver_window(model, "same-frame-unit", 6, gen.receipts,
                                  archive_id="sf")
        same_pairs = [p for p in delivery.fusion.pairs if p.same_frame]
        self.assertTrue(same_pairs, "scenario must create a same-frame pair")
        for pair in same_pairs:
            ans = delivery.engine.answer_for_pair(pair)
            self.assertEqual(ans.probability, 0.0)
            self.assertEqual(ans.status, "zero_interval")

    def test_answers_match_exhaustive_reference_random(self):
        from durationcompass.patrol.model import canonical_model

        model = canonical_model()
        for seed, n in ((11, 5), (12, 8), (13, 10)):
            gen = generate_window(f"ref-{seed}", n, seed, model, inject=True)
            recon = reconcile(gen.receipts, model, f"ref-{seed}", n)
            fusion = fuse(model, recon)
            engine = Engine(fusion)
            ref = exhaustive_reference(model, n, recon.clean, fusion.pairs)
            self.assertGreater(ref.path_count, 0)
            self.assertAlmostEqual(engine.log_mass, ref.log_evidence,
                                   delta=1e-9)
            for ans in engine.answers:
                rp = ref.interval_probability[(ans.cid, ans.ordinal)]
                if rp is None:
                    self.assertIsNone(ans.probability)
                elif rp == 0.0:
                    self.assertEqual(ans.probability, 0.0)
                else:
                    self.assertLessEqual(
                        abs(ans.probability - rp) / rp, 1e-9,
                        msg=f"seed={seed} pair={ans.key} got={ans.probability} ref={rp}",
                    )

    def test_interval_covers_multiple_boundaries_and_wide_span(self):
        # Dmax=1 with N=5 forces a boundary at every internal coordinate; a
        # pair spanning frames 0..4 queries (0,4] = coordinates 1..4 and the
        # event is certain.
        model = PatrolModel(
            name="d1", states=("A", "B"), initial=(1.0, 0.0),
            transition=((0.0, 1.0), (1.0, 0.0)),
            durations=((1.0,), (1.0,)),
            channels=(ChannelSpec("c", ("x",), ((1.0,), (1.0,)),
                                 AffineFrame(0, 1)),),
        )
        receipts = [Receipt(f"r{j}", "w", "c", "s", j, "x") for j in range(5)]
        recon = reconcile(receipts, model, "w", 5)
        fusion = fuse(model, recon)
        engine = Engine(fusion)
        wide = fusion.pairs[0]  # frames 0 -> 1 only here; build explicit pair
        from durationcompass.patrol.fuse import Pair, Reading

        left = recon.by_channel["c"][0]
        right = recon.by_channel["c"][4]
        explicit = Pair("c", 99, left, right)
        ans = engine.interval(explicit)
        self.assertEqual(ans.status, "ok")
        self.assertAlmostEqual(ans.probability, 1.0, places=14)
        # A narrow single-coordinate query at k=2 is also certain under D=1.
        p2 = Pair("c", 100, recon.by_channel["c"][1], recon.by_channel["c"][2])
        self.assertAlmostEqual(engine.interval(p2).probability, 1.0, places=14)

    def test_decimal_precision_normal_and_subnormal(self):
        from durationcompass.patrol.acceptance import (
            _subnormal_probe_model,
            compare_probability,
        )

        wo = WorkOrder()
        # subnormal tail must remain a positive representable float
        tiny = _subnormal_probe_model()
        receipts = [Receipt(f"r{j}", "probe", "one", "s", j, "x")
                    for j in range(3)]
        recon = reconcile(receipts, tiny, "probe", 3)
        fusion = fuse(tiny, recon)
        engine = Engine(fusion)
        pair = fusion.pairs[0]
        ans = engine.interval(pair)
        dec = decimal_reference(tiny, recon, fusion.pairs)
        ref_p = dec[(pair.cid, pair.ordinal)]
        self.assertIsNotNone(ans.probability)
        self.assertGreater(ans.probability, 0.0)
        self.assertLess(ans.probability, 2.225e-308)
        cmp = compare_probability(ans.probability, ref_p, wo)
        self.assertTrue(cmp["ok"], cmp)

        # normal values agree with 70-digit Decimal far inside 1e-9
        model = canonical_model()
        gen = generate_window("dec", 20, 9, model, inject=False)
        recon2 = reconcile(gen.receipts, model, "dec", 20)
        fusion2 = fuse(model, recon2)
        engine2 = Engine(fusion2)
        dec2 = decimal_reference(model, recon2, fusion2.pairs, precision=50)
        for ans2 in engine2.answers:
            ref2 = dec2[(ans2.cid, ans2.ordinal)]
            cmp2 = compare_probability(ans2.probability, ref2, wo)
            self.assertTrue(cmp2["ok"], (ans2.key, cmp2))


class TestArchiveAndBudget(unittest.TestCase):
    def test_archive_roundtrip_metered_queries(self):
        model = canonical_model()
        gen = generate_window("arch", 12, 7, model, inject=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.dcc"
            delivery = deliver_window(model, "arch", 12, gen.shards_by_hash(),
                                      archive_id="arch-1")
            delivery.archive.write(path)
            self.assertTrue(path.exists())
            with ArchiveInterface(path) as interface:
                ep = interface.new_endpoint("arch-1")
                ev = ep.evidence()
                self.assertTrue(ev.supported)
                self.assertEqual(ev.frames, 12)
                evidence_bytes = ep.bytes_used
                self.assertLessEqual(evidence_bytes, WorkOrder().quota_bytes(12))
                for pair in delivery.fusion.pairs:
                    ep = interface.new_endpoint("arch-1")
                    ans = ep.interval_by_frames(pair.cid, pair.lo_frame,
                                                pair.hi_frame)
                    engine_ans = delivery.engine.answer_for_pair(pair)
                    self.assertEqual(ans.status, engine_ans.status)
                    self.assertEqual(ans.probability, engine_ans.probability)
                    self.assertLessEqual(ep.bytes_used,
                                         WorkOrder().quota_bytes(12),
                                         msg=f"pair {pair.key()} bytes={ep.bytes_used}")
                    # ordinal direct path agrees
                    ep2 = interface.new_endpoint("arch-1")
                    ord_ans = ep2.interval_by_ordinal(pair.cid, pair.ordinal)
                    self.assertEqual(ord_ans.probability, ans.probability)
            # archive size is linear in N with fixed model/K/Dmax; verify the
            # section invariants directly from the base header map.
            base = unpack_base(delivery.archive.data[:BASE_SIZE])
            header_len, reports_len = base.model_len, base.reports_len
            factors_len, answers_len = base.factors_len, base.answers_len
            pair_total = base.pair_total
            self.assertEqual(factors_len, 8 * model.q * 12)
            self.assertEqual(answers_len, RECORD_SIZE * pair_total)
            self.assertEqual(base.total_len, len(delivery.archive.data))
            self.assertLessEqual(header_len, 8192)  # fixed model section
            self.assertLessEqual(base.index_len, 256 * model.k + 64)
            max_readings = model.k * 12 + 16
            self.assertLessEqual(answers_len, RECORD_SIZE * max_readings)
            # Overall handoff archive is exactly the contiguous section layout
            # and obeys a linear upper bound for fixed model/Q/Dmax/K.
            self.assertEqual(
                delivery.archive.size,
                BASE_SIZE
                + base.model_len + base.index_len + reports_len
                + factors_len + answers_len,
            )
            self.assertLessEqual(
                delivery.archive.size,
                BASE_SIZE + 8192 + (256 * model.k + 64)
                + 1200 * max_readings + factors_len + answers_len,
            )

    def test_query_bytes_grow_logarithmically(self):
        model = canonical_model()
        wo = WorkOrder()
        measured = {}
        with tempfile.TemporaryDirectory() as tmp:
            for n in (64, 256, 1024):
                gen = generate_window(f"budget-{n}", n, 1, model, inject=False)
                delivery = deliver_window(model, f"budget-{n}", n, gen.receipts,
                                          archive_id=f"b{n}")
                path = Path(tmp) / f"b{n}.dcc"
                delivery.archive.write(path)
                max_bytes = 0
                with ArchiveInterface(path) as interface:
                    pairs = delivery.fusion.pairs
                    stride = max(1, len(pairs) // 24)
                    for pair in pairs[::stride][:24]:
                        ep = interface.new_endpoint(f"b{n}")
                        ep.interval_by_frames(pair.cid, pair.lo_frame, pair.hi_frame)
                        max_bytes = max(max_bytes, ep.bytes_used)
                        self.assertLessEqual(max_bytes, wo.quota_bytes(n))
                measured[n] = max_bytes
            # fourfold growth adds only a few key-probe reads (~8 bytes/bit)
            growth = measured[1024] - measured[64]
            allowed = 8 * ((1024).bit_length() - (64).bit_length()) + 2 * RECORD_SIZE + 256
            self.assertLessEqual(growth, allowed, (measured, allowed))
            # Archive size is near-linear: a fourfold frame growth grows the
            # archive by at most ~4.3x (fixed header dilutes the ratio; the
            # audit JSON and answer/factor sections all scale with N*K).
            sizes = {}
            for n in (64, 256, 1024):
                gen = generate_window(f"lin-{n}", n, 2, model, inject=False)
                d = deliver_window(model, f"lin-{n}", n, gen.receipts,
                                   archive_id=f"l{n}")
                sizes[n] = d.archive.size
            self.assertLess(sizes[256] / sizes[64], 4.3)
            self.assertLess(sizes[1024] / sizes[256], 4.3)
            # bytes per frame stabilises as the fixed header is amortised
            self.assertLess(sizes[1024] / 1024, sizes[64] / 64 * 2.0)


class TestCliAndAcceptance(unittest.TestCase):
    def test_cli_build_and_query_in_process(self):
        from durationcompass.patrol.cli import main as cli_main

        model = canonical_model()
        gen = generate_window("cli-unit", 8, 3, model, inject=True)
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp) / "batch.json"
            archive = Path(tmp) / "w.dcc"
            batch.write_text(json.dumps({
                "archive_id": "cli-unit", "window_id": "cli-unit", "frames": 8,
                "model": model.to_dict(),
                "receipts": [r.to_dict() for r in gen.receipts],
            }), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli_main(["build", str(batch), "--out", str(archive)])
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertTrue(summary["ok"])
            recon = reconcile(gen.receipts, model, "cli-unit", 8)
            fusion = fuse(model, recon)
            pair = fusion.pairs[len(fusion.pairs) // 2]
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc = cli_main(["query", str(archive), "--channel", pair.cid,
                               "--lo", str(pair.lo_frame), "--hi", str(pair.hi_frame)])
            self.assertEqual(rc, 0)
            result = json.loads(buf2.getvalue())
            self.assertLessEqual(result["bytes_delivered"],
                                WorkOrder().quota_bytes(8))
            self.assertIn(result["answer"]["status"],
                         {"ok", "zero_interval", "below_representable"})

    def test_quick_acceptance_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run_acceptance(quick=True, run_cli_check=False, out_dir=tmp,
                                     verbose=False)
        self.assertEqual(report["status"], "PASS", report.get("failures"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
