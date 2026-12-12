"""End-to-end acceptance harness for the patrol archive contract.

Runs the exact scenario described by the task statement:

1. generate one verifiable complete batch per window (with duplicates, bad
   timestamps, identity conflicts, same-instant readings and wide intervals
   containing several boundaries);
2. reconcile under two site shardings (by station and by receipt-id hash);
3. compare per-window joint evidence and every adjacent-pair interval
   probability against an independent same-batch reference (exhaustive path
   enumeration for small windows, high-precision Decimal DP for numeric
   probes);
4. build the linear-size archive and serve every sampled query from a brand-new
   metered query endpoint backed by the archive file, counting every delivered
   byte (index probes included) against the work-order logarithmic quota;
5. check archive size linearity in frame count and subnormal / no-support
   reporting;
6. exercise the JSON CLI as a fresh process.

Exit code is 0 only when every check passes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .. import __file__ as PACKAGE_INIT  # noqa: F401  (kept for path context)
from .archive import (
    BASE_SIZE,
    RECORD_SIZE,
    ArchiveInterface,
    ArchiveAnswer,
    unpack_base,
)
from .engine import (
    Engine,
    MIN_SUBNORMAL,
    decimal_reference,
    exhaustive_reference,
)
from .frames import AffineFrame
from .fuse import fuse
from .model import ChannelSpec, PatrolModel, canonical_model
from .receipts import reconcile
from .scenario import generate_window
from .service import deliver_window
from .workorder import DEFAULT_WORK_ORDER, EXAMPLE_WORK_ORDER, WorkOrder

PATROL_DIR = Path(__file__).resolve().parent
WORKSPACE = PATROL_DIR.parent.parent


def _rel_err(got: float, ref: float) -> float:
    return abs(got - ref) / max(abs(ref), 1e-300)


def compare_probability(got: float | None, ref: float | None,
                        wo: WorkOrder) -> dict[str, Any]:
    """Compare one probability with the mandated precision rules."""
    if ref is None:
        return {
            "ok": got is None,
            "kind": "unsupported",
            "got": got,
            "ref": None,
            "detail": "reference has no support",
        }
    if got is None:
        return {"ok": False, "kind": "missing_result", "got": None, "ref": ref}
    if ref == 0.0:
        return {"ok": got == 0.0, "kind": "zero", "got": got, "ref": 0.0,
                "abs_err": abs(got)}
    if 0.0 < ref < 2.2250738585072014e-308:
        ulp_distance = abs(got - ref) / MIN_SUBNORMAL if got > 0 else float("inf")
        ok = got > 0 and ulp_distance <= wo.subnormal_ulp + 1e-9
        return {
            "ok": ok,
            "kind": "subnormal",
            "got": got,
            "ref": ref,
            "ulp_distance": ulp_distance,
        }
    rel = _rel_err(got, ref)
    abs_err = abs(got - ref)
    ok = rel <= wo.tolerance_rel or abs_err <= wo.tolerance_abs
    return {"ok": ok, "kind": "normal", "got": got, "ref": ref,
            "rel_err": rel, "abs_err": abs_err}


# --------------------------------------------------------------------------
# crafted edge models
# --------------------------------------------------------------------------

def _subnormal_probe_model() -> PatrolModel:
    """Rare length-1 first segment yields a ~1e-320 interval posterior."""
    return PatrolModel(
        name="subnormal-probe",
        states=("A", "B", "C"),
        initial=(1.0, 0.0, 0.0),
        transition=((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)),
        durations=(
            (1e-320, 1.0),   # state A: rare length 1, common length 2
            (0.5, 0.5),      # B supports lengths 1 and 2
            (0.5, 0.5),      # C supports lengths 1 and 2
        ),
        channels=(
            ChannelSpec(
                "one", ("x",),
                ((1.0,), (1.0,), (1.0,)),
                AffineFrame(0, 1, "floor"),
            ),
        ),
    )


def _no_boundary_model() -> PatrolModel:
    """Every state only supports length 2; a 2-frame window has no internal end."""
    return PatrolModel(
        name="no-boundary-probe",
        states=("A", "B"),
        initial=(1.0, 0.0),
        transition=((0.0, 1.0), (1.0, 0.0)),
        durations=((0.0, 1.0), (0.0, 1.0)),
        channels=(
            ChannelSpec("one", ("x",), ((1.0,), (1.0,)), AffineFrame(0, 1)),
        ),
    )


def _impossible_evidence_model() -> PatrolModel:
    """Reading 'x' has zero emission under every state -> no feasible path."""
    return PatrolModel(
        name="impossible-evidence-probe",
        states=("A", "B"),
        initial=(0.5, 0.5),
        transition=((0.0, 1.0), (1.0, 0.0)),
        durations=((1.0,), (1.0,)),
        channels=(
            ChannelSpec("one", ("x", "y"),
                        ((0.0, 1.0), (0.0, 1.0)), AffineFrame(0, 1)),
        ),
    )


def _receipt(rid: str, cid: str, frame: int, content: str,
             station: str = "s1", ts: int | None = None) -> Any:
    from .receipts import Receipt

    return Receipt(
        rid=rid, window="probe", channel=cid, station=station,
        timestamp=frame if ts is None else ts, content=content,
    )


# --------------------------------------------------------------------------
# main acceptance
# --------------------------------------------------------------------------

def run_acceptance(
    workorder: WorkOrder | dict[str, Any] | None = None,
    out_dir: str | Path | None = None,
    *,
    quick: bool = False,
    run_cli_check: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    if workorder is None:
        wo = DEFAULT_WORK_ORDER
    elif isinstance(workorder, WorkOrder):
        wo = workorder
    else:
        wo = WorkOrder.from_dict(workorder)

    out = Path(out_dir) if out_dir else WORKSPACE / ".acceptance_out"
    arch_dir = out / "archives"
    ref_dir = out / "references"
    batch_dir = out / "batches"
    for directory in (arch_dir, ref_dir, batch_dir):
        directory.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    window_reports: list[dict[str, Any]] = []
    scaling_rows: list[dict[str, Any]] = []
    failures: list[str] = []

    def record(check_id: str, ok: bool, detail: str = "", **extra: Any) -> bool:
        entry = {"id": check_id, "ok": bool(ok), "detail": detail, **extra}
        checks.append(entry)
        if not ok:
            failures.append(f"{check_id}: {detail}")
        if verbose:
            print(f"[{'PASS' if ok else 'FAIL'}] {check_id} {detail}")
        return bool(ok)

    model = canonical_model()

    # ---- matrix of small exhaustive windows under both shardings ----------
    if quick:
        exhaustive_cases = [(4, 101), (8, 102)]
        scale_ns = [16, 64, 256]
        samples_per_window = 12
    else:
        exhaustive_cases = [(1, 101), (2, 102), (3, 103), (4, 104),
                            (7, 201), (10, 202), (12, 303)]
        scale_ns = list(EXAMPLE_WORK_ORDER["frame_counts"])  # type: ignore[arg-type]
        samples_per_window = int(EXAMPLE_WORK_ORDER["query_samples_per_window"])

    exhaustive_case_reports: list[dict[str, Any]] = []
    for case_index, (n, seed) in enumerate(exhaustive_cases):
        wid = f"exh-n{n}-s{seed}"
        gen = generate_window(wid, n, seed, model, inject=True, injection_scale=1)
        (batch_dir / f"{wid}.json").write_text(
            json.dumps({"window_id": wid, "frames": n,
                        "receipts": [r.to_dict() for r in gen.receipts]},
                       ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        canonical_recon = reconcile(gen.receipts, model, wid, n)
        canonical_fusion = fuse(model, canonical_recon)
        reference = exhaustive_reference(
            model, n, canonical_recon.clean, canonical_fusion.pairs
        )
        (ref_dir / f"{wid}-reference.json").write_text(
            json.dumps(reference.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        shardings = {
            "station": gen.shards_by_station(),
            "hash": gen.shards_by_hash(),
        }
        deliveries: dict[str, Any] = {}
        case_ok = True
        shard_compare: dict[str, Any] = {}
        for scheme, shards in shardings.items():
            aid = f"{wid}-{scheme}"
            delivery = deliver_window(model, wid, n, shards, archive_id=aid)
            deliveries[scheme] = delivery
            arch_path = arch_dir / f"{aid}.dcc"
            delivery.archive.write(arch_path)

            # reconciliation must reconstruct the same clean batch
            same_clean = tuple(r.to_dict() for r in delivery.reconciliation.clean) \
                == tuple(r.to_dict() for r in canonical_recon.clean)
            same_counts = (
                delivery.reconciliation.raw_count == canonical_recon.raw_count
                and len(delivery.reconciliation.bad) == len(canonical_recon.bad)
                and len(delivery.reconciliation.conflicts) == len(canonical_recon.conflicts)
                and len(delivery.reconciliation.duplicates)
                == len(canonical_recon.duplicates)
            )
            record(f"{wid}/{scheme}/reconcile-invariant", same_clean and same_counts,
                   f"clean={delivery.reconciliation.clean_count} "
                   f"dup={len(delivery.reconciliation.duplicates)} "
                   f"bad={len(delivery.reconciliation.bad)} "
                   f"conflict={len(delivery.reconciliation.conflicts)}")
            case_ok &= same_clean and same_counts

            # evidence vs exhaustive reference
            ev = delivery.engine.evidence
            ev_log_err = abs(ev.log_mass - reference.log_evidence) \
                if ev.supported and reference.log_evidence != float("-inf") else float("inf")
            ev_mass_rel = _rel_err(ev.mass, reference.evidence_mass) \
                if reference.evidence_mass > 0 else 0.0
            ev_ok = ev_log_err <= 1e-8 and ev_mass_rel <= wo.tolerance_rel
            record(f"{wid}/{scheme}/evidence", ev_ok,
                   f"log_mass={ev.log_mass:.12f} ref={reference.log_evidence:.12f} "
                   f"log_err={ev_log_err:.2e} mass_rel={ev_mass_rel:.2e} "
                   f"paths={reference.path_count}")
            case_ok &= ev_ok

            # every pair: engine answer vs exhaustive reference
            pair_results = []
            max_rel = 0.0
            max_abs = 0.0
            pair_ok = True
            for answer in delivery.answers:
                ref_p = reference.interval_probability[(answer.cid, answer.ordinal)]
                cmp = compare_probability(answer.probability, ref_p, wo)
                pair_results.append({**answer.to_dict(), "reference": ref_p,
                                     "comparison": cmp})
                if not cmp["ok"]:
                    pair_ok = False
                if cmp.get("kind") == "normal":
                    max_rel = max(max_rel, cmp.get("rel_err", 0.0))
                    max_abs = max(max_abs, cmp.get("abs_err", 0.0))
            record(f"{wid}/{scheme}/interval-reference", pair_ok,
                   f"pairs={len(delivery.answers)} max_rel={max_rel:.3e} "
                   f"max_abs={max_abs:.3e}")
            case_ok &= pair_ok

            # archive queries through fresh metered endpoints (frame keys, all pairs)
            query_rows = []
            max_bytes = 0
            archive_ok = True
            with ArchiveInterface(arch_path) as interface:
                # evidence query from a fresh endpoint (base header only)
                ep = interface.new_endpoint(aid)
                ev_view = ep.evidence()
                max_bytes = max(max_bytes, ep.bytes_used)
                if ep.bytes_used > wo.quota_bytes(n):
                    archive_ok = False
                if ev_view.log_evidence is None or abs(
                    ev_view.log_evidence - delivery.engine.log_mass
                ) > 1e-12:
                    archive_ok = False
                for pair in delivery.fusion.pairs:
                    ep = interface.new_endpoint(aid)
                    try:
                        ans = ep.interval_by_frames(
                            pair.cid, pair.lo_frame, pair.hi_frame
                        )
                    except KeyError:
                        # duplicate same-frame keys resolve to the first record;
                        # fall back to ordinal for exact ordinal accounting.
                        ep2 = interface.new_endpoint(aid)
                        ans = ep2.interval_by_ordinal(pair.cid, pair.ordinal)
                        used = ep2.bytes_used
                        events = ep2.read_events
                    else:
                        used = ep.bytes_used
                        events = ep.read_events
                    max_bytes = max(max_bytes, used)
                    cap = wo.quota_bytes(n)
                    if used > cap:
                        archive_ok = False
                    engine_ans = delivery.engine.answer_for_pair(pair)
                    value_match = (
                        (ans.probability == engine_ans.probability)
                        or (ans.probability is None and engine_ans.probability is None)
                    )
                    status_match = ans.status == engine_ans.status or (
                        pair.same_frame and ans.status == "zero_interval"
                    )
                    if not value_match or not status_match:
                        archive_ok = False
                        query_rows.append({"pair": pair.key(), "mismatch": True})
                    query_rows.append({
                        "cid": pair.cid, "ordinal": pair.ordinal,
                        "lo": pair.lo_frame, "hi": pair.hi_frame,
                        "bytes": used, "calls": len(events),
                        "answer": ans.to_dict(),
                    })
            quota_cap = wo.quota_bytes(n)
            record(f"{wid}/{scheme}/archive-query-budget", archive_ok,
                   f"quota={quota_cap} max_bytes={max_bytes} "
                   f"archive={delivery.archive.size}B pairs={len(delivery.answers)}")
            case_ok &= archive_ok
            shard_compare[scheme] = {
                "archive_bytes": delivery.archive.size,
                "max_query_bytes": max_bytes,
                "quota": quota_cap,
                "pair_checks": query_rows,
            }
            window_reports.append({
                "window_id": wid, "scheme": scheme, "n": n, "seed": seed,
                "raw": gen.injection_counts,
                "reconciliation": delivery.reconciliation.report(),
                "evidence": delivery.evidence.to_dict(),
                "reference_evidence": reference.to_dict(),
                "pair_count": len(delivery.answers),
                "max_pair_rel_err": max_rel,
                "max_pair_abs_err": max_abs,
                "archive_bytes": delivery.archive.size,
                "query_max_bytes": max_bytes,
                "quota_bytes": quota_cap,
                "case_ok": case_ok,
            })

        # shard schemes must agree with each other numerically
        st = deliveries["station"]
        ha = deliveries["hash"]
        shard_num_ok = (
            st.engine.log_mass == ha.engine.log_mass
            and tuple(a.probability for a in st.answers)
            == tuple(a.probability for a in ha.answers)
            and tuple(a.status for a in st.answers)
            == tuple(a.status for a in ha.answers)
        )
        record(f"{wid}/two-sharding-agreement", shard_num_ok,
               "station and hash shardings produce identical evidence/answers")
        case_ok &= shard_num_ok
        exhaustive_case_reports.append({"window_id": wid, "ok": case_ok})

    # ---- numeric precision probes (Decimal high precision oracle) --------
    precision_probes = []
    # subnormal preservation
    tiny_model = _subnormal_probe_model()
    tiny_recon = reconcile(
        [_receipt("r0", "one", 0, "x"),
         _receipt("r1", "one", 1, "x"),
         _receipt("r2", "one", 2, "x")],
        tiny_model, "probe", 3,
    )
    tiny_fusion = fuse(tiny_model, tiny_recon)
    tiny_engine = Engine(tiny_fusion)
    tiny_pair = tiny_fusion.pairs[0]
    tiny_ans = tiny_engine.interval(tiny_pair)
    dec_answers = decimal_reference(
        tiny_model, tiny_recon, tiny_fusion.pairs, precision=70
    )
    dec_p = dec_answers[(tiny_pair.cid, tiny_pair.ordinal)]
    cmp_tiny = compare_probability(tiny_ans.probability, dec_p, wo)
    ulp_dist = (
        abs(tiny_ans.probability - dec_p) / MIN_SUBNORMAL
        if tiny_ans.probability and dec_p is not None
        else float("inf")
    )
    tiny_ok = (
        tiny_ans.status == "ok" and tiny_ans.probability is not None
        and tiny_ans.probability > 0.0
        and tiny_ans.probability < 2.225e-308
        and ulp_dist <= max(wo.subnormal_ulp, 4)
    )
    record("precision/subnormal-preserved", tiny_ok,
           f"engine={tiny_ans.probability!r} hex={tiny_ans.probability.hex() if tiny_ans.probability else None} "
           f"decimal={dec_p!r} ulp_distance={ulp_dist:.2f}")
    precision_probes.append({
        "name": "rare-tail-subnormal",
        "engine": tiny_ans.to_dict(), "decimal_reference": dec_p,
        "ulp_distance": ulp_dist, "ok": tiny_ok,
    })

    # normal-value precision vs Decimal on the canonical small window
    pn_model = canonical_model()
    pn_gen = generate_window("precision-normal", 24, 777, pn_model, inject=False)
    pn_recon = reconcile(pn_gen.receipts, pn_model, "precision-normal", 24)
    pn_fusion = fuse(pn_model, pn_recon)
    pn_engine = Engine(pn_fusion)
    pn_dec = decimal_reference(pn_model, pn_recon, pn_fusion.pairs, precision=50)
    normal_max_rel = 0.0
    normal_ok = True
    for ans in pn_engine.answers:
        ref_p = pn_dec[(ans.cid, ans.ordinal)]
        cmp = compare_probability(ans.probability, ref_p, wo)
        if not cmp["ok"]:
            normal_ok = False
        if cmp.get("kind") == "normal":
            normal_max_rel = max(normal_max_rel, cmp["rel_err"])
    record("precision/normal-vs-decimal-1e-9", normal_ok,
           f"pairs={len(pn_engine.answers)} max_rel_err={normal_max_rel:.3e}")
    precision_probes.append({
        "name": "normal-vs-decimal", "pairs": len(pn_engine.answers),
        "max_rel_err": normal_max_rel, "ok": normal_ok,
    })

    # truly unsupported event (structurally no boundary in interval)
    nb_model = _no_boundary_model()
    nb_recon = reconcile(
        [_receipt("a0", "one", 0, "x"), _receipt("a1", "one", 1, "x")],
        nb_model, "probe", 2,
    )
    nb_fusion = fuse(nb_model, nb_recon)
    nb_engine = Engine(nb_fusion)
    nb_ans = nb_engine.answers[0]
    nb_ok = nb_ans.status == "no_boundary_mass" and nb_ans.probability is None
    record("support/no-boundary-reported-separately", nb_ok,
           f"status={nb_ans.status} probability={nb_ans.probability}")
    precision_probes.append({"name": "no_boundary_support",
                              "answer": nb_ans.to_dict(), "ok": nb_ok})

    # impossible window evidence
    ie_model = _impossible_evidence_model()
    ie_recon = reconcile(
        [_receipt("i0", "one", 0, "x"), _receipt("i1", "one", 1, "x")],
        ie_model, "probe", 2,
    )
    ie_fusion = fuse(ie_model, ie_recon)
    ie_engine = Engine(ie_fusion)
    ie_ev_ok = ie_engine.evidence.supported is False and ie_engine.log_mass == float("-inf")
    ie_pair = ie_engine.answers[0]
    ie_pair_ok = ie_pair.status == "no_window_evidence" and ie_pair.probability is None
    # archive must carry the distinct unsupported reporting through the endpoint
    ie_delivery = deliver_window(ie_model, "probe", 2,
                                 [_receipt("i0", "one", 0, "x"),
                                  _receipt("i1", "one", 1, "x")],
                                 archive_id="probe-impossible")
    ie_path = arch_dir / "probe-impossible.dcc"
    ie_delivery.archive.write(ie_path)
    with ArchiveInterface(ie_path) as interface:
        ep = interface.new_endpoint("probe-impossible")
        ev_view = ep.evidence()
        ep2 = interface.new_endpoint("probe-impossible")
        arch_ans = ep2.interval_by_ordinal("one", 0)
    ie_archive_ok = (
        ev_view.supported is False and arch_ans.status == "no_window_evidence"
        and arch_ans.probability is None
    )
    record("support/impossible-evidence-reported",
           ie_ev_ok and ie_pair_ok and ie_archive_ok,
           f"engine_supported={ie_engine.evidence.supported} "
           f"pair_status={ie_pair.status} archive_status={arch_ans.status} "
           f"evidence_bytes={ep.bytes_used} query_bytes={ep2.bytes_used}")
    precision_probes.append({"name": "impossible_evidence",
                             "engine_evidence": ie_engine.evidence.to_dict(),
                             "pair": ie_pair.to_dict(),
                             "archive_answer": arch_ans.to_dict(),
                             "ok": ie_ev_ok and ie_pair_ok and ie_archive_ok})

    # ---- byte scaling + archive linearity sweep --------------------------
    scaling_ok = True
    prev_row: dict[str, Any] | None = None
    for n in scale_ns:
        wid = f"scale-n{n}"
        gen = generate_window(wid, n, 9000 + n, model, inject=True,
                              injection_scale=1 if n <= 1024 else 0)
        delivery = deliver_window(model, wid, n, gen.shards_by_station(),
                                  archive_id=f"{wid}-station")
        arch_path = arch_dir / f"{wid}.dcc"
        delivery.archive.write(arch_path)
        data = delivery.archive.data
        base = unpack_base(data[:BASE_SIZE])

        total_len = base.total_len
        header_len = base.model_len
        index_len = base.index_len
        reports_len = base.reports_len
        factors_len = base.factors_len
        answers_len = base.answers_len
        pair_total = base.pair_total

        linear_factors_ok = factors_len == 8 * model.q * n
        header_constant_ok = header_len <= 8192  # fixed model/Q/K/alphabets
        index_constant_ok = index_len <= 256 * model.k + 64
        # clean readings <= K*n + bounded same-frame injections
        max_readings = model.k * n + 16
        answers_linear_ok = answers_len <= RECORD_SIZE * max_readings + RECORD_SIZE
        archive_linear_ok = (
            total_len == len(data) and linear_factors_ok
            and header_constant_ok and index_constant_ok and answers_linear_ok
        )

        # deterministic sample of pair queries through fresh file endpoints
        pairs = delivery.fusion.pairs
        sampled = _sample_pairs(pairs, samples_per_window)
        max_bytes = 0
        min_bytes = None
        byte_values = []
        sample_ok = True
        with ArchiveInterface(arch_path) as interface:
            for pair in sampled:
                ep = interface.new_endpoint(f"{wid}")
                ans = ep.interval_by_frames(pair.cid, pair.lo_frame, pair.hi_frame)
                used = ep.bytes_used
                byte_values.append(used)
                max_bytes = max(max_bytes, used)
                min_bytes = used if min_bytes is None else min(min_bytes, used)
                cap = wo.quota_bytes(n)
                if used > cap:
                    sample_ok = False
                engine_ans = delivery.engine.answer_for_pair(pair)
                if ans.status != engine_ans.status and not pair.same_frame:
                    sample_ok = False
                if ans.probability != engine_ans.probability and not (
                    ans.probability is None and engine_ans.probability is None
                ):
                    sample_ok = False
            ep_ev = interface.new_endpoint(f"{wid}")
            ep_ev.evidence()
            ev_bytes = ep_ev.bytes_used
            if ev_bytes > wo.quota_bytes(n):
                sample_ok = False

        cap = wo.quota_bytes(n)
        row = {
            "n": n,
            "archive_bytes": len(data),
            "header_bytes": header_len,
            "index_bytes": index_len,
            "reports_bytes": reports_len,
            "factors_bytes": factors_len,
            "answers_bytes": answers_len,
            "pair_total": pair_total,
            "archive_bytes_per_frame": len(data) / n,
            "query_bytes_min": min(byte_values) if byte_values else None,
            "query_bytes_max": max_bytes,
            "query_bytes_mean": sum(byte_values) / len(byte_values) if byte_values else 0.0,
            "evidence_bytes": ev_bytes,
            "quota_bytes": cap,
            "quota_respected": max_bytes <= cap and ev_bytes <= cap,
            "archive_linear_checks": {
                "factors_8QN": linear_factors_ok,
                "model_header_constant": header_constant_ok,
                "index_constant": index_constant_ok,
                "answers_bound": answers_linear_ok,
                "total_matches": total_len == len(data),
            },
            "sample_queries": len(sampled),
            "sample_answers_match_engine": sample_ok,
        }
        scaling_rows.append(row)
        row_ok = archive_linear_ok and row["quota_respected"] and sample_ok
        scaling_ok &= row_ok
        record(f"scale/n{n}", row_ok,
               f"archive={len(data)}B ({len(data)/n:.1f}B/frame) "
               f"query_max={max_bytes}B quota={cap}B pairs={pair_total}")

        # empirical logarithmic slope: quadrupling N adds only O(log) probes
        if prev_row is not None and n >= 4 * prev_row["n"]:
            bits_growth = n.bit_length() - prev_row["n"].bit_length()
            allowed_growth = 8 * bits_growth + 2 * RECORD_SIZE + 512
            slope_ok = row["query_bytes_max"] <= prev_row["query_bytes_max"] + allowed_growth
            record(f"scale/log-slope/{prev_row['n']}->{n}", slope_ok,
                   f"b {prev_row['query_bytes_max']} -> {row['query_bytes_max']} "
                   f"allowed+{allowed_growth}")
            scaling_ok &= slope_ok
        prev_row = row

    record("scaling/archive-linear-and-log-quota", scaling_ok,
           f"points={len(scaling_rows)}")

    # ---- CLI fresh-process check -----------------------------------------
    cli_check_ok = True
    cli_detail = "skipped"
    if run_cli_check and not quick:
        cli_check_ok, cli_detail = _run_cli_check(out, model, wo, verbose)
        record("cli/fresh-process-query", cli_check_ok, cli_detail)
    elif run_cli_check and quick:
        cli_check_ok, cli_detail = _run_cli_check(out, model, wo, verbose)
        record("cli/fresh-process-query", cli_check_ok, cli_detail)

    status = "PASS" if not failures else "FAIL"
    report = {
        "status": status,
        "work_order_id": wo.work_order_id,
        "quota_spec": dict(wo.quota_spec or {}),
        "tolerance_rel": wo.tolerance_rel,
        "generated_at": "deterministic",
        "checks": checks,
        "windows": window_reports,
        "precision_probes": precision_probes,
        "scaling": scaling_rows,
        "failures": failures,
        "artifacts": {
            "out_dir": str(out),
            "archives": str(arch_dir),
            "references": str(ref_dir),
            "batches": str(batch_dir),
        },
    }
    report_path = out / "acceptance_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    if verbose:
        print("\n" + "=" * 72)
        print(f"ACCEPTANCE {status} — {len(checks)} checks, "
              f"{len(failures)} failures")
        print(f"report: {report_path}")
    return report



def _sample_pairs(pairs: Any, limit: int) -> list[Any]:
    pairs = list(pairs)
    if len(pairs) <= limit:
        return pairs
    # Even stride across the global ordered pair list keeps channel coverage.
    step = len(pairs) / limit
    return [pairs[int(i * step)] for i in range(limit)]


def _run_cli_check(out: Path, model: PatrolModel, wo: WorkOrder,
                    verbose: bool) -> tuple[bool, str]:
    """Exercise build+query through ``python -m ...cli`` as fresh processes."""
    try:
        wid = "cli-demo"
        gen = generate_window(wid, 12, 555, model, inject=True)
        batch_path = out / "cli_batch.json"
        batch_path.write_text(json.dumps({
            "archive_id": "cli-demo-archive",
            "window_id": wid,
            "frames": 12,
            "model": model.to_dict(),
            "receipts": [r.to_dict() for r in gen.receipts],
        }, ensure_ascii=False, default=str), encoding="utf-8")
        archive_path = out / "cli_demo.dcc"
        env = dict(os.environ)
        build = subprocess.run(
            [sys.executable, "-m", "durationcompass.patrol.cli", "build",
             str(batch_path), "--out", str(archive_path)],
            cwd=str(WORKSPACE), capture_output=True, text=True, timeout=180,
            env=env,
        )
        if build.returncode != 0:
            return False, f"build rc={build.returncode}: {build.stderr[-400:]}"
        build_summary = json.loads(build.stdout)
        # pick a real adjacent pair from the generated reconciled data
        recon = reconcile(gen.receipts, model, wid, 12)
        fusion = fuse(model, recon)
        pair = fusion.pairs[len(fusion.pairs) // 2]
        query = subprocess.run(
            [sys.executable, "-m", "durationcompass.patrol.cli", "query",
             str(archive_path), "--channel", pair.cid,
             "--lo", str(pair.lo_frame), "--hi", str(pair.hi_frame)],
            cwd=str(WORKSPACE), capture_output=True, text=True, timeout=180,
            env=env,
        )
        if query.returncode != 0:
            return False, f"query rc={query.returncode}: {query.stderr[-400:]}"
        qjson = json.loads(query.stdout)
        used = int(qjson["bytes_delivered"])
        cap = wo.quota_bytes(12)
        answer = qjson["answer"]
        engine = Engine(fusion)
        expected = engine.answer_for_pair(pair)
        value_ok = answer["probability"] == expected.probability or (
            answer["probability"] is None and expected.probability is None
        )
        ok = build_summary.get("ok") and archive_path.exists() and used <= cap and value_ok
        return ok, (f"archive={build_summary['archive_bytes']}B "
                    f"query_bytes={used} cap={cap} "
                    f"p={answer['probability']!r} status={answer['status']}")
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run patrol acceptance checks")
    parser.add_argument("--workorder", help="path to work-order JSON")
    parser.add_argument("--out", help="output directory")
    parser.add_argument("--quick", action="store_true",
                        help="small fast matrix for smoke testing")
    parser.add_argument("--no-cli", action="store_true",
                        help="skip the subprocess CLI check")
    parser.add_argument("--quota-bytes", type=int, default=None,
                        help="override the per-query byte quota with a fixed cap")
    args = parser.parse_args(argv)

    wo = None
    if args.workorder:
        wo = WorkOrder.from_dict(
            json.loads(Path(args.workorder).read_text(encoding="utf-8"))
        )
    if args.quota_bytes is not None:
        wo = WorkOrder(
            work_order_id="cli-fixed-quota",
            quota_spec={"kind": "fixed", "bytes": int(args.quota_bytes)},
        )
    report = run_acceptance(
        wo, args.out, quick=args.quick, run_cli_check=not args.no_cli
    )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
