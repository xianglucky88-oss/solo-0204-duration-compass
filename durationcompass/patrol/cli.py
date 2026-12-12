"""Command line surface for the patrol archive contract.

Examples
--------
Build an archive from a JSON batch (model + receipts)::

    python3 -m durationcompass.patrol.cli build batch.json \\
        --out /tmp/win.dcc

Run one brand-new query endpoint against an archive file; the JSON result
includes the exact number of bytes the archive interface delivered::

    python3 -m durationcompass.patrol.cli query /tmp/win.dcc \\
        --channel temp --lo 3 --hi 7

    python3 -m durationcompass.patrol.cli query /tmp/win.dcc \\
        --channel temp --ordinal 2

    python3 -m durationcompass.patrol.cli query /tmp/win.dcc --evidence
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .archive import ArchiveInterface
from .model import PatrolModel
from .receipts import Receipt
from .service import deliver_window


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _dump_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False,
                      default=str)


def cmd_build(args: argparse.Namespace) -> int:
    spec = _load_json(args.input)
    model = PatrolModel.from_dict(spec["model"])
    window_id = str(spec.get("window_id", spec.get("window", "window")))
    frames = int(spec["frames"])
    archive_id = str(spec.get("archive_id", f"archive-{window_id}"))

    if "shards" in spec:
        receipts: Any = [
            [Receipt.from_dict(r) if isinstance(r, dict) else r for r in shard]
            for shard in spec["shards"]
        ]
    else:
        receipts = [Receipt.from_dict(r) for r in spec.get("receipts", ())]

    delivery = deliver_window(
        model, window_id, frames, receipts, archive_id=archive_id
    )
    out_path = Path(args.out) if args.out else Path(f"{archive_id}.dcc")
    delivery.archive.write(out_path)
    summary = {
        "ok": True,
        "archive_id": delivery.archive_id,
        "window_id": delivery.window_id,
        "archive_path": str(out_path.resolve()),
        "archive_bytes": delivery.archive.size,
        "frames": frames,
        "evidence": delivery.evidence.to_dict(),
        "pair_total": len(delivery.answers),
        "reconciliation": {
            "raw_count": delivery.reconciliation.raw_count,
            "clean_count": delivery.reconciliation.clean_count,
            "duplicate_groups": len(delivery.reconciliation.duplicates),
            "bad_count": len(delivery.reconciliation.bad),
            "conflict_count": len(delivery.reconciliation.conflicts),
        },
    }
    print(_dump_json(summary))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    with ArchiveInterface(args.archive) as interface:
        endpoint = interface.new_endpoint(args.archive_id or Path(args.archive).name)
        if args.evidence:
            view = endpoint.evidence()
            result: dict[str, Any] = {"query": "evidence", **view.to_dict()}
        elif args.reports:
            reports = endpoint.fetch_reports()
            result = {
                "query": "reports",
                "reports": reports,
                "bytes_delivered": endpoint.bytes_used,
                "read_calls": endpoint.meter.read_calls,
            }
            print(_dump_json(result))
            return 0
        elif args.ordinal is not None:
            answer = endpoint.interval_by_ordinal(args.channel, int(args.ordinal))
            result = {
                "query": "interval_ordinal",
                "answer": answer.to_dict(),
                "bytes_delivered": endpoint.bytes_used,
                "read_calls": endpoint.meter.read_calls,
                "read_events": endpoint.read_events,
            }
        else:
            if args.lo is None or args.hi is None:
                raise SystemExit("frame query requires --lo and --hi")
            answer = endpoint.interval_by_frames(
                args.channel, int(args.lo), int(args.hi)
            )
            result = {
                "query": "interval_frames",
                "answer": answer.to_dict(),
                "bytes_delivered": endpoint.bytes_used,
                "read_calls": endpoint.meter.read_calls,
                "read_events": endpoint.read_events,
            }
    print(_dump_json(result))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m durationcompass.patrol.cli",
        description="Patrol archive build and metered query interface",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="build an archive from a JSON batch")
    build.add_argument("input", help="batch JSON path")
    build.add_argument("--out", help="archive output path")
    build.set_defaults(func=cmd_build)

    query = sub.add_parser("query", help="run one fresh metered query endpoint")
    query.add_argument("archive", help="archive .dcc path")
    query.add_argument("--archive-id", dest="archive_id")
    query.add_argument("--channel", help="channel id")
    query.add_argument("--lo", type=int, help="left converted frame (open)")
    query.add_argument("--hi", type=int, help="right converted frame (closed)")
    query.add_argument("--ordinal", type=int, help="pair ordinal within channel")
    query.add_argument("--evidence", action="store_true", help="fetch window evidence")
    query.add_argument("--reports", action="store_true", help="fetch reconciliation reports")
    query.set_defaults(func=cmd_query)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, IndexError, ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
