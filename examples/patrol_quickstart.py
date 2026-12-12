#!/usr/bin/env python3
"""Runnable end-to-end quickstart for the patrol archive contract.

Run from the project root (or anywhere; the script adds the project root to
``sys.path``)::

    python3 examples/patrol_quickstart.py

It generates one deterministic window with the required edge cases, reconciles
it under two site shardings, prints the joint evidence and a few interval
boundary probabilities, builds the handoff archive, and serves one query from a
brand-new byte-metered endpoint.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from durationcompass.patrol import (  # noqa: E402
    ArchiveInterface,
    canonical_model,
    deliver_window,
    exhaustive_reference,
    fuse,
    reconcile,
    WorkOrder,
)
from durationcompass.patrol.scenario import generate_window  # noqa: E402


def main() -> int:
    model = canonical_model()
    n, seed = 12, 20261212
    window_id = "quickstart-window"
    generated = generate_window(window_id, n, seed, model, inject=True)

    # Same batch, two site-sharding schemes.
    station_shards = generated.shards_by_station()
    hash_shards = generated.shards_by_hash()
    by_station = deliver_window(model, window_id, n, station_shards,
                                archive_id=f"{window_id}-station")
    by_hash = deliver_window(model, window_id, n, hash_shards,
                             archive_id=f"{window_id}-hash")

    recon = reconcile(generated.receipts, model, window_id, n)
    fusion = fuse(model, recon)
    reference = exhaustive_reference(model, n, recon.clean, fusion.pairs)

    print(f"window={window_id} N={n} seed={seed}")
    print(f"receipts raw={recon.raw_count} clean={recon.clean_count} "
          f"duplicate_groups={len(recon.duplicates)} "
          f"bad={len(recon.bad)} conflicts={len(recon.conflicts)}")
    print(f"joint log evidence: station={by_station.evidence.log_mass:.12f} "
          f"hash={by_hash.evidence.log_mass:.12f} "
          f"exhaustive_ref={reference.log_evidence:.12f}")
    print(f"archive bytes: station={by_station.archive.size} "
          f"hash={by_hash.archive.size}")

    wo = WorkOrder()
    max_bytes = 0
    print("\nsample adjacent-pair interval queries (fresh metered endpoints):")
    with ArchiveInterface(by_station.archive.data) as interface:
        for pair in fusion.pairs[:: max(1, len(fusion.pairs) // 6)][:6]:
            endpoint = interface.new_endpoint(f"{window_id}-station")
            answer = endpoint.interval_by_frames(
                pair.cid, pair.lo_frame, pair.hi_frame
            )
            max_bytes = max(max_bytes, endpoint.bytes_used)
            ref_p = reference.interval_probability[(pair.cid, pair.ordinal)]
            print(
                f"  {pair.cid:10s} ({pair.lo_frame:2d},{pair.hi_frame:2d}] "
                f"p={answer.probability!r:>22} status={answer.status:22s} "
                f"ref={ref_p!r:>22} bytes={endpoint.bytes_used}"
            )
    print(f"\nmax query bytes={max_bytes}; work-order quota(N={n})="
          f"{wo.quota_bytes(n)}; within quota={max_bytes <= wo.quota_bytes(n)}")
    print("QUICKSTART OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
