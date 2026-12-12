# Patrol layer — multi-station unsynchronized window inference

This document specifies the extension delivered for the inspection-platform
task on top of `durationcompass` (the explicit-duration segmentation library
described in `PROJECT_SPEC.md`).  It is pure Python 3.11 standard library.

## 1. What is delivered

For each device window of `N` common integer frames:

1. **Reconciled ingestion** of receipts split across station shards, with
   global de-duplication and separate reports for bad timestamps and identity
   conflicts.
2. **Joint multi-channel observation evidence** — the exact log-likelihood
   (`log P(observations | model)`) of the whole window under a shared
   explicit-duration segment model with one registered per-channel emission
   table and time conversion.
3. **Interval boundary queries** — for every adjacent valid reading pair of
   every channel, the exact posterior probability that at least one true
   segment boundary lies in the registered interval `(lo, hi]` of converted
   frame-boundary coordinates.
4. **A handoff archive** (`.dcc`, version 2 binary) whose size is linear in
   `N` for fixed model / max segment length / channel count, plus a metered
   archive interface where every fresh acceptance query endpoint fetches only
   `O(log N)` bytes (including index probes).
5. **A self-checking acceptance harness** that generates one verifiable batch,
   shards it two ways (by station and by receipt-id hash), and compares every
   evidence and interval result against an independent same-batch reference
   (exhaustive path enumeration for small windows; 70-digit `Decimal` DP for
   numeric probes), while enforcing the work-order byte quota and the
   `1e-9` precision rule.

Commands:

```sh
python3 -m durationcompass.patrol.acceptance            # full matrix + report
python3 -m durationcompass.patrol.acceptance --quick    # fast smoke matrix
python3 -m durationcompass.demo patrol                  # quick acceptance via demo
python3 -m unittest discover -s tests -v               # 15 regression tests
python3 run_patrol_acceptance.py --quick                # root wrapper
python3 examples/patrol_quickstart.py                   # end-to-end API demo
```

The full run writes `.acceptance_out/acceptance_report.json`, per-window
reference JSON, generated batches and the archives used by the metered query
checks.  The shipped example work order is `workorder.example.json`
(`--workorder`).

Latest observed full-matrix result: **82 checks PASS, 0 failures**
(`N` sweep 8…32768, 102,177 pairs at `N=32768`); max bytes delivered to one
fresh interval endpoint grew `303 → 391` while `N` grew `8 → 32768` (exactly
~8 bytes per extra binary-search bit plus the constant index/header), against
a work-order quota of `1472 → 2624` bytes.

## 2. Coordinate and interval semantics

* Each channel registers a conversion from its raw timestamps to **common
  integer frames** (`AffineFrame(origin, step, rounding)` with exact
  `Fraction` arithmetic, or a callable).  The window has an explicit frame
  count `N` supplied by the window/work-order registry; it is **not** inferred
  from the receipt extent.
* Frame slot `j` (`0 ≤ j < N`) carries the fused emission for that frame.
  A reading converted to frame `f` contributes to slot `f`; valid converted
  frames must satisfy `0 ≤ f < N`.
* Segment coordinates are the same integer axis: a segment covering slots
  `[start, end)` has its end boundary at coordinate `end`; internal true
  segment boundaries are the segment ends `k` with `1 ≤ k < N`.
* A query between the two adjacent valid readings at converted frames `a`
  and `b` asks for a boundary in the **left-open, right-closed** set

      I = (a, b] = {k ∈ ℤ : a < k ≤ b} = {a+1, …, b}.

  The first reading's frame coordinate is excluded; the second reading's
  frame coordinate is included.  This matches the existing half-open segment
  indexing convention shifted by the task's explicit interval rule.
* If the two readings convert to the **same frame** (`a == b`), `(a, a]` is
  empty and the result is exactly `0.0` with status `zero_interval` (the
  archive stores the same).
* A frame with no valid reading still occupies one actual frame: its joint
  emission factor is `1` (all channels marginalised), and the DP still runs
  over all `N` frames.

## 3. Model and registrations

```python
from durationcompass.patrol import PatrolModel, ChannelSpec, AffineFrame

model = PatrolModel(
    states=("standby", "working", "fault"),   # Q >= 2 unique labels
    initial=(0.70, 0.20, 0.10),              # pi_s, normalised rows
    transition=((0.0, 0.8, 0.2), ...),       # T[r][s]; diagonal MUST be 0
    durations=((0.30, 0.30, 0.20, 0.12, 0.08), ...),  # D_s(d), d=1..len(row)
    channels=(
        ChannelSpec(
            cid="temp",
            alphabet=("cool", "warm", "hot"),
            emissions=((0.8, 0.18, 0.02), ...),   # Q x A_c, P(content|state)
            conversion=AffineFrame(origin=1_700_000_000, step=1, rounding="floor"),
        ),
        ...
    ),
)
```

Probability rows are validated and canonically normalised with
`durationcompass.weights.normalized` (non-negative finite, sum within
`1e-12`).  Zero entries are structural zeros (impossible symbols,
transitions or durations) and are preserved.  `PatrolModel.to_dict/from_dict`
provide JSON serialization for the CLI.

The built-in `canonical_model()` is the 3-state / 4-channel model used by the
acceptance scenario (different clocks and alphabets per channel).

## 4. Receipt ingestion and reporting

`Receipt(rid, window, channel, station, timestamp, content)` is one raw
receipt.  `reconcile(receipts_or_shards, model, window, frames)` accepts a flat
iterable of receipts/mappings **or an iterable of station shards** (each shard
an iterable).  Processing is deterministic and order-independent (receipts are
canonically sorted before grouping), so any partition of the same batch yields
the same `Reconciliation`.

Classification (reports are disjoint in intent and all are exposed):

* **bad timestamp** (`BadRecord.reason`): unparseable/empty/non-finite
  timestamp, a converter failure or non-integer result, or a converted frame
  outside `[0, N-1]` (`frame_out_of_range`).  Also `unknown_channel` and
  `unknown_content` are reported as separate bad-record reasons.  These
  receipts never enter evidence.
* **identity conflict** (`ConflictRecord`): one `rid` carrying more than one
  distinct content.  Every receipt of that identity is withheld from
  evidence and the full group is listed.
* **duplicate** (`DuplicateRecord`): after bad/conflict handling, receipts
  with the same `(rid, content)` count once; the canonical copy enters the
  clean set and the additional deliveries (including cross-station copies) are
  counted with their stations and occurrence count.
* **clean readings** (`Reading`): sorted by `(channel order, frame, rid,
  station)`; `Reconciliation.by_channel[cid]` is the per-channel sequence in
  frame order (ties broken by `rid`).

The reconciliation report dict (`Reconciliation.report()`) is embedded in the
archive `REPORTS` section and is fetchable through
`QueryEndpoint.fetch_reports()` / `cli query --reports`.

## 5. Joint evidence and interval posterior

### Fusion

For each frame `j` and state `s`:

    G[j,s] = sum over clean readings at frame j of
             log E_{channel(c)}[s, content]

so same-instant independent readings multiply their conditional probabilities
(cross-channel by construction; multiple distinct receipts of one channel at
one frame are all included).  A zero conditional probability makes `G=-inf`;
prefix zero-counts make segment windows exactly impossible without
`-inf - -inf` arithmetic.

### Exact-duration DP (log domain)

Mirrors the trusted `durationcompass` forward/backward messages, with the
single-channel emission prefix replaced by the fused `G`:

* `enter[0][s] = log pi_s`;
* `finish[t][s] = log-sum-exp over segment length d of
   enter[t-d][s] + log D_s(d) + sum_{j=t-d}^{t-1} G[j,s]`;
* `enter[t][s] = log-sum-exp_k (finish[t][k] + log T[k][s])`;
* backward `next_state` / `after` are the symmetric suffix messages;
* joint evidence `log Z = logsumexp_s finish[N][s]` (with the forward/backward
  cross-check computed as in `durationcompass.likelihood.analyze`).

All sums use `durationcompass.logmath.total` (stable max + `fsum(exp(...))`);
no unscaled path weights are exponentiated inside the DP.

### Interval event numerator (first-boundary decomposition)

For `(a,b]`, each satisfying full segmentation has a unique **first** segment
end `k ∈ {a+1,…,b}` inside the interval.  If the segment ending at `k` has
state `s`, length `d`, starts at `l = k-d ≤ a`, its full-path log mass is

    enter[l][s] + W_s(l,k) + after[k][s],

where `W_s` is `log D_s(d) +` fused emission log-window.  Summing these terms
with stable log-sum-exp gives `log Z_E`; the answer is

    P(E | O) = exp(log Z_E − log Z).

Paths containing several boundaries in the interval are counted exactly once
(at the first one).  A complement/spanning-segment formula
(`Engine.complement_log_mass`) agrees in tests and is used as a cross-check.

Result statuses (`IntervalAnswer.status` / archive record code):

| status | meaning | `probability` |
| --- | --- | --- |
| `ok` | positive representable posterior (normal or subnormal; `subnormal=True` when `< 2.225e-308`) | float |
| `zero_interval` | pair maps to the same frame (`(f,f]` empty) | `0.0` |
| `no_window_evidence` | the whole window has no feasible segmentation (`Z=-inf`) | `null` (reported separately) |
| `no_boundary_mass` | no compatible path has a boundary in the interval | `null` (true no-support, reported separately) |
| `below_representable` | ratio rounds below the smallest subnormal | `0.0` |

Conversion to float uses `math.exp` of the log difference, which rounds to
the nearest representable float including the smallest subnormal
(`5e-324`); a crafted `~1.25e-320` tail probe matches a 70-digit `Decimal`
oracle with ULP distance 0.

### Precision contract enforced in acceptance/tests

* normal nonzero values: relative error vs the independent reference
  `≤ 1e-9` (observed ~`1e-14` vs exhaustive float enumeration and ~`1.6e-14`
  vs `Decimal` at 50 digits);
* subnormal results: positive support preserved and within one minimum float
  spacing of the high-precision reference;
* genuinely unsupported cases are returned as distinct statuses / `null`,
  never as a fabricated number.

## 6. Archive format and byte budget

File magic `DCCPAT01`, version 2, little-endian, stdlib `struct` only.
Sections are contiguous after a fixed `BASE` map (129 bytes for the current
field layout):

| section | content | size |
| --- | --- | --- |
| `BASE` | magic/version, total length, five `(offset,length)` pairs, `N,Q,K,Dmax`, pair total, log evidence + status | fixed `BASE_SIZE` |
| `MODEL` | full model JSON-like binary codec: labels, π, T, duration laws, per-channel alphabets/emissions/conversions, channel directory, reconciliation counts | `O(1)` in `N` for fixed model/K/alphabets |
| `INDEX` | compact per-channel directory: `(rel_offset, count, record_size, cid)` + cid bytes | `O(K)` |
| `REPORTS` | JSON reconciliation report incl. anomaly lists and clean readings | `O(R)` where `R` is the receipt count, hence `O(KN + anomalies)` |
| `FACTORS` | fused `G[s][j]` as `N·Q` float64 | `8 Q N` |
| `ANSWERS` | one 32-byte record per adjacent pair: `lo i32, hi i32, ordinal i32, status u8, subnormal u8, pad 2, probability f64, log_numerator f64` | `32·Σ(r_c−1)` |

Therefore, with fixed model, `Dmax` and `K`, the handoff archive byte count is
`C0 + C1·N` (measured coefficient ≈ 565–581 B/frame at large `N` for the
4-channel demo model, dominated by the audited JSON report and answer
records).  The acceptance asserts the exact section identities and linear
bounds at every sweep point.

### Metered query protocol

`ArchiveInterface(source)` is the archive side; `source` is either the archive
bytes or a path (file reads use `os.pread`).  `interface.new_endpoint(
archive_id)` creates a **fresh** `QueryEndpoint` with its own `ByteMeter`; the
endpoint knows only the archive id and the query condition.  Every
`read_range` call accounts for the bytes actually delivered (no hidden
prefetch; each event records `offset/requested/delivered`).

* `endpoint.evidence()` reads only `BASE` → `BASE_SIZE` bytes and returns the
  evidence scalar/status and frame counts.
* `endpoint.interval_by_ordinal(cid, j)` reads `BASE` + `INDEX` then one
  32-byte record — constant in `N`.
* `endpoint.interval_by_frames(cid, lo, hi)` reads `BASE` + `INDEX`, performs
  a lower-bound binary search over the channel's sorted records reading only
  the 8-byte `(lo,hi)` key prefix per probe, then reads the hit record.  Total
  bytes ≈ `BASE_SIZE + INDEX_LEN + 8·⌈log2 r_c⌉ + RECORD_SIZE` —
  `O(log N)` with a small constant.  The returned `ArchiveAnswer` is decoded
  solely from archive bytes (the query side never sees the raw batch or the
  in-process engine).
* `endpoint.fetch_reports()` / `fetch_model_header()` are separate auditor
  queries with their own metered byte counts.

The work order gives the concrete per-query cap.  `WorkOrder.from_dict` accepts:

```json
{ "work_order_id": "WO-...", "tolerance_rel": 1e-9, "subnormal_ulp": 1,
  "quota": { "kind": "log2_bits", "base_bytes": 64, "per_bit_bytes": 96,
             "floor_bytes": 1024 } }
```

or `{"quota": {"kind": "fixed", "bytes": 4096}}`, a top-level
`"quota_bytes": N`, or `{"quota": {"kind": "formula", "expression": "1024 + 128 * n.bit_length()"}}`.
`WorkOrder.quota_bytes(N)` is the cap checked for every sampled fresh endpoint
in the acceptance.  The CLI accepts `--workorder` and `--quota-bytes`.

## 7. Public API map

| Need | Entry |
| --- | --- |
| Build a model | `durationcompass.patrol.PatrolModel`, `ChannelSpec`, `AffineFrame`, `canonical_model()` (also re-exported at `durationcompass` root and flat aliases `durationcompass.model`-style modules `durationcompass.frames/.receipts/.archive/.inspection`) |
| Reconcile shards | `reconcile(receipts_or_shards, model, window_id, frames) -> Reconciliation` |
| Fuse | `fuse(model, reconciliation) -> Fusion` |
| Exact inference + queries | `Engine(fusion)` with `.evidence`, `.answers`, `.interval(pair)`, `.answer_by_frames(...)` |
| One-call delivery + archive | `deliver_window(model, window_id, frames, receipts_or_shards, archive_id=...) -> WindowDelivery`; `deliver_batch(model, specs)` |
| Build archive bytes/file | `build_archive(...)`, `Archive(...).write(path)` |
| Metered queries | `ArchiveInterface(path_or_bytes)`, `.new_endpoint(id)`, `QueryEndpoint.interval_by_frames/interval_by_ordinal/evidence/fetch_reports`; helper `query_interval(...)` |
| References | `exhaustive_reference(...)` (small windows), `decimal_reference(...)` (high precision) |
| Work order | `WorkOrder.from_dict`, `.quota_bytes(n)` |
| Acceptance | `run_acceptance(workorder=None, out_dir=None, quick=False, run_cli_check=True)` |
| CLI | `python3 -m durationcompass.patrol.cli build batch.json --out w.dcc`; `... query w.dcc --channel c --lo a --hi b [--ordinal j] [--evidence] [--reports]` (JSON result includes `bytes_delivered` and `read_events`) |

The JSON batch schema for `cli build` is:

```json
{
  "archive_id": "win-1", "window_id": "win-1", "frames": 16,
  "model": { "name": "...", "states": [...], "initial": [...],
             "transition": [[...]], "durations": [[...]],
             "channels": [ { "cid": "...", "alphabet": [...],
                             "emissions": [[...]],
                             "conversion": {"kind":"affine","origin":0,"step":1,"rounding":"floor"} } ] },
  "receipts": [ {"rid":"...", "window":"win-1", "channel":"temp",
                 "station":"S1", "timestamp":1700000000, "content":"cool"} ],
  "shards": [ [ /* receipts */ ] ]
}
```

## 8. Acceptance coverage

`run_acceptance` exercises, deterministically (fixed seeds):

* exhaustive windows `N ∈ {1,2,3,4,7,10,12}` under the 4-channel model with
  all injections, each under **both** `station` sharding (group by reporting
  station) and `hash` sharding (SHA-1 of `rid` across two sites);
* every window's evidence vs exhaustive path mass and every adjacent-pair
  probability vs the enumerator (all pairs queried through fresh file-backed
  metered endpoints by frame key);
* shard-to-shard and shard-to-canonical reconciliation identity and numeric
  answer equality;
* injected coverage: identical `(rid,content)` duplicates incl. cross-station
  copies; unparseable / NaN / empty / out-of-range timestamps; same-`rid`
  different-content conflicts; unregistered content; cross-channel same-frame
  readings and within-channel same-frame pairs (result `0`); intervals with
  multiple boundaries (wide pairs) and single-coordinate pairs;
* numeric probes: subnormal tail vs 70-digit Decimal (ULP distance reported),
  normal `N=24` vs 50-digit Decimal at `≤1e-9`; structurally empty interval
  support and an impossible-evidence window reported as distinct statuses both
  in-engine and through the archive endpoint;
* scaling sweep `N ∈ {8,32,128,512,2048,8192,32768}`: archive section
  linearity identities/bounds, sampled fresh-endpoint query byte maxima vs the
  work-order logarithmic cap, empirical log-slope between quadrupled sizes,
  and archive-vs-engine answer equality;
* a real fresh **subprocess** CLI `build` + `query` whose reported
  `bytes_delivered` is checked against the quota and whose answer matches the
  in-process engine.

The regression suite `tests/test_patrol.py` adds legacy-engine parity for a
single channel (`analyze` log mass and `boundaries.probabilities` at the
bracketed coordinate), conversion/reconciliation unit cases, archive
round-trip/budget tests, the Decimal/subnormal probes and an embedded quick
acceptance run.  All 15 tests pass under `python3 -m unittest discover -s
tests`.  The ten original `durationcompass.demo` workflows remain PASS.
