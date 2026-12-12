"""Deterministic inspection-batch generator for acceptance scenarios.

Generates one complete device window under a :class:`PatrolModel`:

* an exact-length truth segmentation (used only for optional alignment);
* per-channel, per-frame readings sampled from the registered conditional
  tables, with stochastic missing frames (missing still occupies a frame);
* the edge cases the acceptance must cover: identical identity+content
  duplicate receipts (including cross-station copies), bad timestamps,
  same-identity content conflicts, unknown content, and same-frame multiple
  readings of one channel;
* two independent site-sharding partitions of the same batch:
  ``station`` (group by reporting station) and ``hash`` (deterministic
  receipt-id hash across two sites).
"""

from dataclasses import dataclass, field
from hashlib import sha1
from random import Random
from typing import Any, Sequence

from .frames import AffineFrame
from .model import PatrolModel, canonical_model
from .receipts import Receipt


@dataclass(frozen=True)
class TruthSegment:
    start: int
    end: int
    state: int


@dataclass
class GeneratedWindow:
    window_id: str
    model: PatrolModel
    n: int
    seed: int
    truth: tuple[TruthSegment, ...]
    frame_state: tuple[int, ...]
    receipts: tuple[Receipt, ...]
    stations: tuple[str, ...]
    injection_counts: dict[str, int] = field(default_factory=dict)

    def shards_by_station(self) -> tuple[tuple[Receipt, ...], ...]:
        groups: dict[str, list[Receipt]] = {s: [] for s in self.stations}
        for receipt in self.receipts:
            groups.setdefault(receipt.station, []).append(receipt)
        return tuple(tuple(groups[s]) for s in self.stations if groups[s])

    def shards_by_hash(self, sites: Sequence[str] = ("site-alpha", "site-beta")
                       ) -> tuple[tuple[Receipt, ...], ...]:
        buckets: dict[str, list[Receipt]] = {site: [] for site in sites}
        for receipt in self.receipts:
            bucket = sites[sha1(receipt.rid.encode("utf-8")).digest()[0] % len(sites)]
            buckets[bucket].append(receipt)
        return tuple(tuple(buckets[s]) for s in sites)


def _categorical(row: Sequence[float], rng: Random) -> int:
    target = rng.random()
    cumulative = 0.0
    for i, probability in enumerate(row):
        cumulative += probability
        if target <= cumulative:
            return i
    return len(row) - 1


def raw_timestamp(channel_conversion: Any, frame: int) -> Any:
    """Inverse of an affine registration for generated integer frames."""
    if isinstance(channel_conversion, AffineFrame):
        origin = channel_conversion.origin
        step = channel_conversion.step
        value = origin + step * frame
        if value.denominator == 1:
            return int(value)
        return float(value)
    raise TypeError("scenario generator only supports affine conversions")


def generate_window(
    window_id: str,
    n: int,
    seed: int,
    model: PatrolModel | None = None,
    *,
    observe_probability: float = 0.78,
    stations: Sequence[str] = ("station-north", "station-south", "station-east"),
    inject: bool = True,
    injection_scale: int = 1,
) -> GeneratedWindow:
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    model = model or canonical_model()
    rng = Random(seed)
    stations = tuple(stations)

    # ---- exact-length truth segmentation ---------------------------------
    state = _categorical(model.initial, rng)
    truth: list[TruthSegment] = []
    frame_state: list[int] = []
    pos = 0
    while pos < n:
        remaining = n - pos
        row = model.durations[state]
        if remaining <= len(row):
            length = remaining
        else:
            length = 1 + _categorical(row, rng)
        end = pos + length
        truth.append(TruthSegment(pos, end, state))
        frame_state.extend([state] * length)
        pos = end
        if pos < n:
            state = _categorical(model.transition[state], rng)
    assert len(frame_state) == n

    receipts: list[Receipt] = []
    present: dict[tuple[str, int], str] = {}  # (cid, frame) -> first rid
    seq = 0

    def add_receipt(rid: str, cid: str, station: str, timestamp: Any,
                    content: Any) -> None:
        receipts.append(
            Receipt(rid=rid, window=window_id, channel=cid, station=station,
                    timestamp=timestamp, content=content)
        )

    # ---- clean per-channel readings with stochastic missing frames -------
    for channel in model.channels:
        for frame in range(n):
            if rng.random() > observe_probability:
                continue  # missing measurement; the frame still counts
            state_here = frame_state[frame]
            symbol_index = _categorical(channel.emissions[state_here], rng)
            content = channel.alphabet[symbol_index]
            rid = f"R-{window_id}-{channel.cid}-f{frame:05d}-{seq:04d}"
            seq += 1
            station = stations[rng.randrange(len(stations))]
            add_receipt(
                rid, channel.cid, station,
                raw_timestamp(channel.conversion, frame), content,
            )
            present[(channel.cid, frame)] = rid

    counts = {"duplicates": 0, "same_frame": 0, "bad_timestamp": 0,
              "identity_conflicts": 0, "unknown_content": 0}

    if inject:
        scale = max(1, int(injection_scale))
        clean_receipts = list(receipts)

        # --- identical identity+content duplicate deliveries ----------------
        dup_targets = rng.sample(
            clean_receipts, min(len(clean_receipts), 4 * scale)
        ) if clean_receipts else []
        for original in dup_targets:
            copies = 1 + (1 if rng.random() < 0.5 else 0)
            for _ in range(copies):
                other_stations = [s for s in stations if s != original.station] or list(stations)
                add_receipt(
                    original.rid, original.channel,
                    rng.choice(other_stations),
                    original.timestamp, original.content,
                )
                counts["duplicates"] += 1

        # --- same-frame extra valid readings within one channel -------------
        same_frame_targets = min(3 * scale, max(1, len(present)))
        for _ in range(same_frame_targets):
            cid, frame = rng.choice(tuple(present.keys()))
            channel = model.channel(cid)
            state_here = frame_state[frame]
            symbol_index = _categorical(channel.emissions[state_here], rng)
            rid = f"R-{window_id}-{cid}-same-{seq:04d}"
            seq += 1
            add_receipt(
                rid, cid, stations[rng.randrange(len(stations))],
                raw_timestamp(channel.conversion, frame),
                channel.alphabet[symbol_index],
            )
            counts["same_frame"] += 1

        # --- bad timestamps (unparseable / non-finite / out of range) -------
        bad_specs: tuple[Any, ...] = (
            "not-a-timestamp",
            float("nan"),
            "170000000000000000",
            "",
        )
        for k in range(4 * scale):
            channel = model.channels[k % model.k]
            content = channel.alphabet[rng.randrange(len(channel.alphabet))]
            bad_ts = bad_specs[k % len(bad_specs)]
            add_receipt(
                f"BAD-{window_id}-{k:03d}", channel.cid,
                stations[k % len(stations)], bad_ts, content,
            )
            counts["bad_timestamp"] += 1

        # --- same identity, different content: identity conflict ------------
        for k in range(2 * scale):
            channel = model.channels[k % model.k]
            frame = rng.randrange(n)
            ts = raw_timestamp(channel.conversion, frame)
            c1, c2 = channel.alphabet[0], channel.alphabet[-1]
            rid = f"CONF-{window_id}-{k:03d}"
            add_receipt(rid, channel.cid, stations[0], ts, c1)
            add_receipt(rid, channel.cid, stations[1 % len(stations)], ts, c2)
            counts["identity_conflicts"] += 1

        # --- registered channel but unregistered content --------------------
        channel = model.channels[0]
        add_receipt(
            f"BADCONTENT-{window_id}", channel.cid, stations[0],
            raw_timestamp(channel.conversion, 0), "??unregistered??",
        )
        counts["unknown_content"] += 1

    return GeneratedWindow(
        window_id=window_id,
        model=model,
        n=n,
        seed=seed,
        truth=tuple(truth),
        frame_state=tuple(frame_state),
        receipts=tuple(receipts),
        stations=stations,
        injection_counts=counts,
    )
