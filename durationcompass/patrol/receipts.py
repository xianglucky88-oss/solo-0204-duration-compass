"""Ingest station-sharded receipts and reconcile them into clean readings.

The inference party never sees the raw full record set as one stream: receipts
arrive in site shards.  Reconciliation is therefore global and order independent
once all shards of a window are concatenated:

* a receipt carries its platform identity ``rid``, its window, its registered
  channel, the reporting station/shard, the raw timestamp and the content;
* a bad timestamp (or an unregistered channel / unknown content) is reported
  separately and never enters evidence;
* receipts with the same ``(rid, content)`` are duplicate deliveries and count
  exactly once (cross-station duplicates are collapsed);
* one ``rid`` carrying more than one distinct content is an identity conflict,
  reported separately; every receipt of that identity is withheld from the
  evidence.

The output :class:`Reconciliation` is identical for every partition of the same
batch into station shards.
"""

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .frames import BadTimestamp
from .model import PatrolModel


@dataclass(frozen=True)
class Receipt:
    rid: str
    window: str
    channel: str
    station: str
    timestamp: Any
    content: Any

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Receipt":
        return cls(
            rid=str(data["rid"]),
            window=str(data.get("window", data.get("window_id", ""))),
            channel=str(data["channel"]),
            station=str(data.get("station", data.get("site", ""))),
            timestamp=data["timestamp"],
            content=data["content"],
        )

    def to_dict(self) -> dict:
        timestamp = self.timestamp
        if isinstance(timestamp, float) and not (
            timestamp == timestamp and timestamp not in (float("inf"), float("-inf"))
        ):
            timestamp = repr(timestamp)  # "nan" / "inf" survive strict JSON
        return {
            "rid": self.rid,
            "window": self.window,
            "channel": self.channel,
            "station": self.station,
            "timestamp": timestamp,
            "content": self.content,
        }


@dataclass(frozen=True)
class Reading:
    """A reconciled, valid reading attached to a common integer frame."""

    rid: str
    window: str
    channel: str
    station: str
    frame: int
    content: str

    def to_dict(self) -> dict:
        return {
            "rid": self.rid,
            "window": self.window,
            "channel": self.channel,
            "station": self.station,
            "frame": self.frame,
            "content": self.content,
        }


@dataclass(frozen=True)
class BadRecord:
    receipt: Receipt
    reason: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "receipt": self.receipt.to_dict(),
            "reason": self.reason,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DuplicateRecord:
    rid: str
    content: Any
    canonical_station: str
    duplicate_stations: tuple[str, ...]
    occurrences: int

    def to_dict(self) -> dict:
        return {
            "rid": self.rid,
            "content": self.content,
            "canonical_station": self.canonical_station,
            "duplicate_stations": list(self.duplicate_stations),
            "occurrences": self.occurrences,
        }


@dataclass(frozen=True)
class ConflictRecord:
    rid: str
    contents: tuple[Any, ...]
    stations: tuple[str, ...]
    receipts: tuple[Receipt, ...]

    def to_dict(self) -> dict:
        return {
            "rid": self.rid,
            "contents": list(self.contents),
            "stations": list(self.stations),
            "receipts": [r.to_dict() for r in self.receipts],
        }


@dataclass
class Reconciliation:
    window: str
    frames: int
    raw_count: int
    clean: tuple[Reading, ...]
    by_channel: dict[str, tuple[Reading, ...]]
    duplicates: tuple[DuplicateRecord, ...]
    bad: tuple[BadRecord, ...]
    conflicts: tuple[ConflictRecord, ...]
    channel_order: tuple[str, ...] = field(default_factory=tuple)

    @property
    def clean_count(self) -> int:
        return len(self.clean)

    def report(self) -> dict:
        return {
            "window": self.window,
            "frames": self.frames,
            "raw_count": self.raw_count,
            "clean_count": self.clean_count,
            "duplicate_count": sum(d.occurrences - 1 for d in self.duplicates),
            "duplicate_groups": len(self.duplicates),
            "bad_count": len(self.bad),
            "conflict_count": len(self.conflicts),
            "channels": {
                cid: len(readings) for cid, readings in self.by_channel.items()
            },
            "duplicates": [d.to_dict() for d in self.duplicates],
            "bad_timestamps": [b.to_dict() for b in self.bad],
            "identity_conflicts": [c.to_dict() for c in self.conflicts],
            "clean": [r.to_dict() for r in self.clean],
        }


def _canonical_sort_key(receipt: Receipt) -> tuple:
    # Order-independent processing key; timestamp is rendered canonically so
    # numeric and string registrations do not perturb reconciliation.
    ts = receipt.timestamp
    ts_key = repr(ts) if not isinstance(ts, (int, float)) else (type(ts).__name__, ts)
    return (
        receipt.window,
        receipt.channel,
        str(receipt.rid),
        str(receipt.content),
        str(receipt.station),
        str(ts_key),
    )


def reconcile(
    receipts: Iterable[Receipt | Mapping[str, Any]],
    model: PatrolModel,
    window: str,
    frames: int,
) -> Reconciliation:
    """Reconcile one window's receipts from any collection of site shards.

    ``receipts`` may be a flat concatenation of all shard payloads or an
    iterable of shard iterables (each shard is flattened).
    """
    if not isinstance(frames, int) or frames <= 0:
        raise ValueError("window frame count must be a positive integer")

    flat: list[Receipt] = []
    for item in receipts:
        if isinstance(item, Receipt):
            flat.append(item)
        elif isinstance(item, Mapping):
            # A shard is a mapping with a "receipts" list; a single receipt is
            # itself a mapping with a "rid" key.
            if "rid" in item:
                flat.append(Receipt.from_dict(item))
            else:
                for raw in item.get("receipts", ()):  # type: ignore[union-attr]
                    flat.append(
                        raw if isinstance(raw, Receipt) else Receipt.from_dict(raw)
                    )
        else:
            # Iterable of receipts / shards.
            for raw in item:
                if isinstance(raw, Receipt):
                    flat.append(raw)
                elif isinstance(raw, Mapping) and "rid" in raw:
                    flat.append(Receipt.from_dict(raw))
                else:
                    # Nested shard.
                    for inner in raw:
                        flat.append(
                            inner if isinstance(inner, Receipt)
                            else Receipt.from_dict(inner)
                        )

    ordered = sorted(flat, key=_canonical_sort_key)
    channel_order = tuple(c.cid for c in model.channels)
    channel_index = {cid: i for i, cid in enumerate(channel_order)}

    bad: list[BadRecord] = []
    # rid -> list of (receipt, frame_or_None, content_index_or_None)
    by_rid: dict[str, list[tuple[Receipt, int | None, str | None]]] = {}

    for receipt in ordered:
        if receipt.window and window and receipt.window != window:
            bad.append(
                BadRecord(receipt, "window_mismatch",
                          f"receipt window {receipt.window!r} != {window!r}")
            )
            continue
        channel = None
        try:
            channel = model.channel(receipt.channel)
        except KeyError:
            bad.append(BadRecord(receipt, "unknown_channel", receipt.channel))
            continue
        try:
            frame = channel.conversion.to_frame(receipt.timestamp)
        except BadTimestamp as exc:
            bad.append(BadRecord(receipt, "bad_timestamp", exc.reason))
            continue
        if not isinstance(frame, int) or isinstance(frame, bool):
            bad.append(BadRecord(receipt, "bad_timestamp", "non_integer_frame"))
            continue
        if frame < 0 or frame >= frames:
            bad.append(
                BadRecord(
                    receipt,
                    "frame_out_of_range",
                    f"converted frame {frame} outside [0,{frames - 1}]",
                )
            )
            continue
        if receipt.content not in channel.alphabet_index:
            bad.append(
                BadRecord(
                    receipt,
                    "unknown_content",
                    f"content {receipt.content!r} not registered for "
                    f"channel {receipt.channel!r}",
                )
            )
            continue
        by_rid.setdefault(receipt.rid, []).append((receipt, frame, receipt.content))

    conflicts: list[ConflictRecord] = []
    # (rid, content) -> canonical Reading + aggregate duplicate info
    canonical: dict[tuple[str, Any], Reading] = {}
    dup_info: dict[tuple[str, Any], list[Receipt]] = {}

    for rid, entries in by_rid.items():
        contents = tuple(dict.fromkeys(content for _, _, content in entries))
        receipt_tuple = tuple(r for r, _, _ in entries)
        stations = tuple(dict.fromkeys(r.station for r in receipt_tuple))
        if len(contents) > 1:
            conflicts.append(
                ConflictRecord(rid=rid, contents=contents,
                               stations=stations, receipts=receipt_tuple)
            )
            continue
        content = contents[0]
        # Deterministic canonical copy: smallest processed order (the sorted
        # list above is the processing order), i.e. entries[0].
        canonical_receipt, frame, _ = entries[0]
        key = (rid, content)
        reading = Reading(
            rid=rid,
            window=window,
            channel=canonical_receipt.channel,
            station=canonical_receipt.station,
            frame=frame,
            content=content,
        )
        canonical[key] = reading
        dup_info[key] = [r for r, _, _ in entries[1:]]

    duplicates: list[DuplicateRecord] = []
    clean: list[Reading] = list(canonical.values())
    for key, extras in dup_info.items():
        if not extras:
            continue
        reading = canonical[key]
        duplicate_stations = tuple(dict.fromkeys(r.station for r in extras))
        duplicates.append(
            DuplicateRecord(
                rid=key[0],
                content=key[1],
                canonical_station=reading.station,
                duplicate_stations=duplicate_stations,
                occurrences=len(extras) + 1,
            )
        )

    def reading_sort_key(reading: Reading) -> tuple:
        return (
            channel_index.get(reading.channel, len(channel_order)),
            reading.frame,
            reading.rid,
            reading.content,
            reading.station,
        )

    clean.sort(key=reading_sort_key)
    by_channel: dict[str, list[Reading]] = {cid: [] for cid in channel_order}
    for reading in clean:
        by_channel.setdefault(reading.channel, []).append(reading)
    by_channel = {
        cid: tuple(sorted(rs, key=lambda r: (r.frame, r.rid, r.station)))
        for cid, rs in by_channel.items()
    }

    return Reconciliation(
        window=window,
        frames=frames,
        raw_count=len(flat),
        clean=tuple(clean),
        by_channel=by_channel,
        duplicates=tuple(sorted(duplicates, key=lambda d: d.rid)),
        bad=tuple(bad),
        conflicts=tuple(sorted(conflicts, key=lambda c: c.rid)),
        channel_order=channel_order,
    )
