"""Versioned binary patrol archive and byte-metered query interface.

Hand-off contract
-----------------
The handoff receiver gets only the archive blob.  With a fixed model, maximum
segment length and channel count the archive is linear in the window frame
count ``N``.  The blob is a sequence of sections:

* ``BASE``   -- fixed-size magic, evidence scalar and the section map;
* ``MODEL``  -- full serialised model, channel registrations and the channel
  directory (for the handoff receiver / auditor; never fetched by a query);
* ``INDEX``  -- compact channel directory used by fresh query endpoints;
* ``REPORTS``-- reconciliation reports (duplicates / bad timestamps /
  conflicts / reconciled readings);
* ``FACTORS``-- fused per-frame joint log factors, ``8 * Q * N`` bytes;
* ``ANSWERS``-- one fixed-width record per adjacent channel reading pair.

Acceptance query contract
-------------------------
Every acceptance query is served by a brand-new :class:`QueryEndpoint` that
knows only the archive id and its query condition.  All bytes returned by the
archive interface are counted by the endpoint's :class:`ByteMeter`, including
every index probe.  A frame-key lookup reads ``BASE`` + ``INDEX``, then only an
8-byte key prefix per binary-search probe and finally one 32-byte record, so a
query delivers

    O(BASE + INDEX) + O(log R * 8) + RECORD_SIZE

bytes, i.e. at most logarithmic in the window length with a small constant that
is independent of ``N``.  A direct pair-ordinal lookup is constant after the
index read.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Sequence

from .engine import (
    STATUS_BELOW_REPRESENTABLE,
    STATUS_NO_BOUNDARY_MASS,
    STATUS_NO_WINDOW_EVIDENCE,
    STATUS_OK,
    STATUS_ZERO_INTERVAL,
    robust_exp,
)
from .fuse import Fusion
from .model import PatrolModel
from .receipts import Reconciliation

MAGIC = b"DCCPAT01"
FORMAT_VERSION = 2

# base fields: magic, version, flags, total_len, base_len,
# then five (offset, length) section pairs: model, index, reports, factors,
# answers; then n, q, k, dmax, pair_total, log_evidence, evidence_status.
BASE_STRUCT = struct.Struct("<8sBB" + "Q" * 12 + "IHHHI" + "dB")
BASE_SIZE = BASE_STRUCT.size
KEY_STRUCT = struct.Struct("<ii")
# lo_frame, hi_frame, ordinal, status code, subnormal flag, 2 pad bytes,
# probability, log numerator
RECORD_STRUCT = struct.Struct("<iiiBB2xdd")
RECORD_SIZE = RECORD_STRUCT.size
KEY_SIZE = KEY_STRUCT.size

# Compact index record per channel: cid is length-prefixed UTF-8 in the INDEX
# section; the fixed directory entry itself is encoded as:
INDEX_ENTRY_STRUCT = struct.Struct("<QIII")  # rel_offset, count, record_size, cid_len
INDEX_ENTRY_FIXED = INDEX_ENTRY_STRUCT.size

STATUS_CODES = {
    STATUS_OK: 0,
    STATUS_ZERO_INTERVAL: 1,
    STATUS_NO_WINDOW_EVIDENCE: 2,
    STATUS_NO_BOUNDARY_MASS: 3,
    STATUS_BELOW_REPRESENTABLE: 4,
}
CODE_STATUSES = {code: status for status, code in STATUS_CODES.items()}
ROUNDING_CODES = {"floor": 0, "nearest": 1, "ceil": 2, "exact": 3}
CODE_ROUNDINGS = {code: name for name, code in ROUNDING_CODES.items()}


class ArchiveFormatError(ValueError):
    pass


# --------------------------------------------------------------------------
# tiny binary writer / reader
# --------------------------------------------------------------------------

class Writer:
    __slots__ = ("buf",)

    def __init__(self) -> None:
        self.buf = bytearray()

    def u8(self, value: int) -> "Writer":
        self.buf += struct.pack("<B", int(value) & 0xFF)
        return self

    def u16(self, value: int) -> "Writer":
        self.buf += struct.pack("<H", int(value) & 0xFFFF)
        return self

    def u32(self, value: int) -> "Writer":
        self.buf += struct.pack("<I", int(value) & 0xFFFFFFFF)
        return self

    def u64(self, value: int) -> "Writer":
        self.buf += struct.pack("<Q", int(value) & 0xFFFFFFFFFFFFFFFF)
        return self

    def f64(self, value: float) -> "Writer":
        self.buf += struct.pack("<d", float(value))
        return self

    def text(self, value: str) -> "Writer":
        data = str(value).encode("utf-8")
        if len(data) > 0xFFFF:
            raise ArchiveFormatError("string too long for archive header")
        self.u16(len(data))
        self.buf += data
        return self

    def raw(self, data: bytes) -> "Writer":
        self.buf += data
        return self

    def bytes(self) -> bytes:
        return bytes(self.buf)


class Reader:
    __slots__ = ("data", "pos")

    def __init__(self, data: bytes, pos: int = 0) -> None:
        self.data = data
        self.pos = pos

    def take(self, size: int) -> bytes:
        if self.pos + size > len(self.data):
            raise ArchiveFormatError("archive section truncated")
        chunk = self.data[self.pos:self.pos + size]
        self.pos += size
        return chunk

    def u8(self) -> int:
        return struct.unpack("<B", self.take(1))[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.take(8))[0]

    def text(self) -> str:
        return self.take(self.u16()).decode("utf-8")


# --------------------------------------------------------------------------
# base map
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class BaseInfo:
    total_len: int
    base_len: int
    model_off: int
    model_len: int
    index_off: int
    index_len: int
    reports_off: int
    reports_len: int
    factors_off: int
    factors_len: int
    answers_off: int
    answers_len: int
    n: int
    q: int
    k: int
    dmax: int
    pair_total: int
    log_evidence: float | None
    evidence_status: int

    @property
    def evidence_supported(self) -> bool:
        return self.evidence_status == 0


def pack_base(*, total_len: int, sections: dict[str, tuple[int, int]],
              n: int, q: int, k: int, dmax: int, pair_total: int,
              log_evidence: float) -> bytes:
    return BASE_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        0,
        total_len,
        BASE_SIZE,
        sections["model"][0], sections["model"][1],
        sections["index"][0], sections["index"][1],
        sections["reports"][0], sections["reports"][1],
        sections["factors"][0], sections["factors"][1],
        sections["answers"][0], sections["answers"][1],
        n, q, k, dmax, pair_total,
        log_evidence if log_evidence != float("-inf") else -float("inf"),
        0 if log_evidence != float("-inf") else 1,
    )


def unpack_base(chunk: bytes) -> BaseInfo:
    if len(chunk) != BASE_SIZE:
        raise ArchiveFormatError("archive base header unreadable")
    f = BASE_STRUCT.unpack(chunk)
    if f[0] != MAGIC:
        raise ArchiveFormatError("not a duration-compass patrol archive")
    if f[1] != FORMAT_VERSION:
        raise ArchiveFormatError(f"unsupported archive version {f[1]}")
    return BaseInfo(
        total_len=f[3], base_len=f[4],
        model_off=f[5], model_len=f[6],
        index_off=f[7], index_len=f[8],
        reports_off=f[9], reports_len=f[10],
        factors_off=f[11], factors_len=f[12],
        answers_off=f[13], answers_len=f[14],
        n=f[15], q=f[16], k=f[17], dmax=f[18], pair_total=f[19],
        log_evidence=None if f[21] else f[20],
        evidence_status=f[21],
    )


# --------------------------------------------------------------------------
# bundle + model header codec
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ArchiveBundle:
    archive_id: str
    window_id: str
    model: PatrolModel
    reconciliation: Reconciliation
    fusion: Fusion
    answers: tuple[Any, ...]  # IntervalAnswer values keyed by (cid, ordinal)
    log_evidence: float = float("-inf")


@dataclass(frozen=True)
class DirectoryEntry:
    cid: str
    rel_offset: int
    count: int
    record_size: int

    def to_dict(self) -> dict:
        return {
            "channel": self.cid,
            "rel_offset": self.rel_offset,
            "count": self.count,
            "record_size": self.record_size,
        }


def _encode_model_header(bundle: ArchiveBundle,
                         directory: Sequence[DirectoryEntry]) -> bytes:
    model = bundle.model
    recon = bundle.reconciliation
    w = Writer()
    w.text(bundle.archive_id)
    w.text(bundle.window_id)
    w.text(model.name)
    w.u16(model.q)
    for state in model.states:
        w.text(state)
    for value in model.initial:
        w.f64(value)
    for row in model.transition:
        for value in row:
            w.f64(value)
    dmax = model.max_duration
    w.u16(dmax)
    for row in model.durations:
        w.u8(len(row))
        for d in range(dmax):
            w.f64(row[d] if d < len(row) else 0.0)
    w.u16(model.k)
    dir_by_cid = {entry.cid: entry for entry in directory}
    for channel in model.channels:
        w.text(channel.cid)
        w.u16(len(channel.alphabet))
        for symbol in channel.alphabet:
            w.text(symbol)
        for row in channel.emissions:
            for value in row:
                w.f64(value)
        conversion = channel.conversion
        from .frames import AffineFrame

        if isinstance(conversion, AffineFrame):
            w.u8(0)
            w.f64(float(conversion.origin))
            w.f64(float(conversion.step))
            w.u8(ROUNDING_CODES[conversion.rounding])
        else:
            w.u8(1)
            w.text(getattr(conversion, "name", "callable"))
        entry = dir_by_cid[channel.cid]
        w.u64(entry.rel_offset)
        w.u32(entry.count)
        w.u16(entry.record_size)
    w.u32(recon.raw_count)
    w.u32(recon.clean_count)
    w.u32(len(recon.duplicates))
    w.u32(len(recon.bad))
    w.u32(len(recon.conflicts))
    return w.bytes()


def read_header(data: bytes) -> dict[str, Any]:
    r = Reader(data)
    header: dict[str, Any] = {}
    header["archive_id"] = r.text()
    header["window_id"] = r.text()
    header["model_name"] = r.text()
    q = r.u16()
    header["states"] = tuple(r.text() for _ in range(q))
    header["initial"] = tuple(r.f64() for _ in range(q))
    header["transition"] = tuple(
        tuple(r.f64() for _ in range(q)) for _ in range(q)
    )
    dmax = r.u16()
    durations = []
    for _ in range(q):
        length = r.u8()
        row = [r.f64() for _ in range(dmax)]
        durations.append(tuple(row[:length]))
    header["durations"] = tuple(durations)
    k = r.u16()
    channels = []
    directory = []
    for _ in range(k):
        cid = r.text()
        alphabet_size = r.u16()
        alphabet = tuple(r.text() for _ in range(alphabet_size))
        emissions = tuple(
            tuple(r.f64() for _ in range(alphabet_size)) for _ in range(q)
        )
        kind = r.u8()
        if kind == 0:
            origin = r.f64()
            step = r.f64()
            rounding = CODE_ROUNDINGS[r.u8()]
            conversion = {"kind": "affine", "origin": origin, "step": step,
                          "rounding": rounding}
        else:
            name = r.text()
            conversion = {"kind": "callable", "name": name}
        rel_offset = r.u64()
        count = r.u32()
        record_size = r.u16()
        channels.append({
            "cid": cid, "alphabet": alphabet, "emissions": emissions,
            "conversion": conversion,
        })
        directory.append(DirectoryEntry(cid, rel_offset, count, record_size))
    header["channels"] = channels
    header["directory"] = tuple(directory)
    header["summary"] = {
        "raw_count": r.u32(),
        "clean_count": r.u32(),
        "duplicate_groups": r.u32(),
        "bad_count": r.u32(),
        "conflict_count": r.u32(),
    }
    if r.pos != len(data):
        raise ArchiveFormatError("header has trailing bytes")
    return header


def _encode_index(directory: Sequence[DirectoryEntry]) -> bytes:
    w = Writer()
    w.u16(len(directory))
    for entry in directory:
        cid_bytes = entry.cid.encode("utf-8")
        w.raw(INDEX_ENTRY_STRUCT.pack(
            entry.rel_offset, entry.count, entry.record_size, len(cid_bytes)
        ))
        w.raw(cid_bytes)
    return w.bytes()


def read_index(data: bytes) -> tuple[DirectoryEntry, ...]:
    r = Reader(data)
    count = r.u16()
    entries = []
    for _ in range(count):
        rel_offset, pair_count, record_size, cid_len = INDEX_ENTRY_STRUCT.unpack(
            r.take(INDEX_ENTRY_FIXED)
        )
        cid = r.take(cid_len).decode("utf-8")
        entries.append(DirectoryEntry(cid, rel_offset, pair_count, record_size))
    if r.pos != len(data):
        raise ArchiveFormatError("index section has trailing bytes")
    return tuple(entries)


def encode_record(answer: Any, ordinal: int) -> bytes:
    status_code = STATUS_CODES[answer.status]
    probability = answer.probability if answer.probability is not None else 0.0
    log_num = answer.log_numerator if answer.log_numerator is not None else float("-inf")
    return RECORD_STRUCT.pack(
        answer.lo_frame,
        answer.hi_frame,
        ordinal,
        status_code,
        1 if answer.subnormal else 0,
        probability,
        log_num,
    )


@dataclass(frozen=True)
class RecordView:
    lo_frame: int
    hi_frame: int
    ordinal: int
    status: str
    subnormal: bool
    probability: float
    log_numerator: float

    @classmethod
    def decode(cls, chunk: bytes) -> "RecordView":
        lo, hi, ordinal, code, sub, probability, log_num = (
            RECORD_STRUCT.unpack(chunk)
        )
        if code not in CODE_STATUSES:
            raise ArchiveFormatError(f"unknown answer status code {code}")
        return cls(
            lo_frame=lo,
            hi_frame=hi,
            ordinal=ordinal,
            status=CODE_STATUSES[code],
            subnormal=bool(sub),
            probability=probability,
            log_numerator=log_num,
        )


@dataclass(frozen=True)
class ArchiveAnswer:
    cid: str
    ordinal: int
    lo_frame: int
    hi_frame: int
    probability: float | None
    status: str
    subnormal: bool
    log_numerator: float | None

    @classmethod
    def from_record(cls, cid: str, ordinal: int, rec: RecordView) -> "ArchiveAnswer":
        if rec.status in (STATUS_NO_WINDOW_EVIDENCE, STATUS_NO_BOUNDARY_MASS):
            probability = None
        else:
            probability = rec.probability
        return cls(
            cid=cid,
            ordinal=ordinal,
            lo_frame=rec.lo_frame,
            hi_frame=rec.hi_frame,
            probability=probability,
            status=rec.status,
            subnormal=rec.subnormal,
            log_numerator=rec.log_numerator if rec.log_numerator != float("-inf") else None,
        )

    def to_dict(self) -> dict:
        return {
            "channel": self.cid,
            "pair_index": self.ordinal,
            "lo_frame": self.lo_frame,
            "hi_frame": self.hi_frame,
            "probability": self.probability,
            "status": self.status,
            "subnormal": self.subnormal,
        }


# --------------------------------------------------------------------------
# archive assembly
# --------------------------------------------------------------------------

def encode_archive(bundle: ArchiveBundle) -> bytes:
    fusion = bundle.fusion
    model = bundle.model
    n = bundle.reconciliation.frames
    answer_by_key = {a.key: a for a in bundle.answers}

    # Answers section and per-channel relative offsets.
    answers_writer = Writer()
    directory: list[DirectoryEntry] = []
    for channel in model.channels:
        cid = channel.cid
        pairs_c = fusion.pairs_by_channel.get(cid, ())
        rel_offset = len(answers_writer.buf)
        for pair in pairs_c:
            answer = answer_by_key[(cid, pair.ordinal)]
            answers_writer.raw(encode_record(answer, pair.ordinal))
        directory.append(
            DirectoryEntry(cid, rel_offset, len(pairs_c), RECORD_SIZE)
        )
    answers_bytes = answers_writer.bytes()

    model_bytes = _encode_model_header(bundle, directory)
    index_bytes = _encode_index(directory)
    reports_bytes = json.dumps(
        bundle.reconciliation.report(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")

    factors_writer = Writer()
    flat_factors = [
        fusion.log_factor[s][j]
        for s in range(model.q)
        for j in range(n)
    ]
    factors_writer.raw(struct.pack(f"<{len(flat_factors)}d", *flat_factors))
    factors_bytes = factors_writer.bytes()

    # Lay sections out contiguously after BASE.
    cursor = BASE_SIZE
    sections: dict[str, tuple[int, int]] = {}
    for name, payload in (
        ("model", model_bytes),
        ("index", index_bytes),
        ("reports", reports_bytes),
        ("factors", factors_bytes),
        ("answers", answers_bytes),
    ):
        sections[name] = (cursor, len(payload))
        cursor += len(payload)
    total_len = cursor

    base = pack_base(
        total_len=total_len,
        sections=sections,
        n=n,
        q=model.q,
        k=model.k,
        dmax=model.max_duration,
        pair_total=len(fusion.pairs),
        log_evidence=bundle.log_evidence,
    )
    return (
        base
        + model_bytes
        + index_bytes
        + reports_bytes
        + factors_bytes
        + answers_bytes
    )


@dataclass(frozen=True)
class Archive:
    archive_id: str
    window_id: str
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data)

    def write(self, path: str | os.PathLike[str]) -> str:
        path = os.fspath(path)
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(self.data)
        return path


def build_archive(
    archive_id: str,
    model: PatrolModel,
    reconciliation: Reconciliation,
    fusion: Fusion,
    answers: Sequence[Any],
    log_evidence: float,
) -> Archive:
    bundle = ArchiveBundle(
        archive_id=archive_id,
        window_id=reconciliation.window,
        model=model,
        reconciliation=reconciliation,
        fusion=fusion,
        answers=tuple(answers),
        log_evidence=log_evidence,
    )
    data = encode_archive(bundle)
    return Archive(archive_id=archive_id, window_id=reconciliation.window, data=data)


# --------------------------------------------------------------------------
# metered archive interface + fresh query endpoint
# --------------------------------------------------------------------------

@dataclass
class ByteMeter:
    bytes_delivered: int = 0
    read_calls: int = 0
    events: list[dict[str, int]] = field(default_factory=list)

    def record(self, offset: int, requested: int, delivered: int) -> None:
        self.bytes_delivered += delivered
        self.read_calls += 1
        self.events.append(
            {"offset": offset, "requested": requested, "delivered": delivered}
        )


class ArchiveInterface:
    """Server side of the archive interface: byte-range reads with metering."""

    def __init__(self, source: "bytes | str | os.PathLike[str]"):
        if isinstance(source, (str, os.PathLike)):
            self.path: str | None = os.fspath(source)
            self._fd: int | None = os.open(self.path, os.O_RDONLY)
            self.data: bytes | None = None
        elif isinstance(source, bytes):
            self.path = None
            self._fd = None
            self.data = source
        else:
            raise TypeError("archive source must be bytes or a path")

    @classmethod
    def from_archive(cls, archive: Archive) -> "ArchiveInterface":
        return cls(archive.data)

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "ArchiveInterface":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __len__(self) -> int:
        if self.data is not None:
            return len(self.data)
        return os.fstat(self._fd).st_size  # type: ignore[arg-type]

    def new_endpoint(self, archive_id: str | None = None) -> "QueryEndpoint":
        return QueryEndpoint(self, archive_id)

    def read_range(self, offset: int, size: int, meter: ByteMeter) -> bytes:
        if size < 0 or offset < 0:
            raise ValueError("invalid archive read range")
        if self.data is not None:
            chunk = self.data[offset:offset + size]
        else:
            chunk = os.pread(self._fd, size, offset)  # type: ignore[arg-type]
        meter.record(offset, size, len(chunk))
        return chunk


# Descriptive alias used by callers that think of the server side as a store.
ArchiveStore = ArchiveInterface


@dataclass(frozen=True)
class EvidenceView:
    archive_id: str
    window_id: str | None
    frames: int
    q: int
    k: int
    max_duration: int
    pair_total: int
    log_evidence: float | None
    supported: bool
    archive_total_len: int

    def to_dict(self) -> dict:
        return {
            "archive_id": self.archive_id,
            "window_id": self.window_id,
            "frames": self.frames,
            "states": self.q,
            "channels": self.k,
            "max_duration": self.max_duration,
            "pair_total": self.pair_total,
            "log_evidence": self.log_evidence,
            "evidence": robust_exp(self.log_evidence)
            if self.log_evidence is not None
            else None,
            "supported": self.supported,
            "archive_total_len": self.archive_total_len,
        }


class QueryEndpoint:
    """A fresh query client: constructed with only archive id + conditions."""

    def __init__(self, interface: ArchiveInterface, archive_id: str | None):
        self.interface = interface
        self.archive_id = archive_id or ""
        self.meter = ByteMeter()
        self._base: BaseInfo | None = None
        self._directory: dict[str, DirectoryEntry] | None = None

    # -- transport --------------------------------------------------------
    def _read(self, offset: int, size: int) -> bytes:
        return self.interface.read_range(offset, size, self.meter)

    def _base_info(self) -> BaseInfo:
        if self._base is None:
            self._base = unpack_base(self._read(0, BASE_SIZE))
        return self._base

    def _index_info(self) -> dict[str, DirectoryEntry]:
        if self._directory is None:
            base = self._base_info()
            chunk = self._read(base.index_off, base.index_len)
            self._directory = {entry.cid: entry for entry in read_index(chunk)}
        return self._directory

    @property
    def bytes_used(self) -> int:
        return self.meter.bytes_delivered

    @property
    def read_events(self) -> list[dict[str, int]]:
        return list(self.meter.events)

    # -- queries ---------------------------------------------------------
    def evidence(self) -> EvidenceView:
        base = self._base_info()
        return EvidenceView(
            archive_id=self.archive_id,
            window_id=None,
            frames=base.n,
            q=base.q,
            k=base.k,
            max_duration=base.dmax,
            pair_total=base.pair_total,
            log_evidence=base.log_evidence,
            supported=base.evidence_supported,
            archive_total_len=base.total_len,
        )

    def _entry(self, cid: str) -> DirectoryEntry:
        directory = self._index_info()
        try:
            return directory[cid]
        except KeyError as exc:
            raise KeyError(f"archive has no channel {cid!r}") from exc

    def _record_absolute_offset(self, entry: DirectoryEntry, ordinal: int) -> int:
        base = self._base_info()
        return base.answers_off + entry.rel_offset + ordinal * RECORD_SIZE

    def interval_by_ordinal(self, cid: str, ordinal: int) -> ArchiveAnswer:
        entry = self._entry(cid)
        if ordinal < 0 or ordinal >= entry.count:
            raise IndexError(f"pair ordinal {ordinal} out of range for {cid}")
        offset = self._record_absolute_offset(entry, ordinal)
        rec = RecordView.decode(self._read(offset, RECORD_SIZE))
        return ArchiveAnswer.from_record(cid, ordinal, rec)

    def interval_by_frames(self, cid: str, lo: int, hi: int) -> ArchiveAnswer:
        entry = self._entry(cid)
        base = self._base_info()
        base_offset = base.answers_off + entry.rel_offset
        count = entry.count
        left, right = 0, count
        while left < right:
            mid = (left + right) // 2
            key_chunk = self._read(base_offset + mid * RECORD_SIZE, KEY_SIZE)
            k_lo, k_hi = KEY_STRUCT.unpack(key_chunk)
            if (k_lo, k_hi) < (lo, hi):
                left = mid + 1
            else:
                right = mid
        if left >= count:
            raise KeyError(f"no adjacent pair {cid} frames ({lo},{hi}]")
        rec = RecordView.decode(
            self._read(base_offset + left * RECORD_SIZE, RECORD_SIZE)
        )
        if (rec.lo_frame, rec.hi_frame) != (lo, hi):
            raise KeyError(
                f"no adjacent pair {cid} frames ({lo},{hi}]; "
                f"nearest is ({rec.lo_frame},{rec.hi_frame})"
            )
        return ArchiveAnswer.from_record(cid, rec.ordinal, rec)

    def fetch_model_header(self) -> dict[str, Any]:
        """Fetch the full model header section (auditor path, metered)."""
        base = self._base_info()
        return read_header(self._read(base.model_off, base.model_len))

    def fetch_reports(self) -> dict[str, Any]:
        """Fetch the separately-reported reconciliation section (metered)."""
        base = self._base_info()
        chunk = self._read(base.reports_off, base.reports_len)
        return json.loads(chunk.decode("utf-8"))


def query_interval(
    interface: ArchiveInterface,
    archive_id: str,
    cid: str,
    lo: int,
    hi: int,
    *,
    by: str = "frames",
    ordinal: int | None = None,
) -> tuple[ArchiveAnswer, int, QueryEndpoint]:
    """Convenience: one fresh endpoint, one query, return answer + byte count."""
    endpoint = interface.new_endpoint(archive_id)
    if by == "frames":
        answer = endpoint.interval_by_frames(cid, lo, hi)
    elif by == "ordinal":
        if ordinal is None:
            raise ValueError("ordinal required for by='ordinal'")
        answer = endpoint.interval_by_ordinal(cid, ordinal)
    else:
        raise ValueError(f"unknown lookup {by!r}")
    return answer, endpoint.bytes_used, endpoint
