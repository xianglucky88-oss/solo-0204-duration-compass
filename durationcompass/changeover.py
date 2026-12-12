"""Deliver per-window changeover and segment-boundary posteriors from receipts."""

import json
from dataclasses import dataclass
from math import fsum, isfinite, log

from .logmath import ZERO, total
from .revision import Binding, messages, positive

CONFLICT = "conflict"
INCOMPLETE = "incomplete"
UNSUPPORTED = "unsupported"
READY = "ready"


def _frame(value, length):
    if type(value) is not int or not 0 <= value <= length:
        raise ValueError("candidate frames must be integers inside the window")
    return value


def _version(value):
    if not isinstance(value, str) or not value:
        raise ValueError("versions must be nonempty strings")
    return value


@dataclass(frozen=True)
class Candidate:
    """One registered frame boundary where the new reading rule may begin."""

    frame: int
    version: str

    def __post_init__(self):
        _version(self.version)


@dataclass(frozen=True)
class Window:
    """A handoff-frozen window and its registered changeover candidates."""

    name: str
    binding: Binding
    candidates: tuple

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("windows need a nonempty name")
        if not isinstance(self.binding, Binding):
            raise TypeError("window needs a bound revision")
        rows = tuple(self.candidates)
        if not rows:
            raise ValueError("a window needs at least one registered candidate")
        frames, versions = set(), set()
        for candidate in rows:
            if not isinstance(candidate, Candidate):
                raise TypeError("window candidates must be Candidate values")
            _frame(candidate.frame, self.binding.length)
            if candidate.frame in frames:
                raise ValueError("at most one candidate may sit on a frame boundary")
            if candidate.version in versions:
                raise ValueError("candidate versions must be unique within a window")
            frames.add(candidate.frame)
            versions.add(candidate.version)
        object.__setattr__(self, "candidates", rows)

    @property
    def length(self):
        return self.binding.length

    @property
    def frames(self):
        return tuple(candidate.frame for candidate in self.candidates)

    def registered(self):
        return {candidate.version: candidate.frame for candidate in self.candidates}


@dataclass(frozen=True)
class Receipt:
    """A positive weight or a clear exclusion for one registered version."""

    version: str
    weight: float | None = None
    correction_of: str | None = None

    def __post_init__(self):
        _version(self.version)
        weight = self.weight
        if weight is not None and (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not isfinite(weight)
            or weight < 0
        ):
            raise ValueError("a receipt weight must be a finite nonnegative number")
        if weight == 0:
            weight = None
        if self.correction_of is not None:
            _version(self.correction_of)
            if self.correction_of == self.version:
                raise ValueError("a correction cannot supersede its own version")
        object.__setattr__(self, "weight", None if weight is None else float(weight))

    @property
    def approved(self):
        return self.weight is not None

    def content(self):
        return (self.weight, self.correction_of)


@dataclass(frozen=True)
class Preparation:
    """Receipt-independent evidence and per-candidate quantities for one window."""

    window: Window
    evidence: tuple
    boundaries: tuple
    crossing: tuple

    @property
    def length(self):
        return self.window.length

    @property
    def frames(self):
        return self.window.frames

    def supported(self, frame):
        return self.evidence[self.frames.index(frame)] != ZERO

    def byte_size(self):
        return 24 * len(self.frames) + 8 * 2 * (self.length + 1)


@dataclass(frozen=True)
class Outcome:
    """One window's ledger status and, when ready, both normalized posteriors."""

    window: str
    status: str
    moments: tuple = ()
    boundaries: tuple = ()
    joint: tuple = ()
    crossing: float | None = None
    coincidence: float | None = None
    notes: tuple = ()

    @property
    def ready(self):
        return self.status == READY

    def archive(self):
        return {
            "window": self.window,
            "status": self.status,
            "moments": [list(row) for row in self.moments],
            "boundaries": list(self.boundaries),
            "joint": [list(row) for row in self.joint],
            "crossing": self.crossing,
            "coincidence": self.coincidence,
        }

    def byte_size(self):
        return len(json.dumps(self.archive(), separators=(",", ":")).encode("utf-8"))


def prepare(window):
    """Freeze one window's evidence before any receipts arrive."""
    if not isinstance(window, Window):
        raise TypeError("prepare needs a Window")
    evidence, boundaries, crossing = [], [], []
    for frame in window.frames:
        report = messages(window.binding, frame)
        evidence.append(report.log_mass)
        if report.log_mass == ZERO:
            boundaries.append(None)
            crossing.append(ZERO)
            continue
        boundaries.append(report.log_boundaries())
        crossing.append(report.log_crossing())
    return Preparation(window, tuple(evidence), tuple(boundaries), tuple(crossing))


def resolve(window, receipts):
    """Resolve receipt chains to the active receipt of every registered frame."""
    registered = window.registered()
    unique, issues = {}, []
    for receipt in receipts:
        if not isinstance(receipt, Receipt):
            raise TypeError("receipts must be Receipt values")
        seen = unique.get(receipt.version)
        if seen is None:
            unique[receipt.version] = receipt
        elif seen.content() != receipt.content():
            issues.append(f"version {receipt.version!r} resent with conflicting content")
    if issues:
        return {}, tuple(issues)

    children = {}
    for receipt in unique.values():
        target = receipt.correction_of
        if target is None:
            continue
        if target not in registered and target not in unique:
            issues.append(f"version {receipt.version!r} corrects unknown {target!r}")
        else:
            children.setdefault(target, []).append(receipt.version)
    if issues:
        return {}, tuple(issues)

    frame_of = {}

    def locate(version, trail):
        if version in frame_of:
            return frame_of[version]
        if version in trail:
            issues.append(f"correction chain through {version!r} loops")
            return None
        if version in registered:
            result = registered[version]
            receipt = unique.get(version)
            if receipt is not None and receipt.correction_of is not None:
                parent = locate(receipt.correction_of, trail | {version})
                if parent is not None and parent != result:
                    issues.append(f"version {version!r} corrects across window frames")
                    return None
            frame_of[version] = result
            return result
        receipt = unique.get(version)
        if receipt is None or receipt.correction_of is None:
            issues.append(f"version {version!r} names no registered candidate")
            return None
        result = locate(receipt.correction_of, trail | {version})
        if result is not None:
            frame_of[version] = result
        return result

    for version in unique:
        locate(version, frozenset())
    if issues:
        return {}, tuple(dict.fromkeys(issues))

    tips = {frame: [] for frame in window.frames}
    for version, receipt in unique.items():
        if children.get(version):
            continue
        frame = frame_of.get(version)
        if frame is not None:
            tips[frame].append(receipt)
    active = {}
    for frame, rows in tips.items():
        if len(rows) > 1:
            issues.append(f"frame {frame} carries competing receipt chains")
        elif rows:
            active[frame] = rows[0]
    if issues:
        return {}, tuple(dict.fromkeys(issues))
    return active, ()


def deliver(preparation, receipts):
    """Combine frozen evidence with receipts and publish both posteriors."""
    if not isinstance(preparation, Preparation):
        raise TypeError("deliver needs a Preparation")
    window = preparation.window
    active, issues = resolve(window, receipts)
    if issues:
        return Outcome(window.name, CONFLICT, notes=issues)
    missing = tuple(frame for frame in window.frames if frame not in active)
    if missing:
        return Outcome(
            window.name,
            INCOMPLETE,
            notes=tuple(f"frame {frame} awaits a receipt" for frame in missing),
        )

    supported = [
        (index, frame, active[frame].weight)
        for index, frame in enumerate(window.frames)
        if active[frame].approved and preparation.evidence[index] != ZERO
    ]
    if not supported:
        return Outcome(window.name, UNSUPPORTED)

    norm = total(log(weight) + preparation.evidence[index] for index, _, weight in supported)
    log_share = {
        frame: log(weight) + preparation.evidence[index] - norm
        for index, frame, weight in supported
    }

    moments = tuple((frame, positive(log_share.get(frame, ZERO))) for frame in window.frames)
    boundaries = [1.0]
    for position in range(1, window.length):
        terms = [
            log_share[frame] + preparation.boundaries[index][position]
            for index, frame, _ in supported
            if preparation.boundaries[index] is not None
        ]
        boundaries.append(min(1.0, positive(total(terms))))
    boundaries.append(1.0)

    joint, coincident = [], []
    for index, frame in enumerate(window.frames):
        if frame in log_share and 0 < frame < window.length:
            value = log_share[frame] + preparation.boundaries[index][frame]
            joint.append((frame, positive(value)))
            coincident.append(value)
        else:
            joint.append((frame, positive(log_share.get(frame, ZERO))))
    crossing = positive(
        total(
            log_share[frame] + preparation.crossing[index]
            for index, frame, _ in supported
        )
    )
    return Outcome(
        window.name,
        READY,
        moments=moments,
        boundaries=tuple(boundaries),
        joint=tuple(joint),
        crossing=crossing,
        coincidence=min(1.0, positive(total(coincident))),
    )


def correct(preparation, earlier, corrections):
    """Apply a correction batch on top of the receipts already on file."""
    return deliver(preparation, tuple(earlier) + tuple(corrections))


def batch(preparations, grouped):
    """Deliver many windows, taking each window's receipts from a mapping."""
    rows = tuple(preparations)
    if not rows:
        raise ValueError("a batch needs at least one window")
    names = [row.window.name for row in rows]
    if len(set(names)) != len(names):
        raise ValueError("window names must be unique within a batch")
    unknown = set(grouped) - set(names)
    if unknown:
        raise ValueError(f"receipts for unknown windows {sorted(unknown)!r}")
    return tuple(deliver(row, grouped.get(row.window.name, ())) for row in rows)


def archive_bytes(outcomes):
    """Total archive bytes for a batch, used for the linear byte allowance."""
    return fsum(outcome.byte_size() for outcome in outcomes)
