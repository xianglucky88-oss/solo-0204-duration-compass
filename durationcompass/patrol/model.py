"""Multi-channel explicit-duration segmentation model for patrol windows.

The hidden state model is the same explicit-duration semi-Markov model used by
``durationcompass.model.Model``:

* a window of ``N`` common integer frames is exactly covered by complete
  segments;
* a segment has one state and a length drawn from that state's duration law
  over lengths ``1..D_max``;
* adjacent segments have different states (the transition diagonal is zero);
* each registered channel (路) has its own reading alphabet and its own
  conditional emission table ``P(reading | state)``.

At a common frame, independent readings from different channels (and several
distinct receipts of one channel at the same frame) combine by multiplying
their conditional probabilities.  Frames without any valid reading are
marginalised (factor one) but still consume one actual frame of the window.
"""

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..weights import normalized
from .frames import AffineFrame, as_converter

ZERO = float("-inf")


def _labels(items: Sequence[str], what: str) -> tuple[str, ...]:
    items = tuple(items)
    if (
        not items
        or any(not isinstance(item, str) or not item for item in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError(f"{what} labels must be nonempty and unique strings")
    return items


@dataclass(frozen=True)
class ChannelSpec:
    """Registration of one collection channel.

    ``emissions`` is a ``Q x A_c`` row-major table where row ``s`` gives
    ``P(content | state=s)`` over ``alphabet``.  ``conversion`` maps raw
    timestamps of this channel's stations to common integer frames.
    """

    cid: str
    alphabet: tuple[str, ...]
    emissions: tuple[tuple[float, ...], ...]
    conversion: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self):
        if not isinstance(self.cid, str) or not self.cid:
            raise ValueError("channel id must be a nonempty string")
        alphabet = _labels(self.alphabet, f"channel {self.cid!r} alphabet")
        object.__setattr__(self, "alphabet", alphabet)
        rows = tuple(normalized(row) for row in self.emissions)
        if len(rows) != len(self.emissions) or any(
            len(row) != len(alphabet) for row in rows
        ):
            raise ValueError(
                f"channel {self.cid!r} emissions must be Q x {len(alphabet)}"
            )
        object.__setattr__(self, "emissions", rows)
        object.__setattr__(self, "conversion", as_converter(self.conversion))

    @property
    def alphabet_index(self) -> dict[str, int]:
        return {symbol: i for i, symbol in enumerate(self.alphabet)}

    def emission_log_rows(self) -> tuple[tuple[float, ...], ...]:
        from ..logmath import logarithms

        return tuple(logarithms(row) for row in self.emissions)

    def to_dict(self) -> dict:
        conv = self.conversion
        if isinstance(conv, AffineFrame):
            conversion = conv.to_dict()
        else:
            conversion = {"kind": "callable", "name": getattr(conv, "name", "callable")}
        return {
            "cid": self.cid,
            "alphabet": list(self.alphabet),
            "emissions": [list(row) for row in self.emissions],
            "conversion": conversion,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ChannelSpec":
        return cls(
            cid=data["cid"],
            alphabet=tuple(data["alphabet"]),
            emissions=tuple(tuple(row) for row in data["emissions"]),
            conversion=data.get("conversion", {"kind": "affine"}),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class PatrolModel:
    """Shared state/duration/transition model plus registered channels."""

    states: tuple[str, ...]
    initial: tuple[float, ...]
    transition: tuple[tuple[float, ...], ...]
    durations: tuple[tuple[float, ...], ...]
    channels: tuple[ChannelSpec, ...]
    name: str = "patrol-model"

    def __post_init__(self):
        states = _labels(self.states, "state")
        object.__setattr__(self, "states", states)
        q = len(states)
        if q < 2:
            raise ValueError("patrol model needs at least two states")
        object.__setattr__(self, "initial", normalized(self.initial))
        trans = tuple(normalized(row) for row in self.transition)
        if len(trans) != q or any(len(row) != q for row in trans):
            raise ValueError("transition must be a Q x Q matrix")
        if any(row[i] != 0.0 for i, row in enumerate(trans)):
            raise ValueError("adjacent segments must have different states")
        object.__setattr__(self, "transition", trans)
        durations = tuple(normalized(row) for row in self.durations)
        if len(durations) != q or any(not row for row in durations):
            raise ValueError("each state needs a nonempty duration law")
        object.__setattr__(self, "durations", durations)
        channels = tuple(self.channels)
        if not channels:
            raise ValueError("at least one channel must be registered")
        cids = [c.cid for c in channels]
        if len(set(cids)) != len(cids):
            raise ValueError("channel ids must be unique")
        for channel in channels:
            if len(channel.emissions) != q:
                raise ValueError(
                    f"channel {channel.cid!r} has {len(channel.emissions)} "
                    f"emission rows but model has {q} states"
                )
        object.__setattr__(self, "channels", channels)

    @property
    def q(self) -> int:
        return len(self.states)

    @property
    def k(self) -> int:
        return len(self.channels)

    @property
    def max_duration(self) -> int:
        return max(len(row) for row in self.durations)

    def channel(self, cid: str) -> ChannelSpec:
        for channel in self.channels:
            if channel.cid == cid:
                return channel
        raise KeyError(f"unregistered channel {cid!r}")

    def state_index(self, label: str) -> int:
        return self.states.index(label)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "states": list(self.states),
            "initial": list(self.initial),
            "transition": [list(row) for row in self.transition],
            "durations": [list(row) for row in self.durations],
            "channels": [c.to_dict() for c in self.channels],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PatrolModel":
        return cls(
            name=data.get("name", "patrol-model"),
            states=tuple(data["states"]),
            initial=tuple(data["initial"]),
            transition=tuple(tuple(row) for row in data["transition"]),
            durations=tuple(tuple(row) for row in data["durations"]),
            channels=tuple(ChannelSpec.from_dict(c) for c in data["channels"]),
        )


def canonical_model() -> PatrolModel:
    """A fixed small model used by the built-in acceptance scenario."""
    return PatrolModel(
        name="inspection-demo-v1",
        states=("standby", "working", "fault"),
        initial=(0.70, 0.20, 0.10),
        transition=(
            (0.0, 0.80, 0.20),
            (0.35, 0.0, 0.65),
            (0.90, 0.10, 0.0),
        ),
        durations=(
            (0.30, 0.30, 0.20, 0.12, 0.08),
            (0.10, 0.25, 0.35, 0.20, 0.10),
            (0.45, 0.35, 0.15, 0.05),
        ),
        channels=(
            ChannelSpec(
                "temp",
                ("cool", "warm", "hot"),
                ((0.80, 0.18, 0.02), (0.10, 0.60, 0.30), (0.02, 0.18, 0.80)),
                AffineFrame(origin=1_700_000_000, step=1, rounding="floor"),
            ),
            ChannelSpec(
                "vibration",
                ("low", "mid", "high"),
                ((0.85, 0.13, 0.02), (0.15, 0.65, 0.20), (0.05, 0.25, 0.70)),
                AffineFrame(origin=1_700_000_000_000, step=1000, rounding="floor"),
            ),
            ChannelSpec(
                "current",
                ("off", "nominal", "over"),
                ((0.90, 0.10, 0.00), (0.05, 0.85, 0.10), (0.00, 0.20, 0.80)),
                AffineFrame(origin=0, step=5, rounding="nearest"),
            ),
            ChannelSpec(
                "pressure",
                ("stable", "drift", "spike"),
                ((0.75, 0.22, 0.03), (0.20, 0.70, 0.10), (0.05, 0.30, 0.65)),
                AffineFrame(origin=10_000, step=2, rounding="floor"),
            ),
        ),
    )
