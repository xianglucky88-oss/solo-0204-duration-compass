"""Fuse reconciled readings into per-frame joint emission factors.

For every common frame ``j`` and hidden state ``s`` the fused log factor is

    G[j, s] = sum over all valid readings at frame j
              log P(reading_content | state s, its registered channel)

with a missing frame contributing zero (factor one).  Multiplying conditional
probabilities is the probabilistic statement that same-instant independent
readings take effect jointly; distinct receipts at one frame (after global
de-duplication) are all retained as independent evidence.
"""

from dataclasses import dataclass

from ..logmath import ZERO, logarithms
from .model import PatrolModel
from .receipts import Reconciliation, Reading


@dataclass(frozen=True)
class Pair:
    """Two adjacent valid readings of one channel and their frame bounds."""

    cid: str
    ordinal: int
    left: Reading
    right: Reading

    @property
    def lo_frame(self) -> int:
        return self.left.frame

    @property
    def hi_frame(self) -> int:
        return self.right.frame

    @property
    def same_frame(self) -> bool:
        return self.left.frame == self.right.frame

    def key(self) -> tuple[str, int]:
        return (self.cid, self.ordinal)

    def frame_key(self) -> tuple[str, int, int]:
        return (self.cid, self.lo_frame, self.hi_frame)


@dataclass(frozen=True)
class Fusion:
    model: PatrolModel
    n: int
    #: ``log_factor[s][j]`` combined log emission at frame j under state s
    log_factor: tuple[tuple[float, ...], ...]
    #: ``zero_prefix[s][t]`` number of exactly-zero factors in frames [0, t)
    zero_prefix: tuple[tuple[int, ...], ...]
    #: ``log_prefix[s][t]`` sum of finite log factors over frames [0, t)
    log_prefix: tuple[tuple[float, ...], ...]
    readings_by_channel: dict[str, tuple[Reading, ...]]
    pairs_by_channel: dict[str, tuple[Pair, ...]]
    pairs: tuple[Pair, ...]

    def segment_log_score(self, state: int, start: int, end: int,
                         duration_log: tuple[float, ...]) -> float:
        """Log weight of a state-``state`` segment covering frames [start,end)."""
        length = end - start
        if length <= 0 or length > len(duration_log):
            return ZERO
        if self.zero_prefix[state][end] != self.zero_prefix[state][start]:
            return ZERO
        emission_log = self.log_prefix[state][end] - self.log_prefix[state][start]
        prior = duration_log[length - 1]
        if prior == ZERO or emission_log == ZERO:
            return ZERO
        return prior + emission_log


def fuse(model: PatrolModel, reconciliation: Reconciliation) -> Fusion:
    n = reconciliation.frames
    if n != reconciliation.frames:  # pragma: no cover - trivial guard
        raise ValueError("frame count mismatch")

    # Per-state log emission tables per channel: log_emit[cid][s][symbol_idx].
    log_emit: dict[str, tuple[tuple[float, ...], ...]] = {
        channel.cid: channel.emission_log_rows() for channel in model.channels
    }
    index_of: dict[str, dict[str, int]] = {
        channel.cid: channel.alphabet_index for channel in model.channels
    }

    log_factor = [[0.0] * n for _ in range(model.q)]
    zero_frame = [[0] * n for _ in range(model.q)]

    for reading in reconciliation.clean:
        table = log_emit[reading.channel]
        symbol = index_of[reading.channel][reading.content]
        for s in range(model.q):
            p_log = table[s][symbol]
            if p_log == ZERO:
                zero_frame[s][reading.frame] = 1
            else:
                log_factor[s][reading.frame] += p_log

    log_factor_t = tuple(tuple(row) for row in log_factor)
    zero_frame_t = tuple(tuple(row) for row in zero_frame)

    zero_prefix = []
    log_prefix = []
    for s in range(model.q):
        zp = [0] * (n + 1)
        lp = [0.0] * (n + 1)
        for j in range(n):
            zp[j + 1] = zp[j] + zero_frame_t[s][j]
            if zero_frame_t[s][j]:
                # A zero factor makes the cumulative log score unusable by
                # subtraction; keep the running finite sum but rely on the
                # zero prefix for exact segment impossibility.
                lp[j + 1] = lp[j]
            else:
                lp[j + 1] = lp[j] + log_factor_t[s][j]
        zero_prefix.append(tuple(zp))
        log_prefix.append(tuple(lp))

    readings_by_channel = dict(reconciliation.by_channel)
    pairs_by_channel: dict[str, tuple[Pair, ...]] = {}
    all_pairs: list[Pair] = []
    for channel in model.channels:
        cid = channel.cid
        readings = readings_by_channel.get(cid, ())
        pairs = tuple(
            Pair(cid=cid, ordinal=j, left=readings[j], right=readings[j + 1])
            for j in range(len(readings) - 1)
        )
        pairs_by_channel[cid] = pairs
        all_pairs.extend(pairs)

    return Fusion(
        model=model,
        n=n,
        log_factor=log_factor_t,
        zero_prefix=tuple(zero_prefix),
        log_prefix=tuple(log_prefix),
        readings_by_channel=readings_by_channel,
        pairs_by_channel=pairs_by_channel,
        pairs=tuple(all_pairs),
    )
