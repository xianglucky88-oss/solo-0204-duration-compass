"""Exact posterior evidence and interval-boundary probabilities.

The engine runs the explicit-duration segment DP on the fused multi-channel
frame factors.  Messages are kept in the log domain with a stable log-sum-exp
(no unscaled path weights are exponentiated during the DP).

For a query interval ``(a, b]`` of converted frame-boundary coordinates the
event is "some true segment end ``k`` satisfies ``a < k <= b``".  The numerator
is decomposed by the *first* segment end inside the interval, which counts
every satisfying full segmentation exactly once even when the interval contains
several boundaries.
"""

from dataclasses import dataclass
from math import exp, fsum, log
from typing import Any, Iterable, Sequence

from ..logmath import ZERO, total
from .fuse import Fusion, Pair
from .model import PatrolModel

STATUS_OK = "ok"
STATUS_ZERO_INTERVAL = "zero_interval"
STATUS_NO_WINDOW_EVIDENCE = "no_window_evidence"
STATUS_NO_BOUNDARY_MASS = "no_boundary_mass"
STATUS_BELOW_REPRESENTABLE = "below_representable"

MIN_NORMAL_FLOAT = 2.2250738585072014e-308
MIN_SUBNORMAL = 5e-324


def robust_exp(log_value: float) -> float:
    """exp in float64 that preserves representable subnormal support.

    ``math.exp`` already rounds to the nearest representable float (including
    the smallest subnormal); values below that round to ``0.0`` which the caller
    reports as having no representable positive support.
    """
    if log_value == ZERO:
        return 0.0
    if log_value > 0.0:
        return 1.0
    return exp(log_value)


def exp_ratio(log_numerator: float, log_denominator: float) -> float:
    if log_numerator == ZERO or log_denominator == ZERO:
        return 0.0
    difference = log_numerator - log_denominator
    if difference >= 0.0:
        # The exact ratio cannot exceed one; absorb log-sum-exp rounding.
        return 1.0
    return exp(difference)


@dataclass(frozen=True)
class JointEvidence:
    log_mass: float
    mass: float
    supported: bool

    def to_dict(self) -> dict:
        return {
            "log_mass": self.log_mass if self.log_mass != ZERO else None,
            "mass": self.mass,
            "supported": self.supported,
        }


@dataclass(frozen=True)
class IntervalAnswer:
    cid: str
    ordinal: int
    lo_frame: int
    hi_frame: int
    left_rid: str
    right_rid: str
    probability: float | None
    status: str
    subnormal: bool = False
    log_numerator: float | None = None
    log_evidence: float | None = None

    @property
    def key(self) -> tuple[str, int]:
        return (self.cid, self.ordinal)

    def to_dict(self) -> dict:
        return {
            "channel": self.cid,
            "pair_index": self.ordinal,
            "left_rid": self.left_rid,
            "right_rid": self.right_rid,
            "lo_frame": self.lo_frame,
            "hi_frame": self.hi_frame,
            "probability": self.probability,
            "status": self.status,
            "subnormal": self.subnormal,
            "log_numerator": self.log_numerator
            if self.log_numerator != ZERO
            else None,
            "log_evidence": self.log_evidence if self.log_evidence != ZERO else None,
        }


class Engine:
    """Exact DP and interval queries for one fused window."""

    def __init__(self, fusion: Fusion):
        self.fusion = fusion
        self.model: PatrolModel = fusion.model
        self.n = fusion.n
        self.q = self.model.q
        self.duration_log = tuple(
            tuple(log(p) if p else ZERO for p in row)
            for row in self.model.durations
        )
        self.transition_log = tuple(
            tuple(log(p) if p else ZERO for p in row)
            for row in self.model.transition
        )
        self.initial_log = tuple(
            log(p) if p else ZERO for p in self.model.initial
        )
        (
            self.enter,
            self.finish,
            self.next_state,
            self.after,
            self.log_mass,
            self.prefix_check,
        ) = self._messages()
        self.evidence = JointEvidence(
            log_mass=self.log_mass,
            mass=robust_exp(self.log_mass),
            supported=self.log_mass != ZERO,
        )
        self.answers: tuple[IntervalAnswer, ...] = tuple(
            self.interval(pair) for pair in fusion.pairs
        )
        self._answer_by_key = {a.key: a for a in self.answers}
        self._answer_by_frame = {
            (a.cid, a.lo_frame, a.hi_frame): a for a in self.answers
        }

    # ------------------------------------------------------------------ DP
    def _messages(self):
        q = self.q
        n = self.n
        f = self.fusion

        enter: list[tuple[float, ...]] = [self.initial_log]
        finish: list[tuple[float, ...]] = [tuple(ZERO for _ in range(q))]

        for end in range(1, n + 1):
            masses = []
            for s in range(q):
                terms = []
                drow = self.duration_log[s]
                for d in range(1, min(len(drow), end) + 1):
                    start = end - d
                    weight = f.segment_log_score(s, start, end, drow)
                    if weight == ZERO:
                        continue
                    prefix = enter[start][s]
                    if prefix == ZERO:
                        continue
                    terms.append(prefix + weight)
                masses.append(total(terms))
            finish.append(tuple(masses))

            entered = []
            for s in range(q):
                terms = []
                for k in range(q):
                    if finish[end][k] == ZERO or self.transition_log[k][s] == ZERO:
                        continue
                    terms.append(finish[end][k] + self.transition_log[k][s])
                entered.append(total(terms))
            enter.append(tuple(entered))

        next_state: list[tuple[float, ...] | None] = [None] * (n + 1)
        after: list[tuple[float, ...] | None] = [None] * (n + 1)
        after[n] = tuple(0.0 for _ in range(q))

        for start in range(n - 1, -1, -1):
            masses = []
            for s in range(q):
                terms = []
                drow = self.duration_log[s]
                for d in range(1, len(drow) + 1):
                    end = start + d
                    if end > n:
                        break
                    weight = f.segment_log_score(s, start, end, drow)
                    if weight == ZERO:
                        continue
                    suffix = after[end][s]
                    if suffix == ZERO:
                        continue
                    terms.append(weight + suffix)
                masses.append(total(terms))
            next_state[start] = tuple(masses)

            later = []
            for k in range(q):
                terms = []
                for s in range(q):
                    if self.transition_log[k][s] == ZERO or next_state[start][s] == ZERO:
                        continue
                    terms.append(
                        self.transition_log[k][s] + next_state[start][s]
                    )
                later.append(total(terms))
            after[start] = tuple(later)

        log_mass = total(finish[n])
        prefix_check = total(
            self.initial_log[s] + next_state[0][s] for s in range(q)
        )
        return (
            tuple(enter),
            tuple(finish),
            tuple(next_state),
            tuple(after),
            log_mass,
            prefix_check,
        )

    # ------------------------------------------------------------- queries
    def answer_for_pair(self, pair: Pair) -> IntervalAnswer:
        return self._answer_by_key[(pair.cid, pair.ordinal)]

    def answer_by_ordinal(self, cid: str, ordinal: int) -> IntervalAnswer:
        return self._answer_by_key[(cid, ordinal)]

    def answer_by_frames(self, cid: str, lo: int, hi: int) -> IntervalAnswer:
        return self._answer_by_frame[(cid, lo, hi)]

    def interval(self, pair: Pair) -> IntervalAnswer:
        cid = pair.cid
        base = dict(
            cid=cid,
            ordinal=pair.ordinal,
            lo_frame=pair.lo_frame,
            hi_frame=pair.hi_frame,
            left_rid=pair.left.rid,
            right_rid=pair.right.rid,
            log_evidence=self.log_mass if self.log_mass != ZERO else None,
        )
        a, b = pair.lo_frame, pair.hi_frame
        if a == b:
            # (a, a] is empty by the registered left-open/right-closed rule.
            return IntervalAnswer(
                probability=0.0, status=STATUS_ZERO_INTERVAL, **base
            )
        if self.log_mass == ZERO:
            return IntervalAnswer(
                probability=None, status=STATUS_NO_WINDOW_EVIDENCE, **base
            )

        terms: list[float] = []
        for k in range(a + 1, b + 1):
            for s in range(self.q):
                drow = self.duration_log[s]
                for d in range(1, min(len(drow), k) + 1):
                    left = k - d
                    if left < 0 or left > a:
                        # The segment ending at k must start at or before the
                        # left endpoint, otherwise an earlier boundary lies in
                        # the interval and k is not the first one.
                        continue
                    weight = self.fusion.segment_log_score(s, left, k, drow)
                    if weight == ZERO:
                        continue
                    prefix = self.enter[left][s]
                    suffix = self.after[k][s]
                    if prefix == ZERO or suffix == ZERO:
                        continue
                    terms.append(prefix + weight + suffix)

        log_numerator = total(terms)
        if log_numerator == ZERO:
            return IntervalAnswer(
                probability=None,
                status=STATUS_NO_BOUNDARY_MASS,
                log_numerator=ZERO,
                **base,
            )

        probability = exp_ratio(log_numerator, self.log_mass)
        subnormal = 0.0 < probability < MIN_NORMAL_FLOAT
        if probability == 0.0:
            status = STATUS_BELOW_REPRESENTABLE
            return IntervalAnswer(
                probability=0.0,
                status=status,
                subnormal=False,
                log_numerator=log_numerator,
                **base,
            )
        return IntervalAnswer(
            probability=probability,
            status=STATUS_OK,
            subnormal=subnormal,
            log_numerator=log_numerator,
            **base,
        )

    def complement_log_mass(self, a: int, b: int) -> float:
        """Log mass of paths with NO segment end in (a, b] (test cross-check)."""
        terms = []
        for s in range(self.q):
            drow = self.duration_log[s]
            for d in range(1, len(drow) + 1):
                for left in range(0, a + 1):
                    right = left + d
                    if right > self.n or right <= b:
                        continue
                    weight = self.fusion.segment_log_score(s, left, right, drow)
                    if weight == ZERO:
                        continue
                    prefix = self.enter[left][s]
                    suffix = self.after[right][s]
                    if prefix == ZERO or suffix == ZERO:
                        continue
                    terms.append(prefix + weight + suffix)
        return total(terms)


# ---------------------------------------------------------------------------
# Independent checkable reference: exhaustive path enumeration over the same
# fused frame factors.  This is the "complete observation reference" used for
# small windows; it is deliberately written without the DP recurrence.
# ---------------------------------------------------------------------------

def fused_frame_factors(model: PatrolModel, clean_readings: Iterable[Any],
                        n: int) -> tuple[tuple[float, ...], ...]:
    """Independent raw-float per-frame joint factors ``factor[s][j]``."""
    log_emit_index = {
        c.cid: c.alphabet_index for c in model.channels
    }
    emit = {c.cid: c.emissions for c in model.channels}
    factor = [[1.0] * n for _ in range(model.q)]
    for reading in clean_readings:
        table = emit[reading.channel]
        symbol = log_emit_index[reading.channel][reading.content]
        for s in range(model.q):
            factor[s][reading.frame] *= table[s][symbol]
    return tuple(tuple(row) for row in factor)


@dataclass(frozen=True)
class ExhaustiveReference:
    n: int
    path_count: int
    evidence_mass: float
    log_evidence: float
    interval_probability: dict[tuple[str, int], float | None]
    interval_event_mass: dict[tuple[str, int], float]
    truncated: bool = False

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "path_count": self.path_count,
            "evidence_mass": self.evidence_mass,
            "log_evidence": self.log_evidence
            if self.log_evidence != ZERO
            else None,
            "interval_probability": {
                f"{cid}#{ord}": p for (cid, ord), p in self.interval_probability.items()
            },
        }


def exhaustive_reference(
    model: PatrolModel,
    n: int,
    clean_readings: Sequence[Any],
    pairs: Sequence[Pair],
    limit: int = 2_000_000,
) -> ExhaustiveReference:
    factors = fused_frame_factors(model, clean_readings, n)
    paths: list[tuple[tuple[tuple[int, int, int], ...], float]] = []
    examined = 0

    def explore(start: int, prior: Sequence[float],
                path: tuple[tuple[int, int, int], ...], score: float) -> None:
        nonlocal examined
        examined += 1
        if examined > limit:
            raise ValueError(f"exhaustive reference path limit {limit} exceeded")
        if start == n:
            paths.append((path, score))
            return
        for state, probability in enumerate(prior):
            if not probability:
                continue
            duration_row = model.durations[state]
            for length, duration_prob in enumerate(duration_row, 1):
                end = start + length
                if end > n or not duration_prob:
                    continue
                reading_product = 1.0
                for frame in range(start, end):
                    reading_product *= factors[state][frame]
                    if reading_product == 0.0:
                        break
                if reading_product == 0.0:
                    continue
                explore(
                    end,
                    model.transition[state],
                    path + ((start, end, state),),
                    score * probability * duration_prob * reading_product,
                )

    explore(0, model.initial, (), 1.0)
    evidence_mass = fsum(score for _, score in paths)
    log_evidence = log(evidence_mass) if evidence_mass > 0.0 else ZERO

    interval_prob: dict[tuple[str, int], float | None] = {}
    event_mass: dict[tuple[str, int], float] = {}
    for pair in pairs:
        a, b = pair.lo_frame, pair.hi_frame
        if a == b:
            interval_prob[(pair.cid, pair.ordinal)] = 0.0
            event_mass[(pair.cid, pair.ordinal)] = 0.0
            continue
        hit = fsum(
            score for path, score in paths
            if any(a < end <= b for _start, end, _state in path)
        )
        event_mass[(pair.cid, pair.ordinal)] = hit
        interval_prob[(pair.cid, pair.ordinal)] = (
            hit / evidence_mass if evidence_mass > 0.0 else None
        )

    return ExhaustiveReference(
        n=n,
        path_count=len(paths),
        evidence_mass=evidence_mass,
        log_evidence=log_evidence,
        interval_probability=interval_prob,
        interval_event_mass=event_mass,
    )


def decimal_reference(
    model: PatrolModel,
    reconciliation: Any,
    pairs: Sequence[Pair],
    precision: int = 60,
) -> dict[tuple[str, int], float | None]:
    """High-precision Decimal log-DP oracle for numerical tolerance probes."""
    from decimal import Decimal, getcontext

    getcontext().prec = precision
    D = Decimal
    neg_inf = D("-Infinity")

    def dlog_prob(p: float) -> Decimal:
        if p == 0.0:
            return neg_inf
        return D(repr(p)).ln()

    def dtotal(values: list[Decimal]) -> Decimal:
        finite = [v for v in values if v != neg_inf]
        if not finite:
            return neg_inf
        high = max(finite)
        return high + sum(((v - high).exp() for v in finite), D(0)).ln()

    q = model.q
    n = reconciliation.frames
    dlog = [[dlog_prob(p) for p in row] for row in model.durations]
    tlog = [[dlog_prob(p) for p in row] for row in model.transition]
    ilog = [dlog_prob(p) for p in model.initial]

    glog = [[D(0) for _ in range(n)] for _ in range(q)]
    zero = [[False] * n for _ in range(q)]
    idx = {c.cid: c.alphabet_index for c in model.channels}
    table = {c.cid: c.emissions for c in model.channels}
    for reading in reconciliation.clean:
        sym = idx[reading.channel][reading.content]
        for s in range(q):
            p = table[reading.channel][s][sym]
            if p == 0.0:
                zero[s][reading.frame] = True
            else:
                glog[s][reading.frame] += dlog_prob(p)

    lp = [[D(0)] * (n + 1) for _ in range(q)]
    zp = [[0] * (n + 1) for _ in range(q)]
    for s in range(q):
        for j in range(n):
            zp[s][j + 1] = zp[s][j] + int(zero[s][j])
            lp[s][j + 1] = lp[s][j] + (D(0) if zero[s][j] else glog[s][j])

    def seg(s: int, l: int, r: int) -> Decimal:
        d = r - l
        if d <= 0 or d > len(dlog[s]) or zp[s][r] != zp[s][l]:
            return neg_inf
        w = dlog[s][d - 1] + (lp[s][r] - lp[s][l])
        return w

    enter = [tuple(ilog)]
    finish = [tuple(neg_inf for _ in range(q))]
    for end in range(1, n + 1):
        masses = []
        for s in range(q):
            terms = []
            for d in range(1, min(len(dlog[s]), end) + 1):
                start = end - d
                w = seg(s, start, end)
                if w != neg_inf and enter[start][s] != neg_inf:
                    terms.append(enter[start][s] + w)
            masses.append(dtotal(terms))
        finish.append(tuple(masses))
        entered = []
        for s in range(q):
            terms = [
                finish[end][k] + tlog[k][s]
                for k in range(q)
                if finish[end][k] != neg_inf and tlog[k][s] != neg_inf
            ]
            entered.append(dtotal(terms))
        enter.append(tuple(entered))

    after = [None] * (n + 1)
    after[n] = tuple(D(0) for _ in range(q))
    for start in range(n - 1, -1, -1):
        nxt = []
        for s in range(q):
            terms = []
            for d in range(1, len(dlog[s]) + 1):
                end = start + d
                if end > n:
                    break
                w = seg(s, start, end)
                if w != neg_inf and after[end][s] != neg_inf:
                    terms.append(w + after[end][s])
            nxt.append(dtotal(terms))
        aft = []
        for k in range(q):
            terms = [
                tlog[k][s] + nxt[s]
                for s in range(q)
                if tlog[k][s] != neg_inf and nxt[s] != neg_inf
            ]
            aft.append(dtotal(terms))
        after[start] = tuple(aft)

    log_z = dtotal(list(finish[n]))
    result: dict[tuple[str, int], float | None] = {}
    for pair in pairs:
        a, b = pair.lo_frame, pair.hi_frame
        if a == b:
            result[(pair.cid, pair.ordinal)] = 0.0
            continue
        if log_z == neg_inf:
            result[(pair.cid, pair.ordinal)] = None
            continue
        terms = []
        for k in range(a + 1, b + 1):
            for s in range(q):
                for d in range(1, min(len(dlog[s]), k) + 1):
                    left = k - d
                    if left < 0 or left > a:
                        continue
                    w = seg(s, left, k)
                    if w == neg_inf or enter[left][s] == neg_inf:
                        continue
                    suffix = after[k][s]
                    if suffix == neg_inf:
                        continue
                    terms.append(enter[left][s] + w + suffix)
        log_ze = dtotal(terms)
        if log_ze == neg_inf:
            result[(pair.cid, pair.ordinal)] = 0.0
        else:
            p = (log_ze - log_z).exp()
            result[(pair.cid, pair.ordinal)] = float(p)
    return result
