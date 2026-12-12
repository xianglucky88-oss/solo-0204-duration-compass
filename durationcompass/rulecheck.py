"""Independent clause-rule checking against a fully written draft.

The reference enumerator keeps the model-level exhaustive search from
``reference`` and projects every complete physical segmentation through the
clause grammar.  Each physical segmentation survives at most once even when
several clause sequences explain it, which gives an independent baseline for
the dynamic-programming inference.
"""

from dataclasses import dataclass
from math import exp, fsum, isclose

from .grammar import backward_reach, legal_path, prefix_clauses
from .logmath import ZERO
from .pathscore import score as path_score
from .reference import enumerate_paths
from .ruleinfer import _path_key, infer as rule_infer
from .traceback import Segment

COMPLETE = "complete"
COMPLETABLE = "completable"
DEAD = "dead"


@dataclass(frozen=True)
class CheckReport:
    status: str
    legal: bool
    score: float
    mass: float
    path: object
    reason: str


def legal_physical_paths(rule, model, sequence, prepared=None, limit=100000):
    """Exhaustive, deduplicated legal physical segmentations with mass."""
    from .prepare import build

    if prepared is None:
        prepared = build(model, sequence)
    seen = {}
    for path, probability in enumerate_paths(model, sequence, limit=limit):
        if path in seen:
            continue
        seen[path] = probability
    kept = tuple(
        (path, probability)
        for path, probability in seen.items()
        if legal_path(rule, prepared, path)
    )
    return tuple(sorted(kept, key=lambda item: _path_key(item[0])))


def total_mass(rule, model, sequence, limit=100000):
    from .prepare import build

    prepared = build(model, sequence)
    paths = legal_physical_paths(
        rule, model, sequence, prepared=prepared, limit=limit
    )
    if not paths:
        return 0.0, ()
    return fsum(probability for _path, probability in paths), paths


def review(rule, model, sequence, draft):
    """Classify a written draft and replay its original-model score."""
    from .prepare import build

    prepared = build(model, sequence)
    pieces = tuple(draft)
    if not pieces or any(not isinstance(piece, Segment) for piece in pieces):
        raise ValueError("draft must contain half-open segments")
    covered = pieces[-1].end
    ordered = (
        pieces[0].start == 0
        and all(
            left.end == right.start and left.state != right.state
            for left, right in zip(pieces, pieces[1:])
        )
    )
    if not ordered or any(
        not piece.start < piece.end <= prepared.length for piece in pieces
    ):
        return CheckReport(DEAD, False, ZERO, 0.0, pieces, "draft is not an ordered cover")

    if covered == prepared.length:
        if legal_path(rule, prepared, pieces):
            value = path_score(prepared, pieces)
            return CheckReport(
                COMPLETE,
                True,
                value,
                exp(value),
                pieces,
                "covers the window and satisfies the clause rules",
            )
        return CheckReport(DEAD, False, ZERO, 0.0, pieces, "full cover breaks the rules")

    prefix_open = prefix_clauses(rule, prepared, pieces)
    if prefix_open is None:
        return CheckReport(DEAD, False, ZERO, 0.0, pieces, "prefix already breaks the rules")

    suffix = backward_reach(rule, prepared)
    candidates = suffix[covered]
    extendable = any(
        any(nxt in candidates for nxt in rule.outgoing(clause))
        for clause in prefix_open
    )
    status = COMPLETABLE if extendable else DEAD
    return CheckReport(
        status,
        False,
        ZERO,
        0.0,
        pieces,
        "a legal completion still covers the remaining frames"
        if extendable
        else "no legal completion covers the remaining frames",
    )


def cross_check(rule, model, sequence, tol=1e-9, limit=100000):
    """Compare exhaustive allocation with DP allocation on one small window."""
    from .prepare import build

    prepared = build(model, sequence)
    result = rule_infer(rule, prepared)
    paths = legal_physical_paths(rule, model, sequence, limit=limit)
    if not paths:
        if result.legal or result.log_mass != ZERO:
            raise AssertionError("DP reports mass where exhaustive search finds none")
        return {
            "legal": False,
            "mass": 0.0,
            "best": None,
            "enumerated": 0,
            "relative_error": 0.0,
        }
    exhaustive_mass = fsum(probability for _path, probability in paths)
    if exhaustive_mass == 0.0:
        if result.mass != 0.0:
            raise AssertionError("true-zero window must remain exactly zero")
        return {
            "legal": True,
            "mass": 0.0,
            "best": result.path,
            "enumerated": len(paths),
            "relative_error": 0.0,
        }
    if not result.legal:
        raise AssertionError("DP misses legal physical segmentations")
    relative_error = abs(result.mass - exhaustive_mass) / exhaustive_mass
    if relative_error > tol:
        raise AssertionError(f"mass relative error {relative_error:.3e} exceeds {tol:.0e}")
    top = max(probability for _path, probability in paths)
    best_path = min(
        (
            path
            for path, probability in paths
            if isclose(probability, top, rel_tol=1e-12, abs_tol=1e-12)
        ),
        key=_path_key,
    )
    if _path_key(result.path) != _path_key(best_path):
        raise AssertionError("DP and exhaustive search disagree on the best draft")
    replay = path_score(prepared, result.path)
    if not isclose(exp(replay), top, rel_tol=1e-9, abs_tol=1e-12):
        raise AssertionError("best draft score does not replay at the original model")
    return {
        "legal": True,
        "mass": exhaustive_mass,
        "best": best_path,
        "enumerated": len(paths),
        "relative_error": relative_error,
    }
