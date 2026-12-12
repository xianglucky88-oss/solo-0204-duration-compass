"""Work-order batch acceptance with independent resident-byte enforcement.

Every window is processed in a separate worker process that runs the same
model, window and clause rules.  The peak resident set is measured from inside
the worker (via :mod:`resource`) and reconciled against the work order's
per-process byte ceiling, so a breach fails that window instead of silently
borrowing memory from the driver.
"""

import multiprocessing as mp
import sys
import traceback
from dataclasses import dataclass
from math import isclose, log

from .logmath import ZERO
from .rulecheck import cross_check
from .ruleinfer import infer as rule_infer

DP_ALLOCATION = "dp"
ENUM_ALLOCATION = "enumeration"


@dataclass(frozen=True)
class WindowOrder:
    window_id: object
    sequence: tuple
    memory_bytes: int
    draft: object = None


@dataclass(frozen=True)
class WindowResult:
    window_id: object
    legal: bool
    mass: float
    log_mass: float
    best: object
    status: object
    peak_resident_bytes: int
    within_limit: bool
    allocation: str
    relative_error: float
    note: str


def _peak_rss():
    try:
        import resource
    except ImportError:  # pragma: no cover - platforms without resource
        return 0
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return usage.ru_maxrss  # bytes on macOS
    return usage.ru_maxrss * 1024  # kilobytes on Linux


def _worker(order, model, rule, allocation, tol, limit, queue):
    from .prepare import build
    from .rulecheck import review

    baseline = _peak_rss()
    try:
        prepared = build(model, order.sequence)
        if allocation == DP_ALLOCATION:
            inference = rule_infer(rule, prepared)
            legal, mass, log_mass, best = (
                inference.legal,
                inference.mass,
                inference.log_mass,
                inference.path,
            )
            relative_error = 0.0
        elif allocation == ENUM_ALLOCATION:
            checked = cross_check(rule, model, order.sequence, tol=tol, limit=limit)
            legal = checked["legal"]
            mass = checked["mass"]
            log_mass = ZERO if mass == 0.0 else log(mass)
            best = checked["best"]
            relative_error = checked["relative_error"]
        else:
            raise ValueError(f"unknown allocation {allocation!r}")

        status = None
        if order.draft is not None:
            status = review(rule, model, order.sequence, order.draft).status
        peak = max(baseline, _peak_rss())
        queue.put(
            {
                "ok": True,
                "window_id": order.window_id,
                "legal": legal,
                "mass": mass,
                "log_mass": log_mass,
                "best": best,
                "status": status,
                "peak_resident_bytes": peak,
                "relative_error": relative_error,
            }
        )
    except Exception as exc:  # surface worker failures to the driver
        queue.put(
            {
                "ok": False,
                "window_id": order.window_id,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )


def run(order, model, rule, allocation=DP_ALLOCATION, tol=1e-9, limit=100000):
    """Process one window order in its own acceptance process."""
    if order.memory_bytes < 1:
        raise ValueError("resident byte ceiling must be positive")
    context = mp.get_context("spawn")
    queue = context.Queue()
    process = context.Process(
        target=_worker,
        args=(order, model, rule, allocation, tol, limit, queue),
        name=f"accept-{order.window_id}",
    )
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(
            f"acceptance process for window {order.window_id!r} exited {process.exitcode}"
        )
    payload = queue.get()
    if not payload["ok"]:
        raise RuntimeError(
            f"acceptance failed for window {order.window_id!r}: {payload['error']}"
        )
    within = payload["peak_resident_bytes"] <= order.memory_bytes
    note = (
        "within resident ceiling"
        if within
        else "peak resident bytes exceeded work-order ceiling"
    )
    if not payload["legal"]:
        note = f"no legal complete draft: {note}"
    return WindowResult(
        payload["window_id"],
        payload["legal"],
        payload["mass"],
        payload["log_mass"],
        payload["best"],
        payload["status"],
        payload["peak_resident_bytes"],
        within,
        allocation,
        payload["relative_error"],
        note,
    )


def accept_batch(
    orders,
    model,
    rule,
    tol=1e-9,
    limit=100000,
    allocations=(DP_ALLOCATION, ENUM_ALLOCATION),
):
    """Run both whole-window allocations and demand identical verdicts."""
    outcomes = tuple(
        tuple(run(order, model, rule, allocation, tol, limit) for order in orders)
        for allocation in allocations
    )
    for left, right in zip(*outcomes):
        _assert_consistent(left, right, tol)
    primary = outcomes[0]
    rejected = tuple(result.window_id for result in primary if not result.legal)
    return {
        "results": primary,
        "allocation_results": outcomes,
        "rejected_windows": rejected,
        "memory_breaches": tuple(
            result.window_id for result in primary if not result.within_limit
        ),
    }


def _assert_consistent(left, right, tol):
    if left.window_id != right.window_id or left.legal != right.legal:
        raise AssertionError("allocations disagree on window legality")
    if left.legal and _path_signature(left.best) != _path_signature(right.best):
        raise AssertionError("allocations disagree on the best complete draft")
    if left.mass == 0.0 or right.mass == 0.0:
        if left.mass != right.mass:
            raise AssertionError("true-zero mass must stay exactly zero")
        return
    if not isclose(left.mass, right.mass, rel_tol=tol, abs_tol=0.0):
        raise AssertionError("allocations disagree beyond the tolerance")


def _path_signature(path):
    if path is None:
        return None
    return tuple((segment.start, segment.end, segment.state) for segment in path)
