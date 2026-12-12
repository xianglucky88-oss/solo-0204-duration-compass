import sys

sys.path.insert(0, "/workspace")

from durationcompass.model import Model
from durationcompass.rulebook import RuleBook
from durationcompass.workorder import WindowOrder, run, accept_batch
from durationcompass.traceback import Segment


def main():
    model = Model(
        ("idle", "active"), ("quiet", "pulse"), (0.6, 0.4),
        ((0, 1), (1, 0)),
        ((0.25, 0.6, 0.15), (0.4, 0.6)),
        ((0.9, 0.1), (0.15, 0.85)),
    )
    rule = RuleBook(
        ("c1", "c2", "c3", "c4"),
        ("idle", "idle", "active", "active"),
        ("c1", "c2"),
        (
            ("c1", "c3"), ("c1", "c4"), ("c2", "c3"), ("c2", "c4"),
            ("c3", "c1"), ("c3", "c2"), ("c4", "c1"), ("c4", "c2"),
        ),
        ("c1", "c2"),
    )
    # Deterministic-emission model plus a grammar that forces an active
    # segment: an all-quiet window then has exactly zero legal mass.
    strict_model = Model(
        ("idle", "active"), ("quiet", "pulse"), (1, 0),
        ((0, 1), (1, 0)),
        ((1,), (1,)),
        ((1, 0), (0, 1)),
    )
    blocked_rule = RuleBook(
        ("c1", "c3"),
        ("idle", "active"),
        ("c1",),
        (("c1", "c3"), ("c3", "c1")),
        ("c1",),
    )
    orders = (
        WindowOrder(
            "w1",
            ("quiet", None, "pulse", "pulse", "quiet"),
            256 * 1024 * 1024,
            draft=(Segment(0, 2, "idle"),),
        ),
        WindowOrder("w2", ("pulse", "quiet"), 256 * 1024 * 1024),
        WindowOrder("w3", ("quiet", "quiet", "quiet", "quiet"), 256 * 1024 * 1024),
    )
    report = accept_batch(orders, model, rule)
    zero_orders = (
        WindowOrder("zero", ("quiet", "quiet", "quiet"), 256 * 1024 * 1024),
    )
    zero_report = accept_batch(zero_orders, strict_model, blocked_rule)
    for result in report["results"]:
        print(
            result.window_id,
            "legal=", result.legal,
            "mass=", result.mass,
            "status=", result.status,
            "rss=", result.peak_resident_bytes,
            "within=", result.within_limit,
            "rel_err=", result.relative_error,
        )
    print("rejected:", report["rejected_windows"])
    print("memory breaches:", report["memory_breaches"])

    zero_result = zero_report["results"][0]
    print(
        "zero window legal=", zero_result.legal,
        "mass=", zero_result.mass,
        "rejected=", zero_report["rejected_windows"],
    )
    assert zero_result.legal is False and zero_result.mass == 0.0
    assert zero_report["rejected_windows"] == ("zero",)

    tiny = WindowOrder("w1", ("quiet", None, "pulse", "pulse", "quiet"), 1)
    r = run(tiny, model, rule)
    print("tiny ceiling within_limit:", r.within_limit, "rss:", r.peak_resident_bytes)


if __name__ == "__main__":
    main()
