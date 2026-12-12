import sys

sys.path.insert(0, "/workspace")

from durationcompass.model import Model
from durationcompass.prepare import build
from durationcompass.rulebook import RuleBook
from durationcompass.ruleinfer import infer as rule_infer
from durationcompass.workorder import WindowOrder, run, ENUM_ALLOCATION, DP_ALLOCATION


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
    long_window = tuple(
        "pulse" if i % 3 == 0 else "quiet" for i in range(40)
    )
    prepared = build(model, long_window)
    result = rule_infer(rule, prepared)
    print("DP long window legal:", result.legal, "mass:", result.mass)
    assert result.legal and result.path[-1].end == 40

    order = WindowOrder("long", long_window, 512 * 1024 * 1024)
    dp_result = run(order, model, rule, allocation=DP_ALLOCATION)
    print("DP worker rss:", dp_result.peak_resident_bytes)
    try:
        run(order, model, rule, allocation=ENUM_ALLOCATION)
    except RuntimeError as exc:
        print("enumeration worker rejected as expected:", exc)
    else:
        raise AssertionError("long window must not be silently enumerated")


if __name__ == "__main__":
    main()
