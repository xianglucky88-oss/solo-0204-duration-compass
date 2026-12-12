import sys
from math import exp, isclose

sys.path.insert(0, "/workspace")

from durationcompass.likelihood import analyze
from durationcompass.model import Model
from durationcompass.prepare import build
from durationcompass.results import infer
from durationcompass.rulebook import RuleBook
from durationcompass.ruleinfer import _path_key, infer as rule_infer
from durationcompass.rulecheck import cross_check, legal_physical_paths
from durationcompass.reference import enumerate_paths


def main():
    model = Model(
        ("idle", "active"),
        ("quiet", "pulse"),
        (0.6, 0.4),
        ((0, 1), (1, 0)),
        ((0.25, 0.6, 0.15), (0.4, 0.6)),
        ((0.9, 0.1), (0.15, 0.85)),
    )
    # Fully permissive rules: every state has clauses, every legal state
    # transition has links, all clauses may start and end.
    rule = RuleBook(
        ("i1", "i2", "a1", "a2"),
        ("idle", "idle", "active", "active"),
        ("i1", "i2", "a1", "a2"),
        (
            ("i1", "a1"), ("i1", "a2"), ("i2", "a1"), ("i2", "a2"),
            ("a1", "i1"), ("a1", "i2"), ("a2", "i1"), ("a2", "i2"),
        ),
        ("i1", "i2", "a1", "a2"),
    )
    for seq in (
        ("quiet", None, "pulse", "pulse", "quiet"),
        (None, None, None),
        ("pulse", "quiet", "quiet", "pulse"),
    ):
        prepared = build(model, seq)
        rule_result = rule_infer(rule, prepared)
        base = infer(model, seq)
        messages = analyze(model, seq)
        assert isclose(rule_result.mass, exp(messages.log_mass), rel_tol=1e-12), seq
        assert _path_key(rule_result.path) == _path_key(base.path), seq
        # Multi-interpretation clauses still enumerate each physical path once.
        ruled = legal_physical_paths(rule, model, seq, prepared=prepared)
        raw = enumerate_paths(model, seq)
        assert len(ruled) == len(raw), seq
        cross_check(rule, model, seq)
        print(seq, "mass", rule_result.mass, "paths", len(ruled))

    # Restrictive rules must remove mass relative to the unrestricted model.
    strict = RuleBook(
        ("i1", "a1"),
        ("idle", "active"),
        ("i1",),
        (("i1", "a1"), ("a1", "i1")),
        ("a1",),
    )
    seq = ("quiet", None, "pulse", "pulse", "quiet")
    strict_result = rule_infer(strict, build(model, seq))
    full = rule_infer(rule, build(model, seq))
    assert strict_result.mass < full.mass
    assert strict_result.path[-1].state == "active"
    print("strict rule mass", strict_result.mass, "<", full.mass)


if __name__ == "__main__":
    main()
