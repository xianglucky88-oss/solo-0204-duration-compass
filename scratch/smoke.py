import sys

sys.path.insert(0, "/workspace")

from durationcompass.model import Model
from durationcompass.prepare import build
from durationcompass.rulebook import RuleBook
from durationcompass.ruleinfer import infer as rule_infer
from durationcompass.rulecheck import (
    cross_check,
    legal_physical_paths,
    review,
    COMPLETE,
    COMPLETABLE,
    DEAD,
)
from durationcompass.traceback import Segment

# Two-state model, deterministic durations up to 3.
model = Model(
    ("idle", "active"),
    ("quiet", "pulse"),
    (0.6, 0.4),
    ((0, 1), (1, 0)),
    ((0.25, 0.6, 0.15), (0.4, 0.6)),
    ((0.9, 0.1), (0.15, 0.85)),
)

# Clause rules: two clauses per state (multiple interpretations on purpose).
# c1/c2 -> idle, c3/c4 -> active. Grammar requires idle start and idle end.
rule = RuleBook(
    ("c1", "c2", "c3", "c4"),
    ("idle", "idle", "active", "active"),
    ("c1", "c2"),
    (
        ("c1", "c3"),
        ("c1", "c4"),
        ("c2", "c3"),
        ("c2", "c4"),
        ("c3", "c1"),
        ("c3", "c2"),
        ("c4", "c1"),
        ("c4", "c2"),
    ),
    ("c1", "c2"),
)

seq = ("quiet", None, "pulse", "pulse", "quiet")
prepared = build(model, seq)
result = rule_infer(rule, prepared)
print("legal:", result.legal)
print("mass:", result.mass, "log:", result.log_mass)
print("best:", result.path)
print("score:", result.score)

paths = legal_physical_paths(rule, model, seq, prepared=prepared)
print("enumerated legal physical paths:")
for path, prob in paths:
    print("  ", [(s.start, s.end, s.state) for s in path], prob)

check = cross_check(rule, model, seq)
print("cross_check:", check)

# Review: full best path -> complete
print("review best:", review(rule, model, seq, result.path).status)

# Review: prefix that can still be completed
prefix = (Segment(0, 2, "idle"),)
r = review(rule, model, seq, prefix)
print("review prefix:", r.status, r.reason)

# Review: prefix ending with active where only idle-end allowed and frames
# remain such that completion needs active again (self loop forbidden)
dead_prefix = (Segment(0, 3, "idle"), Segment(3, 4, "active"))
r2 = review(rule, model, seq, dead_prefix)
print("review dead-ish prefix:", r2.status, r2.reason)

# A deliberately illegal full cover (active first, start clauses need idle)
bad = (Segment(0, 2, "active"), Segment(2, 5, "idle"))
r3 = review(rule, model, seq, bad)
print("review bad full:", r3.status, r3.reason)
