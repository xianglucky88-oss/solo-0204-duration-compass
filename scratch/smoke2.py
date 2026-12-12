import sys

sys.path.insert(0, "/workspace")

from durationcompass.model import Model
from durationcompass.prepare import build
from durationcompass.rulebook import RuleBook
from durationcompass.rulecheck import review
from durationcompass.grammar import backward_reach
from durationcompass.traceback import Segment

model = Model(
    ("idle", "active"),
    ("quiet", "pulse"),
    (0.6, 0.4),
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
seq = ("quiet", None, "pulse", "pulse", "quiet")
prepared = build(model, seq)
br = backward_reach(rule, prepared)
for i, clauses in enumerate(br):
    print(i, [rule.clauses[c] for c in clauses])

# Prefix idle[0,1): idle->active->idle can cover frames 1..5?
r = review(rule, model, seq, (Segment(0, 1, "idle"),))
print("idle prefix end=1:", r.status, "|", r.reason)

# Prefix idle[0,1) active[1,2): must finish with idle over frames 2..5 (len 3 supported)
r2 = review(rule, model, seq, (Segment(0, 1, "idle"), Segment(1, 2, "active")))
print("i,a prefix end=2:", r2.status, "|", r2.reason)

# Dead prefix: idle[0,3) active[3,5) leaves no frames but end clause needs idle;
# here covered != N so it is tested as prefix: suffix at 5 only has end clauses
# (idle), active->idle link exists but zero frames remain -> no completion.
r3 = review(
    rule,
    model,
    seq,
    (Segment(0, 3, "idle"), Segment(3, 5, "active")),
)
print("active prefix end=5:", r3.status, "|", r3.reason)

# Completion must cover remaining real frames; missing frames still count.
# Prefix covering only 4 of 5 frames with active last state and end requiring idle
r4 = review(
    rule,
    model,
    seq,
    (Segment(0, 2, "idle"), Segment(2, 4, "active")),
)
print("i,a prefix end=4:", r4.status, "|", r4.reason)
