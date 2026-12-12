import sys

sys.path.insert(0, "/workspace")

from durationcompass import Model, RuleBook, infer_rule, review
from durationcompass.prepare import build
from durationcompass.traceback import Segment

model = Model(('idle', 'busy'), ('quiet', 'pulse'), (1, 0),
              ((0, 1), (1, 0)), ((1,), (1,)), ((1, 0), (0, 1)))
rule = RuleBook(
    ('idle_open', 'busy_run'), ('idle', 'busy'), ('idle_open',),
    (('idle_open', 'busy_run'), ('busy_run', 'idle_open')), ('idle_open',),
)
result = infer_rule(rule, build(model, ('quiet', None, 'quiet')))
assert tuple(segment.state for segment in result.path) == ('idle', 'busy', 'idle')
assert result.mass == 1.0
verdict = review(
    rule, model, ('quiet', None, 'quiet'), (Segment(0, 1, 'idle'),)
)
assert verdict.status == 'completable'
print("README example OK")
