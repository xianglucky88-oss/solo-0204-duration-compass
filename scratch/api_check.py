import sys

sys.path.insert(0, "/workspace")

import durationcompass
from durationcompass import (
    Model,
    RuleBook,
    WindowOrder,
    WindowResult,
    accept_batch,
    analyze,
    cross_check,
    decode,
    infer,
    infer_rule,
    calibrate,
    review,
    run,
    simulate,
)
from durationcompass.grammar import (
    backward_reach,
    forward_reach,
    legal_path,
    legal_prefix,
    prefix_clauses,
)
from durationcompass.rulebind import is_bound, require_bound
from durationcompass.rulecheck import (
    COMPLETE,
    COMPLETABLE,
    DEAD,
    legal_physical_paths,
    total_mass,
)
from durationcompass.ruleinfer import RuleInference
from durationcompass.workorder import DP_ALLOCATION, ENUM_ALLOCATION

assert set(durationcompass.__all__) == {
    "Model",
    "RuleBook",
    "WindowOrder",
    "WindowResult",
    "accept_batch",
    "analyze",
    "cross_check",
    "decode",
    "infer",
    "infer_rule",
    "calibrate",
    "review",
    "run",
    "simulate",
}
print("public API imports OK:", len(durationcompass.__all__), "names")
