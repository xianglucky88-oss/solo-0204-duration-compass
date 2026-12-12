"""Explicit-duration segmentation and exact-end inference over discrete observations."""

from .decode import decode
from .fit import calibrate
from .generate import simulate
from .likelihood import analyze
from .model import Model
from .results import infer
from .rulebook import RuleBook
from .rulecheck import cross_check, review
from .ruleinfer import infer as infer_rule
from .workorder import WindowOrder, WindowResult, accept_batch, run

__all__ = [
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
]
