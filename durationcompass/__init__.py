"""Explicit-duration segmentation and exact-end inference over discrete observations."""

from .annotations import Annotation, AnnotationError, Fault, admit, unpublishable
from .decode import decode
from .fit import (
    Round,
    Training,
    audit_rounds,
    calibrate,
    compare,
    evidence_gap,
    federated,
    parameter_gap,
    partition,
)
from .generate import simulate
from .likelihood import analyze
from .model import Model
from .results import infer

__all__ = [
    "Model",
    "Annotation",
    "AnnotationError",
    "Fault",
    "Round",
    "Training",
    "analyze",
    "admit",
    "audit_rounds",
    "calibrate",
    "compare",
    "decode",
    "evidence_gap",
    "federated",
    "infer",
    "parameter_gap",
    "partition",
    "simulate",
    "unpublishable",
]
