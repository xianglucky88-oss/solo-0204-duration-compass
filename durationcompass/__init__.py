"""Explicit-duration segmentation and exact-end inference over discrete observations."""

from .annotated import Annotation, Window, analyze_annotated
from .decode import decode
from .fit import calibrate
from .generate import simulate
from .grouped import DurationGroup, GroupedModel
from .grouped_fit import (
    GroupedTraining,
    train_grouped,
    train_partitioned,
)
from .likelihood import analyze
from .model import Model
from .results import infer

__all__ = [
    "Model",
    "GroupedModel",
    "DurationGroup",
    "Window",
    "Annotation",
    "analyze",
    "analyze_annotated",
    "decode",
    "infer",
    "calibrate",
    "simulate",
    "train_grouped",
    "train_partitioned",
    "GroupedTraining",
]
