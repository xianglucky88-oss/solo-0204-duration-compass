"""Explicit-duration segmentation and exact-end inference over discrete observations."""

from . import patrol
from .decode import decode
from .fit import calibrate
from .generate import simulate
from .likelihood import analyze
from .model import Model
from .results import infer

# Multi-station unsynchronized patrol windows: reconciled shard ingestion,
# joint multi-channel evidence, interval boundary queries and the linear-size
# byte-metered query archive.  The full API lives in ``durationcompass.patrol``.
from .patrol import (
    AffineFrame,
    ArchiveInterface,
    ChannelSpec,
    PatrolModel,
    QueryEndpoint,
    Receipt,
    Reconciliation,
    WorkOrder,
    deliver_window,
    reconcile,
)

__all__ = [
    "Model",
    "analyze",
    "decode",
    "infer",
    "calibrate",
    "simulate",
    "patrol",
    "PatrolModel",
    "ChannelSpec",
    "AffineFrame",
    "Receipt",
    "Reconciliation",
    "WorkOrder",
    "reconcile",
    "deliver_window",
    "ArchiveInterface",
    "QueryEndpoint",
]
