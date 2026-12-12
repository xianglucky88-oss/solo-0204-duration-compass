"""Convenience flat facade for the inspection-platform patrol workflow.

All implementation lives in the :mod:`durationcompass.patrol` subpackage; this
module exists so callers and verifiers can import the whole contract from one
flat entry point::

    from durationcompass.inspection import (
        PatrolModel, ChannelSpec, Receipt, reconcile,
        deliver_window, ArchiveInterface, WorkOrder, run_acceptance,
    )
"""

from .patrol import *  # noqa: F401,F403
from .patrol import (  # noqa: F401
    AffineFrame,
    Archive,
    ArchiveAnswer,
    ArchiveBundle,
    ArchiveFormatError,
    ArchiveInterface,
    ArchiveStore,
    BadRecord,
    BadTimestamp,
    ByteMeter,
    ChannelSpec,
    ConflictRecord,
    DirectoryEntry,
    DuplicateRecord,
    Engine,
    EvidenceView,
    ExhaustiveReference,
    Fusion,
    IntervalAnswer,
    JointEvidence,
    Pair,
    PatrolModel,
    QueryEndpoint,
    Reading,
    Reconciliation,
    Receipt,
    WorkOrder,
    build_archive,
    decimal_reference,
    deliver_batch,
    deliver_window,
    exhaustive_reference,
    exp_ratio,
    fuse,
    query_interval,
    reconcile,
    robust_exp,
)
from .patrol.acceptance import run_acceptance  # noqa: F401

__all__ = [
    "PatrolModel", "ChannelSpec", "AffineFrame", "BadTimestamp",
    "Receipt", "Reading", "Reconciliation", "BadRecord",
    "DuplicateRecord", "ConflictRecord", "reconcile",
    "Fusion", "Pair", "fuse", "Engine", "IntervalAnswer", "JointEvidence",
    "ExhaustiveReference", "exhaustive_reference", "decimal_reference",
    "robust_exp", "exp_ratio",
    "WindowDelivery", "deliver_window", "deliver_batch",
    "Archive", "ArchiveBundle", "ArchiveAnswer", "ArchiveInterface",
    "ArchiveStore", "ArchiveFormatError", "ByteMeter", "DirectoryEntry",
    "EvidenceView", "QueryEndpoint", "build_archive", "query_interval",
    "WorkOrder", "DEFAULT_WORK_ORDER", "EXAMPLE_WORK_ORDER",
    "run_acceptance",
]
