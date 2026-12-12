"""Multi-station unsynchronized device-window patrol inference.

Public entry points::

    from durationcompass.patrol import (
        PatrolModel, ChannelSpec, AffineFrame, Receipt,
        reconcile, fuse, Engine, deliver_window, deliver_batch,
        ArchiveInterface, QueryEndpoint, WorkOrder, run_acceptance,
    )

The layer extends :mod:`durationcompass`'s single-channel explicit-duration
segmentation to registered multi-channel time conversions, joint same-frame
evidence, reconciled station shards, a linear-size queryable archive and
logarithmic per-query byte budgets.
"""

from .archive import (
    Archive,
    ArchiveAnswer,
    ArchiveBundle,
    ArchiveFormatError,
    ArchiveInterface,
    ArchiveStore,
    ByteMeter,
    DirectoryEntry,
    EvidenceView,
    QueryEndpoint,
    build_archive,
    query_interval,
    read_header,
)
from .engine import (
    Engine,
    ExhaustiveReference,
    IntervalAnswer,
    JointEvidence,
    decimal_reference,
    exhaustive_reference,
    exp_ratio,
    robust_exp,
)
from .frames import AffineFrame, BadTimestamp, CallableFrame, FrameConverter
from .fuse import Fusion, Pair, fuse
from .model import ChannelSpec, PatrolModel, canonical_model
from .receipts import (
    BadRecord,
    ConflictRecord,
    DuplicateRecord,
    Reading,
    Receipt,
    Reconciliation,
    reconcile,
)
from .service import WindowDelivery, deliver_batch, deliver_window
from .workorder import DEFAULT_WORK_ORDER, EXAMPLE_WORK_ORDER, WorkOrder

__all__ = [
    # model / registration
    "PatrolModel",
    "ChannelSpec",
    "AffineFrame",
    "CallableFrame",
    "FrameConverter",
    "BadTimestamp",
    "canonical_model",
    # receipts / reconciliation
    "Receipt",
    "Reading",
    "Reconciliation",
    "BadRecord",
    "DuplicateRecord",
    "ConflictRecord",
    "reconcile",
    # fusion / engine
    "Fusion",
    "Pair",
    "fuse",
    "Engine",
    "IntervalAnswer",
    "JointEvidence",
    "ExhaustiveReference",
    "exhaustive_reference",
    "decimal_reference",
    "robust_exp",
    "exp_ratio",
    # service
    "WindowDelivery",
    "deliver_window",
    "deliver_batch",
    # archive / query budget
    "Archive",
    "ArchiveBundle",
    "ArchiveAnswer",
    "ArchiveInterface",
    "ArchiveStore",
    "ArchiveFormatError",
    "ByteMeter",
    "DirectoryEntry",
    "EvidenceView",
    "QueryEndpoint",
    "build_archive",
    "read_header",
    "query_interval",
    # work order / acceptance
    "WorkOrder",
    "DEFAULT_WORK_ORDER",
    "EXAMPLE_WORK_ORDER",
    "run_acceptance",
]


def __getattr__(name: str):
    if name == "run_acceptance":
        from .acceptance import run_acceptance

        return run_acceptance
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
