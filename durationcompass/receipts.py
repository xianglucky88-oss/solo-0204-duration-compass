"""Flat alias module for patrol receipt ingestion and reconciliation.

Implementation: :mod:`durationcompass.patrol.receipts`.
"""

from .patrol.receipts import (
    BadRecord,
    ConflictRecord,
    DuplicateRecord,
    Reading,
    Receipt,
    Reconciliation,
    reconcile,
)

__all__ = [
    "Receipt",
    "Reading",
    "Reconciliation",
    "BadRecord",
    "DuplicateRecord",
    "ConflictRecord",
    "reconcile",
]
