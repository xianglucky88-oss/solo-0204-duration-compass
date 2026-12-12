"""Flat alias module for the patrol archive and metered query interface.

Implementation: :mod:`durationcompass.patrol.archive`.
"""

from .patrol.archive import (
    FORMAT_VERSION,
    BASE_SIZE,
    BASE_STRUCT,
    RECORD_SIZE,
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
    RecordView,
    build_archive,
    pack_base,
    query_interval,
    read_header,
    read_index,
    unpack_base,
)

__all__ = [
    "FORMAT_VERSION",
    "BASE_SIZE",
    "BASE_STRUCT",
    "RECORD_SIZE",
    "Archive",
    "ArchiveBundle",
    "ArchiveAnswer",
    "ArchiveFormatError",
    "ArchiveInterface",
    "ArchiveStore",
    "ByteMeter",
    "DirectoryEntry",
    "EvidenceView",
    "QueryEndpoint",
    "RecordView",
    "build_archive",
    "pack_base",
    "unpack_base",
    "read_header",
    "read_index",
    "query_interval",
]
