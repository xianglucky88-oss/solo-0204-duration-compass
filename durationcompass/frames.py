"""Flat alias module for the patrol frame-conversion registrations.

The implementation lives in :mod:`durationcompass.patrol.frames`; this module
keeps the repository's flat-module entry convention usable for callers that
import ``durationcompass.frames``.
"""

from .patrol.frames import (
    AffineFrame,
    BadTimestamp,
    CallableFrame,
    FrameConverter,
    as_converter,
    as_fraction,
)

__all__ = [
    "AffineFrame",
    "BadTimestamp",
    "CallableFrame",
    "FrameConverter",
    "as_converter",
    "as_fraction",
]
