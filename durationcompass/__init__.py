"""Explicit-duration segmentation and exact-end inference over discrete observations."""

from .decode import decode
from .fit import calibrate
from .generate import simulate
from .likelihood import analyze
from .model import Model
from .results import infer

__all__ = ["Model", "analyze", "decode", "infer", "calibrate", "simulate"]
