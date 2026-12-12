"""Registered conversions from original raw timestamps to common integer frames.

Every channel (路) registers exactly one conversion.  The conversion is an
affine rational map

    frame = round((raw_timestamp - origin) / step)

with an explicit rounding rule, or an arbitrary callable registered by the
platform.  Rational arithmetic is used for the affine map so that integer
clock registrations (the common case) are exact and independent of floating
point evaluation order.
"""

from fractions import Fraction
from math import isfinite
from typing import Any, Callable, Protocol


class BadTimestamp(ValueError):
    """Raised when a raw timestamp cannot be mapped to an integer frame."""

    def __init__(self, raw: Any, reason: str):
        self.raw = raw
        self.reason = reason
        super().__init__(f"bad timestamp {raw!r}: {reason}")


class FrameConverter(Protocol):
    def to_frame(self, raw: Any) -> int:
        ...


def as_fraction(value: Any) -> Fraction:
    """Convert a registered scalar / raw timestamp to an exact rational."""
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Fraction):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise BadTimestamp(value, "non_finite_timestamp")
        return Fraction(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise BadTimestamp(value, "empty_timestamp")
        try:
            return Fraction(text)
        except (ValueError, ZeroDivisionError) as exc:
            raise BadTimestamp(value, "unparseable_timestamp") from exc
    raise BadTimestamp(value, "unsupported_timestamp_type")


class AffineFrame:
    """Affine raw-timestamp -> integer-frame registration.

    ``origin`` is the raw timestamp that maps to frame 0 and ``step`` is the
    raw-time width of one common frame (must be strictly positive).
    """

    __slots__ = ("origin", "step", "rounding")

    ROUNDINGS = ("floor", "nearest", "ceil", "exact")

    def __init__(self, origin: Any = 0, step: Any = 1, rounding: str = "floor"):
        self.origin = as_fraction(origin)
        self.step = as_fraction(step)
        if self.step <= 0:
            raise ValueError("frame step must be strictly positive")
        if rounding not in self.ROUNDINGS:
            raise ValueError(f"unknown rounding rule {rounding!r}")
        self.rounding = rounding

    def to_frame(self, raw: Any) -> int:
        x = (as_fraction(raw) - self.origin) / self.step
        if self.rounding == "exact":
            if x.denominator != 1:
                raise BadTimestamp(raw, "non_integral_frame")
            return int(x)
        if self.rounding == "floor":
            return x.numerator // x.denominator
        if self.rounding == "ceil":
            return -((-x.numerator) // x.denominator)
        # nearest, ties rounded toward +infinity (half-up on the number line)
        half = x + Fraction(1, 2)
        return half.numerator // half.denominator

    def to_dict(self) -> dict:
        def jsonable(q: Fraction) -> Any:
            return int(q) if q.denominator == 1 else float(q)

        return {
            "kind": "affine",
            "origin": jsonable(self.origin),
            "step": jsonable(self.step),
            "rounding": self.rounding,
        }

    @classmethod
    def from_dict(cls, spec: dict) -> "AffineFrame":
        return cls(
            origin=spec.get("origin", 0),
            step=spec.get("step", 1),
            rounding=spec.get("rounding", "floor"),
        )

    def __repr__(self) -> str:
        return (
            f"AffineFrame(origin={self.origin!r}, step={self.step!r}, "
            f"rounding={self.rounding!r})"
        )


class CallableFrame:
    """Adapter for a platform-registered callable conversion."""

    __slots__ = ("func", "name")

    def __init__(self, func: Callable[[Any], int], name: str = "callable"):
        if not callable(func):
            raise ValueError("custom frame conversion must be callable")
        self.func = func
        self.name = name

    def to_frame(self, raw: Any) -> int:
        try:
            frame = self.func(raw)
        except BadTimestamp:
            raise
        except Exception as exc:  # a registration failure is a bad timestamp
            raise BadTimestamp(raw, f"converter_error:{type(exc).__name__}") from exc
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise BadTimestamp(raw, "converter_returned_non_integer")
        return frame

    def __repr__(self) -> str:
        return f"CallableFrame({self.name!r})"


def as_converter(spec: Any) -> FrameConverter:
    """Normalise a channel conversion registration."""
    if isinstance(spec, (AffineFrame, CallableFrame)):
        return spec
    if callable(spec):
        return CallableFrame(spec)
    if isinstance(spec, dict):
        kind = spec.get("kind", "affine")
        if kind == "affine":
            return AffineFrame.from_dict(spec)
        raise ValueError(f"unknown conversion kind {kind!r}")
    raise TypeError(f"unsupported frame conversion {spec!r}")
