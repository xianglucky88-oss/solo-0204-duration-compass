"""Describe identifiable state/emission labels and finite duration support."""

from dataclasses import dataclass

from .weights import normalized


def labels(items):
    items = tuple(items)
    if (
        not items
        or any(not isinstance(item, str) or not item for item in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError("state and symbol labels must be nonempty and unique")
    return items


@dataclass(frozen=True)
class Model:
    states: tuple
    symbols: tuple
    initial: tuple
    transition: tuple
    durations: tuple
    emissions: tuple

    def __post_init__(self):
        for field in ("states", "symbols"):
            object.__setattr__(self, field, labels(getattr(self, field)))
        object.__setattr__(self, "initial", normalized(self.initial))
        for field in ("transition", "durations", "emissions"):
            object.__setattr__(
                self, field, tuple(normalized(row) for row in getattr(self, field))
            )
        n = len(self.states)
        if n == 1 or any(
            len(x) != n
            for x in (self.initial, self.transition, self.durations, self.emissions)
        ):
            raise ValueError(
                "model needs at least two states and consistent row counts"
            )
        if any(len(row) != n or row[i] for i, row in enumerate(self.transition)):
            raise ValueError("adjacent segments must have different states")
        if any(len(row) != len(self.symbols) for row in self.emissions):
            raise ValueError("emission rows must match the observation alphabet")
