"""Describe identifiable state/emission labels and finite duration support."""

from dataclasses import dataclass
from math import isclose, fsum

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


def _groups(states, groups):
    """Validate a partition of states into duration-sharing groups."""
    if not groups:
        return tuple((state,) for state in states)
    groups = tuple(tuple(group) for group in groups)
    seen = []
    for group in groups:
        if not group or len(set(group)) != len(group):
            raise ValueError("duration groups must be nonempty and unique")
        for state in group:
            if state not in states:
                raise ValueError(f"unknown state {state!r} in duration group")
        seen.extend(group)
    if len(seen) != len(states) or set(seen) != set(states):
        raise ValueError("duration groups must partition every state exactly once")
    return groups


def _same_distribution(left, right):
    """Report whether two duration rows are one shared distribution."""
    return len(left) == len(right) and all(
        isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(left, right)
    )


@dataclass(frozen=True)
class Model:
    states: tuple
    symbols: tuple
    initial: tuple
    transition: tuple
    durations: tuple
    emissions: tuple
    groups: tuple | None = None

    def __post_init__(self):
        for field in ("states", "symbols"):
            object.__setattr__(self, field, labels(getattr(self, field)))
        object.__setattr__(self, "initial", normalized(self.initial))
        for field in ("transition", "durations", "emissions"):
            object.__setattr__(
                self, field, tuple(normalized(row) for row in getattr(self, field))
            )
        n = len(self.states)
        object.__setattr__(self, "groups", _groups(self.states, self.groups))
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
        index = {state: i for i, state in enumerate(self.states)}
        for group in self.groups:
            members = [index[state] for state in group]
            reference = self.durations[members[0]]
            if fsum(reference) <= 0:
                raise ValueError("a shared duration distribution needs positive mass")
            for member in members[1:]:
                if not _same_distribution(reference, self.durations[member]):
                    raise ValueError(
                        "states in a duration group must share one distribution"
                    )
            # A zero length is a forbidden duration. The whole group shares the
            # reference row, so its allowed set is identical by construction and
            # the zeros stay forbidden.

    def group_of(self, state):
        for group in self.groups:
            if state in group:
                return group
        raise ValueError(f"unknown state {state!r}")

    def allowed(self, state):
        """Return the common allowed-duration lengths for a state's group."""
        index = {state: i for i, state in enumerate(self.states)}
        reference = self.durations[index[self.group_of(state)[0]]]
        return tuple(length for length, weight in enumerate(reference, 1) if weight)
