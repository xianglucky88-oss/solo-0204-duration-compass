"""Grouped explicit-duration models.

A :class:`GroupedModel` partitions states into duration groups.  Every state
in one group uses the same ordered allowed duration lengths and the same
probability distribution over those lengths.  Initial probabilities,
transition laws and emission laws remain state-specific.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Iterable, Sequence

from .weights import normalized


def _nonempty_unique_strings(items: Iterable[Any], field: str) -> tuple[str, ...]:
    result = tuple(str(item) for item in items)
    if not result or any(not item for item in result) or len(set(result)) != len(result):
        raise ValueError(f"{field} must contain nonempty unique labels")
    return result


@dataclass(frozen=True)
class DurationGroup:
    """One shared duration law and the state indices belonging to it."""

    id: str
    state_indices: tuple[int, ...]
    lengths: tuple[int, ...]
    duration: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("duration group id must be a nonempty string")
        indices = tuple(int(i) for i in self.state_indices)
        if not indices or any(i < 0 for i in indices) or len(set(indices)) != len(indices):
            raise ValueError(f"duration group {self.id!r} has invalid state members")
        lengths = tuple(int(x) for x in self.lengths)
        if (
            not lengths
            or any(x <= 0 for x in lengths)
            or len(set(lengths)) != len(lengths)
            or lengths != tuple(sorted(lengths))
        ):
            raise ValueError(
                f"duration group {self.id!r} needs sorted unique positive lengths"
            )
        duration = normalized(self.duration)
        if len(duration) != len(lengths):
            raise ValueError(f"duration group {self.id!r} has length/probability mismatch")
        object.__setattr__(self, "state_indices", indices)
        object.__setattr__(self, "lengths", lengths)
        object.__setattr__(self, "duration", duration)


@dataclass(frozen=True)
class GroupedModel:
    """Complete model with shared duration groups and state-specific readings."""

    states: tuple[str, ...]
    symbols: tuple[str, ...]
    initial: tuple[float, ...]
    transition: tuple[tuple[float, ...], ...]
    emissions: tuple[tuple[float, ...], ...]
    groups: tuple[DurationGroup, ...]

    def __post_init__(self) -> None:
        states = _nonempty_unique_strings(self.states, "states")
        symbols = _nonempty_unique_strings(self.symbols, "symbols")
        n = len(states)
        if n < 2:
            raise ValueError("grouped model needs at least two states")

        initial = normalized(self.initial)
        if len(initial) != n:
            raise ValueError("initial row must match state count")

        transition = tuple(normalized(row) for row in self.transition)
        if len(transition) != n or any(len(row) != n for row in transition):
            raise ValueError("transition must be a square state matrix")
        if any(row[i] != 0.0 for i, row in enumerate(transition)):
            raise ValueError("adjacent segments must have different states")

        emissions = tuple(normalized(row) for row in self.emissions)
        if len(emissions) != n or any(len(row) != len(symbols) for row in emissions):
            raise ValueError("emission rows must match the observation alphabet")

        groups = tuple(self.groups)
        if not groups or len({g.id for g in groups}) != len(groups):
            raise ValueError("duration groups must be nonempty and have unique ids")

        group_of_state: list[int] = [-1] * n
        for group_index, group in enumerate(groups):
            for state_index in group.state_indices:
                if state_index >= n or group_of_state[state_index] != -1:
                    raise ValueError("duration groups must partition all states exactly once")
                group_of_state[state_index] = group_index
        if any(index == -1 for index in group_of_state):
            raise ValueError("every state must belong to a duration group")

        object.__setattr__(self, "states", states)
        object.__setattr__(self, "symbols", symbols)
        object.__setattr__(self, "initial", initial)
        object.__setattr__(self, "transition", transition)
        object.__setattr__(self, "emissions", emissions)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "group_of_state", tuple(group_of_state))

    @property
    def n_states(self) -> int:
        return len(self.states)

    def group_for_state(self, state: int) -> DurationGroup:
        return self.groups[self.group_of_state[state]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "durationcompass.grouped-model/v1",
            "states": list(self.states),
            "symbols": list(self.symbols),
            "initial": list(self.initial),
            "transition": [list(row) for row in self.transition],
            "emissions": [list(row) for row in self.emissions],
            "duration_groups": [
                {
                    "id": group.id,
                    "states": [self.states[i] for i in group.state_indices],
                    "lengths": list(group.lengths),
                    "duration": list(group.duration),
                }
                for group in self.groups
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GroupedModel":
        if not isinstance(data, dict):
            raise ValueError("grouped model must be a JSON object")
        states = tuple(data["states"])
        state_index = {name: i for i, name in enumerate(states)}
        raw_groups = data["duration_groups"]
        groups: list[DurationGroup] = []
        for raw in raw_groups:
            member_names = raw["states"]
            indices = tuple(state_index[name] for name in member_names)
            groups.append(
                DurationGroup(
                    id=str(raw["id"]),
                    state_indices=indices,
                    lengths=tuple(raw["lengths"]),
                    duration=tuple(raw["duration"]),
                )
            )
        return cls(
            states=states,
            symbols=tuple(data["symbols"]),
            initial=tuple(data["initial"]),
            transition=tuple(tuple(row) for row in data["transition"]),
            emissions=tuple(tuple(row) for row in data["emissions"]),
            groups=tuple(groups),
        )

    def expanded_duration_rows(self) -> tuple[tuple[float, ...], ...]:
        """Return per-state rows padded with structural zeros to max support."""

        max_length = max(len(group.lengths) and max(group.lengths) for group in self.groups)
        rows = []
        for state in range(self.n_states):
            group = self.group_for_state(state)
            row = [0.0] * max_length
            for length, probability in zip(group.lengths, group.duration):
                row[length - 1] = probability
            rows.append(tuple(row))
        return tuple(rows)
