"""Work-order clause rules layered on top of the observation/state model.

A rule book is a finite-state grammar over *clauses*.  The work order declares
which clauses may open a window, which directed clause links may join two
complete state segments, and which clauses may close a window.  Every clause
is bound to exactly one model state, so a physical segment may admit several
clause interpretations while its probability mass stays attached to the
single physical segmentation.
"""

from dataclasses import dataclass


def _unique(items, kind):
    items = tuple(items)
    if (
        not items
        or any(not isinstance(item, str) or not item for item in items)
        or len(set(items)) != len(items)
    ):
        raise ValueError(f"{kind} must be nonempty and unique")
    return items


@dataclass(frozen=True)
class RuleBook:
    clauses: tuple
    clause_state: tuple
    start_clauses: tuple
    links: tuple
    end_clauses: tuple

    def __post_init__(self):
        clauses = _unique(self.clauses, "clauses")
        object.__setattr__(self, "clauses", clauses)
        index = {name: i for i, name in enumerate(clauses)}
        n = len(clauses)
        if len(self.clause_state) != n:
            raise ValueError("every clause needs one bound state")
        object.__setattr__(self, "clause_state", tuple(self.clause_state))

        def clause_set(items, kind):
            items = tuple(items)
            if not items or any(item not in index for item in items) or len(
                set(items)
            ) != len(items):
                raise ValueError(f"{kind} must reference known clauses")
            return tuple(index[name] for name in items)

        starts = clause_set(self.start_clauses, "start clauses")
        ends = clause_set(self.end_clauses, "end clauses")
        object.__setattr__(self, "start_clauses", starts)
        object.__setattr__(self, "end_clauses", ends)

        links = tuple(tuple(pair) for pair in self.links)
        if not links or any(
            len(pair) != 2 or pair[0] not in index or pair[1] not in index
            for pair in links
        ):
            raise ValueError("links must be directed pairs of known clauses")
        encoded = tuple(
            sorted(set((index[a], index[b]) for a, b in links))
        )
        object.__setattr__(self, "links", encoded)
        outgoing = [set() for _ in clauses]
        incoming = [set() for _ in clauses]
        for a, b in encoded:
            outgoing[a].add(b)
            incoming[b].add(a)
        object.__setattr__(
            self, "_outgoing", tuple(frozenset(row) for row in outgoing)
        )
        object.__setattr__(
            self, "_incoming", tuple(frozenset(row) for row in incoming)
        )

    @property
    def size(self):
        return len(self.clauses)

    def state_of(self, clause_id):
        return self.clause_state[clause_id]

    def outgoing(self, clause_id):
        return self._outgoing[clause_id]

    def incoming(self, clause_id):
        return self._incoming[clause_id]
