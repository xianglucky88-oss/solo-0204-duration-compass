"""Boolean clause-grammar reachability over a prepared window.

Reachability tracks which clauses are *open* at every frame boundary.  The
arrays stay boolean on purpose: a physical segment with several clause
interpretations must contribute its model mass only once, so weighting lives
in the rule-aware inference module while this module answers pure legality.
"""

from .emission import window
from .logmath import ZERO
from .rulebind import require_bound
from .segments import ends, starts
from .traceback import Segment


def _clause_sets(rule, prepared):
    require_bound(rule, prepared.model)
    state_ids = {name: i for i, name in enumerate(prepared.model.states)}
    return [
        frozenset(c for c in range(rule.size) if state_ids[rule.state_of(c)] == s)
        for s in prepared.states
    ]


def forward_reach(rule, prepared):
    """Clauses open at each boundary after grammar-legal prefixes."""
    clause_for_state = _clause_sets(rule, prepared)
    reach = [frozenset(rule.start_clauses)]
    for end in range(1, prepared.length + 1):
        open_clauses = set()
        for state in prepared.states:
            candidates = clause_for_state[state]
            if not candidates:
                continue
            for start, _weight in ends(prepared, end, state):
                prior = reach[start]
                if start == 0:
                    open_clauses.update(c for c in candidates if c in prior)
                for clause in candidates:
                    if any(clause in rule.outgoing(previous) for previous in prior):
                        open_clauses.add(clause)
        reach.append(frozenset(open_clauses))
    return tuple(reach)


def backward_reach(rule, prepared):
    """Clauses from which a grammar-legal suffix still covers every frame."""
    clause_for_state = _clause_sets(rule, prepared)
    reach = [None] * (prepared.length + 1)
    reach[prepared.length] = frozenset(rule.end_clauses)
    for start in reversed(range(prepared.length)):
        open_clauses = set()
        for state in prepared.states:
            candidates = clause_for_state[state]
            if not candidates:
                continue
            for end, _weight in starts(prepared, start, state):
                suffix = reach[end]
                for clause in candidates:
                    if end == prepared.length:
                        if clause in suffix:
                            open_clauses.add(clause)
                    elif any(nxt in suffix for nxt in rule.outgoing(clause)):
                        open_clauses.add(clause)
        reach[start] = frozenset(open_clauses)
    return tuple(reach)


def _walk(rule, prepared, path):
    """Return (stop boundary, open clauses) while validating ordered pieces."""
    state_ids = {name: i for i, name in enumerate(prepared.model.states)}
    clause_for_state = _clause_sets(rule, prepared)
    stop = 0
    open_clauses = None
    for index, piece in enumerate(path):
        if (
            not isinstance(piece, Segment)
            or piece.start != stop
            or not piece.start < piece.end <= prepared.length
            or piece.state not in state_ids
            or (index and piece.state == path[index - 1].state)
        ):
            return None
        state = state_ids[piece.state]
        length = piece.end - piece.start
        if length > len(prepared.duration[state]):
            return None
        if (
            prepared.duration[state][length - 1] == ZERO
            or window(prepared.emission[state], piece.start, piece.end) == ZERO
        ):
            return None
        candidates = clause_for_state[state]
        if index == 0:
            allowed = candidates & frozenset(rule.start_clauses)
        else:
            allowed = frozenset(
                c
                for c in candidates
                if any(c in rule.outgoing(p) for p in open_clauses)
            )
        if not allowed:
            return None
        open_clauses = allowed
        stop = piece.end
    return stop, open_clauses


def prefix_clauses(rule, prepared, path):
    """Open clauses after a legal partial cover; ``None`` when illegal."""
    if not path:
        return None
    walked = _walk(rule, prepared, path)
    if walked is None or walked[0] == prepared.length:
        return None
    return walked[1]


def legal_prefix(rule, prepared, path):
    """Validate a partial ordered cover up to its last written boundary."""
    return prefix_clauses(rule, prepared, path) is not None


def legal_path(rule, prepared, path):
    """Validate a fully written complete segment sequence against the rules."""
    if not path:
        return False
    walked = _walk(rule, prepared, path)
    if walked is None:
        return False
    stop, open_clauses = walked
    return stop == prepared.length and bool(
        open_clauses & frozenset(rule.end_clauses)
    )
