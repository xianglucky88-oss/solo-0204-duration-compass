"""Rule-aware exact-end inference over a full observation window.

The clause grammar decides legality while probability mass belongs to
physical segmentations.  A physical state sequence determines one exact set
of reachable clauses, so DP cells are keyed by
``(boundary, last state, reachable clause subset)``.  Every legal physical
segmentation therefore lands in exactly one cell and contributes its model
mass once, however many clause interpretations explain its segments.
Segmentations that no clause sequence can explain never produce a cell.

Mass sums (log-sum-exp) and best-path maxima are tracked on separate tables
so aggregation never contaminates the single-path Viterbi score.
"""

from dataclasses import dataclass
from math import exp, isclose

from .logmath import ZERO, total
from .rulebind import require_bound
from .segments import ends
from .traceback import Segment

# Scores that only differ by floating-point accumulation order are treated as
# the same work-order score when applying the boundary/state tie break.
SCORE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class RuleInference:
    path: object
    score: float
    log_mass: float
    legal: bool

    @property
    def mass(self):
        return 0.0 if self.log_mass == ZERO else exp(self.log_mass)


def _clause_sets(rule, prepared):
    state_ids = {name: i for i, name in enumerate(prepared.model.states)}
    return tuple(
        frozenset(c for c in range(rule.size) if state_ids[rule.state_of(c)] == state)
        for state in prepared.states
    )


def _path_key(path):
    return (
        tuple(segment.end for segment in path),
        tuple(segment.state for segment in path),
    )


def infer(rule, prepared):
    require_bound(rule, prepared.model)
    clauses_for_state = _clause_sets(rule, prepared)
    starts = frozenset(rule.start_clauses)
    endings = frozenset(rule.end_clauses)
    segment_ends = [
        [tuple(ends(prepared, end, state)) for state in prepared.states]
        for end in range(prepared.length + 1)
    ]

    # mass[end][state][subset]: summed log mass of all physical prefixes here.
    mass = [[dict() for _ in prepared.states] for _ in range(prepared.length + 1)]
    # best[end][state][subset]: (top single-path score, winning physical path).
    best = [[dict() for _ in prepared.states] for _ in range(prepared.length + 1)]

    for end in range(1, prepared.length + 1):
        for state in prepared.states:
            own = clauses_for_state[state]
            mass_cell, best_cell = mass[end][state], best[end][state]
            for start, weight in segment_ends[end][state]:
                piece = Segment(start, end, prepared.model.states[state])
                if start == 0:
                    opened = own & starts
                    if not opened:
                        continue
                    value = prepared.init[state] + weight
                    _add_mass(mass_cell, opened, value)
                    _add_best(best_cell, opened, value, (piece,))
                    continue
                for previous in prepared.states:
                    transition = prepared.trans[previous][state]
                    if transition == ZERO:
                        continue
                    for previous_subset, previous_mass in mass[start][previous].items():
                        opened = frozenset(
                            c
                            for c in own
                            if any(c in rule.outgoing(p) for p in previous_subset)
                        )
                        if not opened:
                            continue
                        value = previous_mass + transition + weight
                        _add_mass(mass_cell, opened, value)
                        path_value = (
                            best[start][previous][previous_subset][0]
                            + transition
                            + weight
                        )
                        path = best[start][previous][previous_subset][1] + (piece,)
                        _add_best(best_cell, opened, path_value, path)

    final_subsets = [
        (state, subset)
        for state in prepared.states
        for subset in mass[prepared.length][state]
        if subset & endings
    ]
    if not final_subsets:
        return RuleInference(None, ZERO, ZERO, False)
    log_mass = total(
        mass[prepared.length][state][subset] for state, subset in final_subsets
    )
    top_score = max(
        best[prepared.length][state][subset][0] for state, subset in final_subsets
    )
    winner_path = min(
        (
            best[prepared.length][state][subset][1]
            for state, subset in final_subsets
            if isclose(
                best[prepared.length][state][subset][0],
                top_score,
                rel_tol=SCORE_TOLERANCE,
                abs_tol=SCORE_TOLERANCE,
            )
        ),
        key=_path_key,
    )
    return RuleInference(winner_path, top_score, log_mass, True)


def _add_mass(cell, subset, value):
    stored = cell.get(subset)
    cell[subset] = value if stored is None else total((stored, value))


def _add_best(cell, subset, value, path):
    stored = cell.get(subset)
    if stored is None or value > stored[0] + SCORE_TOLERANCE or (
        isclose(value, stored[0], rel_tol=SCORE_TOLERANCE, abs_tol=SCORE_TOLERANCE)
        and _path_key(path) < _path_key(stored[1])
    ):
        cell[subset] = (value, path)
