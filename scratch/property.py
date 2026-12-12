"""Randomized differential tests: DP allocation vs exhaustive enumeration."""

import random
import sys
from math import fsum, isclose

sys.path.insert(0, "/workspace")

from durationcompass.model import Model
from durationcompass.prepare import build
from durationcompass.rulebook import RuleBook
from durationcompass.ruleinfer import infer as rule_infer, _path_key
from durationcompass.rulecheck import (
    cross_check,
    legal_physical_paths,
    review,
    COMPLETE,
    COMPLETABLE,
    DEAD,
)
from durationcompass.grammar import backward_reach, prefix_clauses
from durationcompass.traceback import Segment


def random_model(rng, states, symbols):
    def row(n):
        vals = [rng.random() + 0.05 for _ in range(n)]
        scale = fsum(vals)
        return tuple(v / scale for v in vals)

    transition = []
    for i in range(states):
        vals = [0.0 if i == j else rng.random() + 0.1 for j in range(states)]
        scale = fsum(vals)
        transition.append(tuple(v / scale for v in vals))
    durations = tuple(row(rng.randint(1, 3)) for _ in range(states))
    emissions = tuple(row(symbols) for _ in range(states))
    initial = row(states)
    return Model(
        tuple(f"s{i}" for i in range(states)),
        tuple(f"x{j}" for j in range(symbols)),
        initial,
        tuple(transition),
        durations,
        emissions,
    )


def random_rule(rng, model):
    # Two clauses per state so physical segments frequently have multiple
    # clause interpretations.
    clauses, clause_state = [], []
    cid = 0
    per_state = {}
    for state in model.states:
        names = []
        for _ in range(2):
            name = f"c{cid}"
            cid += 1
            clauses.append(name)
            clause_state.append(state)
            names.append(name)
        per_state[state] = names
    links = set()
    for left_state in model.states:
        for right_state in model.states:
            if left_state == right_state:
                continue
            for a in per_state[left_state]:
                for b in per_state[right_state]:
                    links.add((a, b))
    # Randomly thin links while keeping the graph potentially non-trivial.
    links = tuple(sorted(pair for pair in links if rng.random() > 0.25))
    start = tuple(per_state[state] for state in model.states)
    start = tuple(c for group in start for c in group if rng.random() > 0.4)
    end = tuple(c for group in per_state.values() for c in group if rng.random() > 0.4)
    if not links or not start or not end:
        return random_rule(rng, model)
    return RuleBook(tuple(clauses), tuple(clause_state), start, links, end)


def random_sequence(rng, model, length):
    return tuple(
        None if rng.random() < 0.25 else rng.choice(model.symbols) for _ in range(length)
    )


def main():
    rng = random.Random(20261212)
    trials = 400
    tie_seen = False
    zero_seen = False
    dead_seen = False
    multi_interp_seen = False
    for trial in range(trials):
        states = rng.randint(2, 3)
        symbols = rng.randint(2, 3)
        model = random_model(rng, states, symbols)
        rule = random_rule(rng, model)
        length = rng.randint(1, 8)
        seq = random_sequence(rng, model, length)
        prepared = build(model, seq)
        result = rule_infer(rule, prepared)
        paths = legal_physical_paths(rule, model, seq, prepared=prepared)

        # Legality agreement.
        assert result.legal == bool(paths), trial
        if not paths:
            assert result.log_mass == float("-inf") and result.mass == 0.0
            zero_seen = True
            cross_check(rule, model, seq)
            continue

        # Mass agreement within 1e-9 relative tolerance; exact zeros stay zero.
        exhaustive_mass = fsum(p for _path, p in paths)
        assert exhaustive_mass > 0
        rel = abs(result.mass - exhaustive_mass) / exhaustive_mass
        assert rel <= 1e-9, (trial, rel)

        # Best path and work-order tie-break (boundaries, then states).
        top = max(p for _path, p in paths)
        expected = min(
            (path for path, p in paths if isclose(p, top, rel_tol=1e-12, abs_tol=1e-12)),
            key=_path_key,
        )
        if sum(1 for _path, p in paths if isclose(p, top, rel_tol=1e-12, abs_tol=1e-12)) > 1:
            tie_seen = True
        assert _path_key(result.path) == _path_key(expected), trial

        # Multiple clause interpretations must not double count. Rebuild the
        # plain model-level enumeration (clause-unaware) and compare physical
        # path sets one-to-one.
        from durationcompass.reference import enumerate_paths

        raw = enumerate_paths(model, seq)
        raw_legal = tuple(
            path for path, _p in raw if _path_key(path) in {_path_key(p) for p, _ in paths}
        )
        assert len(raw_legal) == len(paths), "physical paths must be counted once"
        if any(
            sum(1 for c in range(rule.size) if rule.state_of(c) == seg.state) > 1
            for seg in result.path
        ):
            multi_interp_seen = True

        # Draft classification on every legal prefix of the best path.
        br = backward_reach(rule, prepared)
        for cut in range(1, len(result.path)):
            prefix = result.path[:cut]
            report = review(rule, model, seq, prefix)
            covered = prefix[-1].end
            open_clauses = prefix_clauses(rule, prepared, prefix)
            assert open_clauses is not None
            extendable = any(
                any(nxt in br[covered] for nxt in rule.outgoing(c))
                for c in open_clauses
            )
            assert report.status == (COMPLETABLE if extendable else DEAD)
            if not extendable:
                dead_seen = True

        # Full best path is complete and replays at the original model score.
        full = review(rule, model, seq, result.path)
        assert full.status == COMPLETE and full.legal
        from math import exp, isclose as ic

        assert ic(exp(full.score), top, rel_tol=1e-12, abs_tol=1e-12) or isclose(
            full.score, result.score, rel_tol=1e-12, abs_tol=1e-12
        )

        cross_check(rule, model, seq)

    print(
        "trials", trials,
        "| tie_seen", tie_seen,
        "| zero_seen", zero_seen,
        "| dead_prefix_seen", dead_seen,
        "| multi_interp_seen", multi_interp_seen,
    )


if __name__ == "__main__":
    main()
