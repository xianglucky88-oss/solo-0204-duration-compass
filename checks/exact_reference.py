"""Check delivered posteriors against exact rational enumeration."""

import sys
from fractions import Fraction
from math import fsum, isclose

sys.path.insert(0, "/workspace")

from durationcompass import changeover as ch
from durationcompass import revision as rv
from durationcompass.demo import example


def exact(model, readings, sequence, candidates, receipts):
    """Exact rational posterior over (switch, segmentation) for a tiny window."""
    rev = rv.Revision(model, readings)
    binding = rv.bind(rev, sequence)
    registered = {c.version: c.frame for c in candidates}
    approved = []
    for receipt in receipts:
        if receipt.weight is not None:
            approved.append((registered[receipt.version], Fraction(receipt.weight)))
    symbols = {label: i for i, label in enumerate(model.symbols)}
    seq = [None if x is None else symbols[x] for x in sequence]
    terms = []  # (frame, path_ends_set-ish, segment tuples, weight)
    for frame, weight in approved:
        def explore(start, state, prior_prob, path, prob, initial):
            if start == len(seq):
                terms.append((frame, weight * prob, tuple(path), initial))
                return
            for nxt in range(len(model.states)):
                p = prior_prob[nxt]
                if not p:
                    continue
                for length, dur in enumerate(model.durations[nxt], 1):
                    end = start + length
                    if not dur or end > len(seq):
                        continue
                    reading = Fraction(1)
                    for index in range(start, end):
                        if seq[index] is None:
                            continue
                        row = model.emissions[nxt] if index < frame else readings[nxt]
                        reading *= Fraction(row[seq[index]])
                        if not reading:
                            break
                    if not reading:
                        continue
                    explore(
                        end, nxt, model.transition[nxt],
                        path + [(start, end, nxt)], prob * p * dur * reading, initial
                    )
        explore(0, None, model.initial, [], Fraction(1), True)
    total = sum(t[1] for t in terms)
    moments = []
    for frame in [c.frame for c in candidates]:
        mass = sum(t[1] for t in terms if t[0] == frame) / total
        moments.append(mass)
    boundaries = [Fraction(1)]
    for k in range(1, len(seq)):
        mass = sum(
            t[1] for t in terms
            if any(piece[1] == k for piece in t[2])
        ) / total
        boundaries.append(mass)
    boundaries.append(Fraction(1))
    crossing = sum(
        t[1] for t in terms
        if t[0] not in (0, len(seq)) and any(p[0] < t[0] < p[1] for p in t[2])
    ) / total
    joints = []
    for frame in [c.frame for c in candidates]:
        if 0 < frame < len(seq):
            mass = sum(
                t[1] for t in terms
                if t[0] == frame and any(piece[1] == frame for piece in t[2])
            ) / total
        else:
            mass = sum(t[1] for t in terms if t[0] == frame) / total
        joints.append(mass)
    return moments, boundaries, crossing, joints


def compare(a, b, tol=1e-9):
    a, b = float(a), float(b)
    if a == b:
        return True
    if b == 0.0:
        return abs(a) <= 5e-324
    return isclose(a, b, rel_tol=tol, abs_tol=0.0) or abs(a - b) <= 5e-324


def main():
    model = example()
    readings = ((0.2, 0.8), (0.7, 0.3))
    sequence = ("quiet", None, "pulse", "pulse", "quiet")
    candidates = (ch.Candidate(1, "one"), ch.Candidate(3, "three"))
    receipts = (ch.Receipt("one", 0.7), ch.Receipt("three", 2.5))
    binding = rv.bind(rv.Revision(model, readings), sequence)
    window = ch.Window("w", binding, candidates)
    outcome = ch.deliver(ch.prepare(window), receipts)
    want = exact(model, readings, sequence, candidates, receipts)
    for (f, got), target in zip(outcome.moments, want[0]):
        assert compare(got, target), ("moment", f, got, float(target))
    for got, target in zip(outcome.boundaries, want[1]):
        assert compare(got, target), ("boundary", got, float(target))
    assert compare(outcome.crossing, want[2]), ("crossing", outcome.crossing, float(want[2]))
    for (f, got), target in zip(outcome.joint, want[3]):
        assert compare(got, target), ("joint", f, got, float(target))
    print("exact PASS")


if __name__ == "__main__":
    main()
