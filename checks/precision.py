"""Measure relative error of delivered posteriors against the 1e-9 requirement."""

import sys
from fractions import Fraction
from math import isclose
from random import Random

sys.path.insert(0, "/workspace")

from durationcompass import changeover as ch
from durationcompass import revision as rv
from durationcompass.model import Model


def norm(v):
    s = sum(v)
    if not s:
        v = [1] * len(v)
        s = len(v)
    return tuple(x / s for x in v)


def random_model(rng):
    n, m = 2, 3
    transition = [[0.0 if i == j else rng.randint(1, 4) / 4 for j in range(n)] for i in range(n)]
    durations = tuple(norm([rng.randint(1, 4) for _ in range(rng.randint(1, 3))]) for _ in range(n))
    emissions = tuple(norm([rng.randint(0, 3) for _ in range(m)]) for _ in range(n))
    return Model(
        tuple(f"s{i}" for i in range(n)), tuple(f"o{j}" for j in range(m)),
        norm([rng.random() for _ in range(n)]),
        tuple(norm(r) for r in transition), durations, emissions,
    )


def exact_moments(model, readings, sequence, frames):
    symbols = {label: i for i, label in enumerate(model.symbols)}
    seq = [None if x is None else symbols[x] for x in sequence]
    per = {frame: Fraction(0) for frame in frames}
    for frame in frames:
        def explore(start, prior, prob):
            if start == len(seq):
                per[frame] += prob
                return
            for state, p in enumerate(prior):
                if not p:
                    continue
                for length, dur in enumerate(model.durations[state], 1):
                    end = start + length
                    if not dur or end > len(seq):
                        continue
                    reading = Fraction(1)
                    for index in range(start, end):
                        if seq[index] is None:
                            continue
                        row = model.emissions[state] if index < frame else readings[state]
                        reading *= Fraction(row[seq[index]])
                    if reading:
                        explore(end, model.transition[state], prob * Fraction(p) * Fraction(dur) * reading)
        explore(0, [Fraction(x) for x in model.initial], Fraction(1))
    live = [f for f in frames if per[f]]
    grand = sum(per[f] for f in live)
    return per, live, grand


def main():
    rng = Random(99)
    checked = 0
    worst = 0.0
    for _ in range(200):
        model = random_model(rng)
        readings = tuple(norm([rng.random() for _ in range(len(model.symbols))]) for _ in range(len(model.states)))
        length = rng.randint(3, 6)
        sequence = tuple(None if rng.random() < 0.2 else model.symbols[rng.randrange(len(model.symbols))] for _ in range(length))
        count = rng.randint(2, 3)
        frames = tuple(sorted(rng.sample(range(1, length), min(count, length - 1))))
        window = ch.Window(
            "w", rv.bind(rv.Revision(model, readings), sequence),
            tuple(ch.Candidate(f, f"v{f}") for f in frames),
        )
        receipts = tuple((f, rng.uniform(0.1, 5)) for f in frames)
        outcome = ch.deliver(ch.prepare(window), tuple(ch.Receipt(f"v{f}", w) for f, w in receipts))
        weight = dict(receipts)
        per, live, _ = exact_moments(model, readings, sequence, frames)
        grand = sum(weight[f] * per[f] for f in live)
        if not live:
            assert outcome.status == ch.UNSUPPORTED
            continue
        targets = [weight[f] * per[f] / grand for f in frames]
        got = [m for _, m in outcome.moments]
        for a, b in zip(got, targets):
            if b == 0:
                continue
            rel = abs(float(a) - float(b)) / abs(float(b))
            worst = max(worst, rel)
            assert rel <= 1e-9, (rel, float(a), float(b))
            checked += 1
    print(f"precision PASS ({checked} nonzero posteriors, worst rel {worst:.2e})")


if __name__ == "__main__":
    main()
