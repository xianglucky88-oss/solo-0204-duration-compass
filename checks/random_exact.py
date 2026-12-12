"""Randomized exact-rational comparison of delivered posteriors."""

import sys
from fractions import Fraction
from math import isclose
from random import Random

sys.path.insert(0, "/workspace")

from durationcompass import changeover as ch
from durationcompass import revision as rv
from durationcompass.model import Model


def normalized(values):
    total = sum(values)
    return tuple(v / total for v in values)


def random_model(rng):
    n, m = 2, 3
    transition = [
        [0.0 if i == j else rng.randint(1, 4) / 4 for j in range(n)] for i in range(n)
    ]
    durations = tuple(
        normalized([rng.randint(1, 4) for _ in range(rng.randint(1, 3))]) for _ in range(n)
    )
    emissions = tuple(
        normalized([rng.randint(0, 3) for _ in range(m)]) for _ in range(n)
    )
    return Model(
        tuple(f"s{i}" for i in range(n)),
        tuple(f"o{j}" for j in range(m)),
        normalized([rng.random() for _ in range(n)]),
        tuple(normalized(row) for row in transition),
        durations,
        emissions,
    )


def readings_of(model, rng):
    return tuple(
        normalized([rng.random() for _ in range(len(model.symbols))])
        for _ in range(len(model.states))
    )


def exact(model, readings, sequence, frames):
    symbols = {label: i for i, label in enumerate(model.symbols)}
    seq = [None if x is None else symbols[x] for x in sequence]
    terms = []
    for frame in frames:
        def explore(start, prior, path, prob):
            if start == len(seq):
                terms.append((frame, prob, tuple(path)))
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
                    if not reading:
                        continue
                    explore(
                        end,
                        model.transition[state],
                        path + [(start, end)],
                        prob * Fraction(p) * Fraction(dur) * reading,
                    )
        explore(0, [Fraction(x) for x in model.initial], [], Fraction(1))
    per_frame = {frame: Fraction(0) for frame in frames}
    for frame, prob, _ in terms:
        per_frame[frame] += prob
    live = [frame for frame in frames if per_frame[frame]]
    grand = sum(per_frame[frame] for frame in live)
    moments = [per_frame[frame] / grand if grand else Fraction(0) for frame in frames]
    boundaries = [Fraction(1)]
    for k in range(1, len(seq)):
        hit = Fraction(0)
        for frame, prob, path in terms:
            if frame in live and any(e == k for _, e in path):
                hit += prob
        boundaries.append(hit / grand if grand else Fraction(0))
    boundaries.append(Fraction(1))
    cross = Fraction(0)
    for frame, prob, path in terms:
        if frame in live and 0 < frame < len(seq) and any(s < frame < e for s, e in path):
            cross += prob
    cross = cross / grand if grand else Fraction(0)
    joints = []
    coincidence = Fraction(0)
    for frame in frames:
        if 0 < frame < len(seq):
            hit = Fraction(0)
            for term_frame, prob, path in terms:
                if term_frame == frame and any(e == frame for _, e in path):
                    hit += prob
            joints.append(hit / grand if grand else Fraction(0))
            coincidence += hit / grand if grand else Fraction(0)
        else:
            joints.append(per_frame[frame] / grand if grand else Fraction(0))
    return moments, boundaries, cross, bool(live), joints, coincidence


def compare(a, b, tol=1e-9):
    a, b = float(a), float(b)
    if a == b:
        return True
    if b == 0.0:
        return a == 0.0
    return isclose(a, b, rel_tol=tol, abs_tol=0.0)


def main():
    rng = Random(1234)
    for trial in range(60):
        model = random_model(rng)
        readings = readings_of(model, rng)
        length = rng.randint(2, 5)
        sequence = tuple(
            None if rng.random() < 0.25 else model.symbols[rng.randrange(len(model.symbols))]
            for _ in range(length)
        )
        frames = tuple(sorted(rng.sample(range(length + 1), rng.randint(1, min(3, length + 1)))))
        window = ch.Window(
            f"w{trial}",
            rv.bind(rv.Revision(model, readings), sequence),
            tuple(ch.Candidate(f, f"v{f}") for f in frames),
        )
        outcome = ch.deliver(ch.prepare(window), tuple(ch.Receipt(f"v{f}", 1.0) for f in frames))
        want = exact(model, readings, sequence, frames)
        if not want[3]:
            assert outcome.status == ch.UNSUPPORTED, (trial, outcome.status)
            continue
        assert outcome.status == ch.READY, (trial, outcome.status)
        for (frame, got), target in zip(outcome.moments, want[0]):
            assert compare(got, target), (trial, "moment", frame, got, float(target))
        for got, target in zip(outcome.boundaries, want[1]):
            assert compare(got, target), (trial, "boundary", got, float(target))
        assert compare(outcome.crossing, want[2]), (trial, "cross", outcome.crossing, float(want[2]))
        for (frame, got), target in zip(outcome.joint, want[4]):
            assert compare(got, target), (trial, "joint", frame, got, float(target))
        assert compare(outcome.coincidence, want[5]), (
            trial, "coincide", outcome.coincidence, float(want[5])
        )
    print("randomized exact PASS (60 trials)")


if __name__ == "__main__":
    main()
