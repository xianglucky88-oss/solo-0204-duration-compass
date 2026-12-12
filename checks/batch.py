"""Check batch determinism, status separation and cancellation behaviour."""

import sys
from math import isclose
from random import Random

sys.path.insert(0, "/workspace")

from durationcompass import changeover as ch
from durationcompass import revision as rv
from durationcompass.demo import example
from durationcompass.model import Model


def build(name, sequence, pairs, readings=((0.2, 0.8), (0.7, 0.3)), base=None):
    model = base or example()
    binding = rv.bind(rv.Revision(model, readings), sequence)
    return ch.Window(name, binding, tuple(ch.Candidate(f, v) for f, v in pairs))


def test_determinism():
    w = build("w", ("quiet", None, "pulse", "pulse", "quiet"),
              ((1, "a"), (2, "b"), (3, "c")))
    prep = ch.prepare(w)
    receipts = [ch.Receipt("a", 1.0), ch.Receipt("b", 2.0), ch.Receipt("c", 3.0)]
    baseline = ch.deliver(prep, receipts)
    rng = Random(0)
    for _ in range(20):
        rng.shuffle(receipts)
        assert ch.deliver(prep, receipts) == baseline


def test_batch_and_statuses():
    base = example()
    readings = ((0.2, 0.8), (0.7, 0.3))
    good = build("good", ("quiet", "pulse"), ((0, "g0"), (2, "g2")), readings, base)
    incomplete = build("incomplete", ("quiet", "pulse"), ((0, "i0"), (2, "i2")), readings, base)
    conflicting = build("conflicting", ("quiet", "pulse"), ((0, "c0"), (2, "c2")), readings, base)
    prepared = tuple(ch.prepare(w) for w in (good, incomplete, conflicting))
    grouped = {
        "good": (ch.Receipt("g0", 1.0), ch.Receipt("g2", 1.0)),
        "incomplete": (ch.Receipt("i0", 1.0),),
        "conflicting": (ch.Receipt("c0", 1.0), ch.Receipt("c0", 2.0), ch.Receipt("c2", 1.0)),
    }
    outcomes = ch.batch(prepared, grouped)
    status = {o.window: o.status for o in outcomes}
    assert status == {"good": ch.READY, "incomplete": ch.INCOMPLETE, "conflicting": ch.CONFLICT}


def test_unsupported_restored():
    model = Model(
        ("a", "b"),
        ("quiet", "pulse"),
        (0.5, 0.5),
        ((0, 1), (1, 0)),
        ((0.5, 0.5), (0.5, 0.5)),
        ((0.0, 1.0), (0.0, 1.0)),
    )
    readings = ((0.5, 0.5), (0.5, 0.5))
    w = build("t", ("quiet", "quiet"), ((0, "supported"), (2, "blind")),
              readings, model)
    prep = ch.prepare(w)
    assert prep.supported(0) and not prep.supported(2)
    blocked = ch.deliver(prep, (ch.Receipt("supported", None), ch.Receipt("blind", 1.0)))
    assert blocked.status == ch.UNSUPPORTED
    restored = ch.correct(
        prep,
        (ch.Receipt("supported", None), ch.Receipt("blind", 1.0)),
        (ch.Receipt("fixed", 1.0, correction_of="supported"),),
    )
    assert restored.ready
    assert dict(restored.moments)[0] == 1.0
    assert isclose(sum(m for _, m in restored.moments), 1.0)


def test_linear_archive():
    base = example()
    readings = ((0.2, 0.8), (0.7, 0.3))
    lengths = (20, 200, 2000)
    sizes = []
    for n in lengths:
        w = build(f"n{n}", ("quiet",) * n, ((0, "s"), (n, "e")), readings, base)
        out = ch.deliver(ch.prepare(w), (ch.Receipt("s", 1.0), ch.Receipt("e", 1.0)))
        sizes.append((n, out.byte_size()))
    # byte growth stays within a constant multiple of frame growth
    for (n1, s1), (n2, s2) in zip(sizes, sizes[1:]):
        assert (s2 - s1) / (n2 - n1) < 64, sizes


def main():
    test_determinism()
    test_batch_and_statuses()
    test_unsupported_restored()
    test_linear_archive()
    print("batch PASS")


if __name__ == "__main__":
    main()
