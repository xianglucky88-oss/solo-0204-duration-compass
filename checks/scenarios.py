"""Cover crossing, coincident events, unsupported windows and correction recovery."""

import sys
from math import isclose

sys.path.insert(0, "/workspace")

from durationcompass import changeover as ch
from durationcompass import revision as rv
from durationcompass.demo import example
from durationcompass.model import Model


def tiny():
    """Old rule cannot read 'quiet' at all; the new rule can."""
    return Model(
        ("a", "b"),
        ("quiet", "pulse"),
        (0.5, 0.5),
        ((0, 1), (1, 0)),
        ((0.5, 0.5), (0.5, 0.5)),
        ((0.0, 1.0), (0.0, 1.0)),
    )


def window(model, readings, sequence, pairs, name="w"):
    binding = rv.bind(rv.Revision(model, readings), sequence)
    return ch.Window(name, binding, tuple(ch.Candidate(f, v) for f, v in pairs))


def test_crossing_and_coincident():
    model = example()
    readings = ((0.2, 0.8), (0.7, 0.3))
    w = window(model, readings, ("quiet", None, "pulse", "pulse", "quiet"),
               ((1, "one"), (2, "two")))
    out = ch.deliver(ch.prepare(w), (ch.Receipt("one", 1.0), ch.Receipt("two", 1.0)))
    assert out.ready
    # crossing mass is a positive posterior for a segment spanning the switch
    assert out.crossing > 0
    # joint at a registered frame is moment * conditional boundary at that frame
    prep = ch.prepare(w)
    from durationcompass.revision import positive

    for index, (frame, mass) in enumerate(out.moments):
        if 0 < frame < w.length:
            edges = [positive(x) for x in prep.boundaries[index]]
            expected = mass * edges[frame]
            assert isclose(out.joint[index][1], expected, rel_tol=1e-12)
    # two event types coincide: changeover at frame and boundary at same frame
    assert any(0 < f < w.length and j > 0 for f, j in out.joint)


def test_unsupported_then_correction():
    model = tiny()
    readings = ((0.5, 0.5), (0.5, 0.5))
    sequence = ("quiet", "quiet")
    w = window(model, readings, sequence, ((1, "late"), (2, "end")), name="t")
    prep = ch.prepare(w)
    # both approved candidates make the window infeasible under the old rule
    unsupported = ch.deliver(prep, (ch.Receipt("late", 1.0), ch.Receipt("end", 1.0)))
    assert unsupported.status == ch.UNSUPPORTED, unsupported
    assert not unsupported.ready
    # candidate on frame 0 is registered but initially excluded
    w0 = window(model, readings, sequence,
                ((0, "start"), (1, "late"), (2, "end")), name="t")
    prep0 = ch.prepare(w0)
    excluded = ch.deliver(
        prep0,
        (ch.Receipt("start", None), ch.Receipt("late", 1.0), ch.Receipt("end", 1.0)),
    )
    assert excluded.status == ch.UNSUPPORTED
    # a correction turns the supported-but-excluded candidate into an approval
    recovered = ch.correct(
        prep0,
        (ch.Receipt("start", None), ch.Receipt("late", 1.0), ch.Receipt("end", 1.0)),
        (ch.Receipt("start2", 3.0, correction_of="start"),),
    )
    assert recovered.ready, recovered
    assert dict(recovered.moments)["start" if False else 0] == 1.0
    assert sum(m for _, m in recovered.moments) == 1.0


def test_conflict_incomplete():
    model = example()
    readings = ((0.2, 0.8), (0.7, 0.3))
    w = window(model, readings, ("quiet", "pulse"), ((0, "a"), (2, "b")))
    prep = ch.prepare(w)
    conflict = ch.deliver(prep, (ch.Receipt("a", 1.0), ch.Receipt("a", 2.0)))
    assert conflict.status == ch.CONFLICT
    incomplete = ch.deliver(prep, (ch.Receipt("a", 1.0),))
    assert incomplete.status == ch.INCOMPLETE
    # resending identical content counts once
    once = ch.deliver(prep, (ch.Receipt("a", 1.0), ch.Receipt("a", 1.0), ch.Receipt("b", 2.0)))
    assert once.ready


def main():
    test_crossing_and_coincident()
    test_unsupported_then_correction()
    test_conflict_incomplete()
    print("scenarios PASS")


if __name__ == "__main__":
    main()
