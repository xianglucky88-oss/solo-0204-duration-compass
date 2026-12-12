"""Exercise receipt-chain resolution rules."""

import sys

sys.path.insert(0, "/workspace")

from durationcompass import changeover as ch
from durationcompass import revision as rv
from durationcompass.demo import example


def window(pairs, sequence=("quiet", "pulse")):
    model = example()
    readings = ((0.2, 0.8), (0.7, 0.3))
    binding = rv.bind(rv.Revision(model, readings), sequence)
    return ch.Window("w", binding, tuple(ch.Candidate(f, v) for f, v in pairs))


def status(out):
    return out.status


def main():
    w = window(((0, "a"), (2, "b")))
    prep = ch.prepare(w)

    # explicit exclusion at both frames leaves nothing supported
    assert status(ch.deliver(prep, (ch.Receipt("a", None), ch.Receipt("b", None)))) == ch.UNSUPPORTED
    # one exclusion plus one approval is ready with all mass on the approval
    out = ch.deliver(prep, (ch.Receipt("a", None), ch.Receipt("b", 2.0)))
    assert out.ready and out.moments[0][1] == 0.0 and out.moments[1][1] == 1.0

    # correction replaces an exclusion with an approval
    out = ch.deliver(
        prep,
        (ch.Receipt("a", None), ch.Receipt("b", 1.0), ch.Receipt("a2", 4.0, correction_of="a")),
    )
    assert out.ready and abs(sum(m for _, m in out.moments) - 1) < 1e-12
    assert dict(out.moments)[0] > 0

    # correction of an approval changes its weight
    out = ch.deliver(
        prep,
        (ch.Receipt("a", 1.0), ch.Receipt("b", 1.0), ch.Receipt("a2", 9.0, correction_of="a")),
    )
    assert out.ready
    # only the tip a2 is active at frame 0, so its weight dominates
    assert dict(out.moments)[0] > 0.5

    # conflicting resend of a corrected version is a conflict
    out = ch.deliver(
        prep,
        (
            ch.Receipt("a", 1.0),
            ch.Receipt("b", 1.0),
            ch.Receipt("a2", 9.0, correction_of="a"),
            ch.Receipt("a2", 3.0, correction_of="a"),
        ),
    )
    assert status(out) == ch.CONFLICT

    # identical resend counts once
    out = ch.deliver(
        prep,
        (
            ch.Receipt("a", 1.0),
            ch.Receipt("a", 1.0),
            ch.Receipt("b", 1.0),
        ),
    )
    assert out.ready

    # correction chain to unknown version
    out = ch.deliver(prep, (ch.Receipt("a", 1.0), ch.Receipt("b", 1.0), ch.Receipt("z", 1.0, correction_of="nope")))
    assert status(out) == ch.CONFLICT

    # two independent tips on one frame conflicts
    out = ch.deliver(
        prep,
        (
            ch.Receipt("a", 1.0),
            ch.Receipt("b", 1.0),
            ch.Receipt("a2", 2.0, correction_of="a"),
            ch.Receipt("a3", 3.0, correction_of="a"),
        ),
    )
    assert status(out) == ch.CONFLICT

    # chain a -> a2 -> a3 is a single tip and resolves
    out = ch.deliver(
        prep,
        (
            ch.Receipt("a", 1.0),
            ch.Receipt("b", 1.0),
            ch.Receipt("a2", 2.0, correction_of="a"),
            ch.Receipt("a3", 3.0, correction_of="a2"),
        ),
    )
    assert out.ready, out

    # a correction version inherits its target's frame even if its name is unrelated
    w2 = window(((0, "a"), (1, "b"), (2, "c")))
    prep2 = ch.prepare(w2)
    out = ch.deliver(
        prep2,
        (
            ch.Receipt("a", 1.0),
            ch.Receipt("b", 1.0),
            ch.Receipt("c", 1.0),
            ch.Receipt("later", 1.0, correction_of="a"),
        ),
    )
    assert out.ready, out

    # a registered version that corrects a candidate on another frame conflicts
    out = ch.deliver(
        prep2,
        (
            ch.Receipt("a", 1.0),
            ch.Receipt("b", 1.0, correction_of="a"),
            ch.Receipt("c", 1.0),
        ),
    )
    assert status(out) == ch.CONFLICT

    print("receipts PASS")


if __name__ == "__main__":
    main()
