"""Cross-check changeover delivery against exhaustive enumeration."""

import sys
from math import exp, fsum

sys.path.insert(0, "/workspace")

from durationcompass import changeover as ch
from durationcompass import revision as rv
from durationcompass.demo import example


def fused(model, readings, sequence, candidates, receipts):
    rev = rv.Revision(model, readings)
    binding = rv.bind(rev, sequence)
    window = ch.Window("w", binding, tuple(ch.Candidate(f, v) for f, v in candidates))
    return window, ch.deliver(ch.prepare(window), receipts)


def enumerated_mix(binding, approved):
    """Weighted exhaustive mixture: moment mass, boundary posterior, crossing mass."""
    total_mass = 0.0
    per_switch = []
    for frame, weight in approved:
        paths = rv.enumerate_paths(binding, frame)
        mass = fsum(exp(score) for _, score in paths)
        per_switch.append((frame, weight, paths, mass))
        total_mass += weight * mass
    moments = []
    for frame, weight, _, mass in per_switch:
        moments.append((frame, weight * mass / total_mass))
    length = binding.length
    boundaries = [1.0]
    for k in range(1, length):
        acc = 0.0
        for frame, weight, paths, mass in per_switch:
            hit = fsum(exp(s) for path, s in paths if any(p.end == k for p in path))
            acc += weight * hit
        boundaries.append(acc / total_mass)
    boundaries.append(1.0)
    crossing = 0.0
    for frame, weight, paths, mass in per_switch:
        if not 0 < frame < length:
            continue
        span = fsum(
            exp(s) for path, s in paths if any(p.start < frame < p.end for p in path)
        )
        crossing += weight * span
    crossing /= total_mass
    joints = []
    for frame, weight, paths, mass in per_switch:
        if 0 < frame < length:
            hit = fsum(exp(s) for path, s in paths if any(p.end == frame for p in path))
            joints.append((frame, weight * hit / total_mass))
        else:
            joints.append((frame, weight * mass / total_mass))
    return moments, tuple(boundaries), crossing, tuple(joints)


def close(a, b, tol=1e-9):
    if a == b:
        return True
    return abs(a - b) <= tol * max(abs(a), abs(b))


def main():
    model = example()
    readings = ((0.2, 0.8), (0.7, 0.3))
    sequence = ("quiet", None, "pulse", "pulse", "quiet")
    candidates = ((1, "one"), (3, "three"))
    receipts = (ch.Receipt("one", 0.7), ch.Receipt("three", 2.5))
    window, outcome = fused(model, readings, sequence, candidates, receipts)
    assert outcome.ready
    expected = enumerated_mix(
        window.binding, ((1, 0.7), (3, 2.5))
    )
    assert close(sum(m for _, m in outcome.moments), 1.0)
    for (f, got), (ef, want) in zip(outcome.moments, expected[0]):
        assert f == ef and close(got, want), (f, got, want)
    for got, want in zip(outcome.boundaries, expected[1]):
        assert close(got, want), (got, want)
    assert close(outcome.crossing, expected[2]), (outcome.crossing, expected[2])
    for (frame, got), (ef, want) in zip(outcome.joint, expected[3]):
        assert frame == ef and close(got, want), (frame, got, want)
    print("mixture PASS")


if __name__ == "__main__":
    main()
