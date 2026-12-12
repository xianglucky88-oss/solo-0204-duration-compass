"""Infer where a reading-rule revision takes effect and where segments end."""

from dataclasses import dataclass
from math import exp, log, ulp

from .emission import window
from .logmath import ZERO, total
from .model import Model
from .prepare import build
from .weights import normalized

TINY = ulp(0.0)


def positive(delta):
    """Exponentiate a finite log mass, keeping representable positive support."""
    if delta == ZERO:
        return 0.0
    value = exp(delta)
    return value if value else TINY


@dataclass(frozen=True)
class Revision:
    """A fixed model whose conditional readings are replaced by a new rule."""

    model: Model
    readings: tuple

    def __post_init__(self):
        rows = tuple(tuple(normalized(row)) for row in self.readings)
        if len(rows) != len(self.model.states) or any(
            len(row) != len(self.model.symbols) for row in rows
        ):
            raise ValueError("revised readings must match the model shape")
        object.__setattr__(self, "readings", rows)


@dataclass(frozen=True)
class Binding:
    """Observations bound against both the old and the revised readings."""

    revision: Revision
    sequence: tuple
    init: tuple
    trans: tuple
    duration: tuple
    old: tuple
    new: tuple

    @property
    def length(self):
        return len(self.sequence)

    @property
    def states(self):
        return range(len(self.revision.model.states))


def bind(revision, observations):
    if not isinstance(revision, Revision):
        raise TypeError("bind needs a Revision")
    old = build(revision.model, observations)
    model = revision.model
    revised = Model(
        model.states,
        model.symbols,
        model.initial,
        model.transition,
        model.durations,
        revision.readings,
    )
    new = build(revised, observations)
    return Binding(
        revision,
        old.sequence,
        old.init,
        old.trans,
        old.duration,
        old.emission,
        new.emission,
    )


def reading(binding, state, start, end, switch):
    """Log reading mass of frames [start, end) with the rule switch at `switch`."""
    if type(switch) is not int or not 0 <= switch <= binding.length:
        raise ValueError("changeover boundary must be an integer inside the window")
    if end <= switch:
        return window(binding.old[state], start, end)
    if switch <= start:
        return window(binding.new[state], start, end)
    before = window(binding.old[state], start, switch)
    after = window(binding.new[state], switch, end)
    if before == ZERO or after == ZERO:
        return ZERO
    return before + after


def starts(binding, start, state, switch):
    """Yield (end, log weight) for a segment beginning at `start`."""
    stop = min(len(binding.duration[state]), binding.length - start)
    for length, prior in enumerate(binding.duration[state][:stop], 1):
        end = start + length
        score = prior + reading(binding, state, start, end, switch)
        if score != ZERO:
            yield end, score


def ends(binding, end, state, switch):
    """Yield (start, log weight) for a segment ending at `end`."""
    for length, prior in enumerate(binding.duration[state][:end], 1):
        start = end - length
        score = prior + reading(binding, state, start, end, switch)
        if score != ZERO:
            yield start, score


@dataclass(frozen=True)
class Messages:
    """Prefix, suffix and evidence messages for one fixed changeover boundary."""

    binding: Binding
    switch: int
    enter: tuple
    finish: tuple
    next_state: tuple
    after: tuple
    log_mass: float

    @property
    def length(self):
        return self.binding.length

    @property
    def states(self):
        return self.binding.states

    def segments(self):
        if self.log_mass == ZERO:
            raise ValueError("changeover window has no feasible segmentation")
        p = self.binding
        for start in range(p.length):
            for state in p.states:
                for end, weight in starts(p, start, state, self.switch):
                    mass = self.enter[start][state] + weight + self.after[end][state]
                    if mass != ZERO:
                        yield start, end, state, positive(mass - self.log_mass)

    def log_boundaries(self):
        """Log posterior that some segment ends at each original frame boundary."""
        if self.log_mass == ZERO:
            raise ValueError("changeover window has no feasible segmentation")
        p = self.binding
        edges = [0.0] + [ZERO] * (self.length - 1) + [0.0]
        for k in range(1, self.length):
            terms = [
                self.finish[k][i] + p.trans[i][j] + self.next_state[k][j]
                for i in p.states
                for j in p.states
                if i != j
            ]
            mass = total(terms)
            edges[k] = mass - self.log_mass if mass != ZERO else ZERO
        return tuple(edges)

    def log_crossing(self):
        """Log posterior mass of a segment that straddles the changeover frame."""
        if self.log_mass == ZERO:
            raise ValueError("changeover window has no feasible segmentation")
        if not 0 < self.switch < self.length:
            return ZERO
        p = self.binding
        terms = []
        for start in range(self.switch):
            for state in p.states:
                for end, weight in starts(p, start, state, self.switch):
                    if end > self.switch:
                        mass = self.enter[start][state] + weight + self.after[end][state]
                        if mass != ZERO:
                            terms.append(mass - self.log_mass)
        return total(terms)


def messages(binding, switch):
    """Compute forwards/backwards and evidence for one changeover boundary."""
    if type(switch) is not int or not 0 <= switch <= binding.length:
        raise ValueError("changeover boundary must be an integer inside the window")
    enter = [binding.init]
    finish = [tuple(ZERO for _ in binding.states)]
    for end in range(1, binding.length + 1):
        mass = tuple(
            total(enter[start][s] + weight for start, weight in ends(binding, end, s, switch))
            for s in binding.states
        )
        finish.append(mass)
        enter.append(
            tuple(
                total(mass[k] + binding.trans[k][s] for k in binding.states)
                for s in binding.states
            )
        )

    next_state = [None] * (binding.length + 1)
    after = [None] * (binding.length + 1)
    after[-1] = tuple(0.0 for _ in binding.states)
    for start in reversed(range(binding.length)):
        mass = tuple(
            total(weight + after[end][s] for end, weight in starts(binding, start, s, switch))
            for s in binding.states
        )
        next_state[start] = mass
        after[start] = tuple(
            total(binding.trans[k][s] + mass[s] for s in binding.states)
            for k in binding.states
        )

    log_mass = total(finish[-1])
    checked = total(a + b for a, b in zip(binding.init, next_state[0]))
    if log_mass != checked and abs(log_mass - checked) > 2e-12 * max(1.0, abs(log_mass)):
        raise ArithmeticError("prefix and suffix likelihood disagree")
    return Messages(
        binding, switch, tuple(enter), tuple(finish), tuple(next_state), tuple(after), log_mass
    )


def enumerate_paths(binding, switch, limit=100000):
    """Enumerate every complete switched path for one fixed changeover boundary."""
    from .traceback import Segment

    if not binding.length or binding.length > 12 or limit < 1:
        raise ValueError("reference requires a bounded nonempty sequence")
    if type(switch) is not int or not 0 <= switch <= binding.length:
        raise ValueError("changeover boundary must be an integer inside the window")
    model = binding.revision.model
    output = []
    examined = 0

    def explore(start, prior, path, score):
        nonlocal examined
        examined += 1
        if examined > limit:
            raise ValueError("reference path limit exceeded")
        if start == binding.length:
            output.append((path, score))
            return
        for state, probability in enumerate(prior):
            if not probability:
                continue
            for length, weight in enumerate(model.durations[state], 1):
                end = start + length
                if not weight or end > binding.length:
                    continue
                piece = reading(binding, state, start, end, switch)
                if piece == ZERO:
                    continue
                explore(
                    end,
                    model.transition[state],
                    path + (Segment(start, end, model.states[state]),),
                    score + log(probability) + log(weight) + piece,
                )

    explore(0, model.initial, (), 0.0)
    return tuple(output)


def enumerated(binding, switch, limit=100000):
    """Exhaustively derive log evidence and boundary posteriors for one switch."""
    paths = enumerate_paths(binding, switch, limit)
    if not paths:
        return ZERO, tuple([0.0] + [ZERO] * (binding.length - 1) + [0.0]) if binding.length else ()
    log_mass = total(score for _, score in paths)
    edges = [0.0] + [ZERO] * (binding.length - 1) + [0.0]
    for k in range(1, binding.length):
        terms = [score for path, score in paths if any(piece.end == k for piece in path)]
        if terms:
            edges[k] = total(terms) - log_mass
    return log_mass, tuple(edges)
