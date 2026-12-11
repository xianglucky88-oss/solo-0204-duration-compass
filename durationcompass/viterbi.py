"""Find the best complete segmentation with deterministic predecessor tie breaks."""

from .logmath import ZERO
from .segments import ends
from .traceback import recover


def best(prepared):
    entry = [tuple((v, -1) for v in prepared.init)]
    pointers = [()]
    for end in range(1, prepared.length + 1):
        scores, pointer = [], []
        for state in prepared.states:
            choices = (
                (entry[start][state][0] + w, start, entry[start][state][1])
                for start, w in ends(prepared, end, state)
            )
            score, start, previous = max(
                choices, key=lambda x: (x[0], -x[1], -x[2]), default=(ZERO, 0, -1)
            )
            scores.append(score)
            pointer.append((start, previous))
        pointers.append(tuple(pointer))
        entry.append(
            tuple(
                max(
                    ((scores[k] + prepared.trans[k][s], k) for k in prepared.states),
                    key=lambda x: (x[0], -x[1]),
                )
                for s in prepared.states
            )
        )
    final = max(prepared.states, key=lambda s: (scores[s], -s))
    if scores[final] == ZERO:
        raise ValueError("no feasible path")
    return recover(prepared, pointers, final), scores[final]
