"""Calculate the joint score of a user-supplied complete segment sequence."""

from .emission import window
from .logmath import ZERO


def score(prepared, path):
    state_ids = {name: i for i, name in enumerate(prepared.model.states)}
    previous, stop, total = None, 0, 0.0
    for piece in path:
        if (
            piece.start != stop
            or not piece.start < piece.end <= prepared.length
            or piece.state not in state_ids
        ):
            raise ValueError("segments must form a valid ordered cover")
        state = state_ids[piece.state]
        length = piece.end - piece.start
        if length > len(prepared.duration[state]):
            total = ZERO
        else:
            start_weight = (
                prepared.init[state]
                if previous is None
                else prepared.trans[previous][state]
            )
            total += (
                start_weight
                + prepared.duration[state][length - 1]
                + window(prepared.emission[state], piece.start, piece.end)
            )
        previous, stop = state, piece.end
    if stop != prepared.length:
        raise ValueError("incomplete segmentation")
    return total
