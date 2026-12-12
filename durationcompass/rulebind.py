"""Helpers binding a work-order rule book to a concrete model."""


def unknown_states(rule, model):
    """Return clause states that are not labels of the given model."""
    return tuple(
        state for state in rule.clause_state if state not in set(model.states)
    )


def is_bound(rule, model):
    return not unknown_states(rule, model)


def require_bound(rule, model):
    missing = unknown_states(rule, model)
    if missing:
        raise ValueError(f"rule clauses reference unknown model states: {missing}")
