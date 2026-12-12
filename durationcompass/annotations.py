"""Register confirmed window-local integer frame boundaries and audit them.

An annotation names an identity and carries interior integer frame boundaries
inside one observation window. Adjacent segments must keep distinct states, so a
window can host at most ``length - 1`` confirmed boundaries; beyond that the
annotations contradict each other. A window whose confirmed boundaries leave no
legal segmentation under the current model is unpublishable. In either case the
affected batch is refused and the window plus the annotation identities at fault
are reported through :class:`AnnotationError`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Annotation:
    name: str
    boundaries: tuple

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("annotation identity must be a nonempty string")
        object.__setattr__(self, "boundaries", tuple(self.boundaries))


@dataclass(frozen=True)
class Fault(Exception):
    window: int
    names: tuple
    reason: str

    def __str__(self):
        names = list(self.names)
        return f"window {self.window} annotations {names}: {self.reason}"


class AnnotationError(ValueError):
    """Raised when annotations contradict or leave a window without a legal split."""

    def __init__(self, faults):
        self.faults = tuple(faults)
        detail = "; ".join(
            f"window {fault.window} annotations {list(fault.names)}: {fault.reason}"
            for fault in self.faults
        )
        super().__init__(
            "annotation batch rejected: " + detail
            if detail
            else "annotation batch rejected"
        )


def _as_annotation(item):
    if isinstance(item, Annotation):
        return item
    if isinstance(item, dict):
        return Annotation(str(item["name"]), tuple(item["boundaries"]))
    name, boundaries = item
    return Annotation(str(name), tuple(boundaries))


def _entries(value):
    """Accept one annotation or an iterable of annotations for one window."""
    if isinstance(value, (Annotation, dict)):
        return (value,)
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], str)
        and not isinstance(value[1], str)
    ):
        return (value,)
    return tuple(value)


def interior(annotation, length):
    """Distinct interior boundaries of one annotation, ascending, validated.

    Frame indices ``0`` and ``length`` are already forced by the exact-end
    window, so they carry no interior information and are dropped. Repeated
    interior boundaries inside one annotation are idempotent.
    """
    values = set()
    for boundary in annotation.boundaries:
        if isinstance(boundary, bool) or not isinstance(boundary, int):
            raise Fault(
                None, (annotation.name,), "boundary must be an integer frame index"
            )
        if not 0 <= boundary <= length:
            raise Fault(
                None,
                (annotation.name,),
                f"boundary {boundary} falls outside the {length}-frame window",
            )
        if boundary not in (0, length):
            values.add(boundary)
    return tuple(sorted(values))


def _window_entries(annotations, window):
    return tuple(_as_annotation(item) for item in _entries((annotations or {}).get(window, ())))


def admit(model, sequences, annotations):
    """Resolve a batch into per-window boundaries and structural faults.

    ``annotations`` maps a window index to one annotation or a sequence of
    annotations for that window. Every window's confirmed boundaries are unioned
    across its annotations. Returns ``(sequences, per_window_boundaries,
    faults)``; any fault means the whole batch is refused.

    Contradictions are reported with the identity of the annotation(s) that
    disagree: an annotation carrying a frame index outside the window, two
    annotations that claim the *same* identity but carry different boundaries,
    or a window whose confirmed boundaries leave no legal split.
    """
    sequences = tuple(tuple(sequence) for sequence in sequences)
    if not sequences:
        raise ValueError("annotation training needs observation windows")

    grouped, faults = {}, []
    for window, value in (annotations or {}).items():
        if isinstance(window, bool) or not isinstance(window, int):
            faults.append(
                Fault(-1, (), f"annotation key {window!r} is not a window index")
            )
            continue
        if not 0 <= window < len(sequences):
            faults.append(Fault(window, (), "annotation window outside the batch"))
            continue
        try:
            grouped[window] = tuple(_as_annotation(item) for item in _entries(value))
        except (TypeError, ValueError) as exc:
            faults.append(Fault(window, (), f"malformed annotation entry: {exc}"))
    if faults:
        return sequences, tuple(() for _ in sequences), tuple(faults)

    per_window = []
    for window, sequence in enumerate(sequences):
        annotations_here = grouped.get(window, ())
        names, claims = [], {}
        try:
            for annotation in annotations_here:
                names.append(annotation.name)
                boundaries = interior(annotation, len(sequence))
                if annotation.name in claims and claims[annotation.name] != boundaries:
                    raise Fault(
                        window,
                        (annotation.name,),
                        "the same annotation identity is registered twice with "
                        f"different boundaries {list(claims[annotation.name])} vs "
                        f"{list(boundaries)}",
                    )
                claims[annotation.name] = boundaries
        except Fault as fault:
            faults.append(Fault(window, fault.names, fault.reason))
            per_window.append(())
            continue
        ordered = tuple(sorted(set().union(*claims.values()))) if claims else ()
        if len(ordered) > max(len(sequence) - 1, 0):
            faults.append(
                Fault(
                    window,
                    tuple(names),
                    f"{len(ordered)} boundaries exceed the "
                    f"{max(len(sequence) - 1, 0)} state changes available in this window",
                )
            )
            per_window.append(())
            continue
        per_window.append(ordered)
    return sequences, tuple(per_window), tuple(faults)


def unpublishable(model, sequences, per_window, annotations):
    """Return faults for every window lacking a positive-probability segmentation."""
    from .likelihood import analyze
    from .logmath import ZERO

    faults = []
    for window, (sequence, boundaries) in enumerate(zip(sequences, per_window)):
        if analyze(model, sequence, boundaries).log_mass != ZERO:
            continue
        try:
            names = tuple(
                annotation.name for annotation in _window_entries(annotations, window)
            )
        except (TypeError, ValueError):
            names = ()
        faults.append(
            Fault(
                window,
                names,
                "no legal segmentation satisfies the readings and annotations",
            )
        )
    return tuple(faults)
