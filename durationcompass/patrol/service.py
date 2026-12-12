"""High-level batch entry point for the patrol inspection platform.

A window delivery is the complete derived artifact set for one window:
reconciliation report, fused factors, exact engine answers and the handoff
archive bytes.  The same delivery is produced from any site sharding because
reconciliation is global and order independent.
"""

from dataclasses import dataclass
from typing import Any, Iterable

from .archive import Archive, build_archive
from .engine import Engine, JointEvidence, IntervalAnswer
from .fuse import Fusion, fuse
from .model import PatrolModel
from .receipts import Receipt, Reconciliation, reconcile


@dataclass
class WindowDelivery:
    archive_id: str
    window_id: str
    n: int
    model: PatrolModel
    reconciliation: Reconciliation
    fusion: Fusion
    engine: Engine
    archive: Archive

    @property
    def evidence(self) -> JointEvidence:
        return self.engine.evidence

    @property
    def answers(self) -> tuple[IntervalAnswer, ...]:
        return self.engine.answers

    def answer_map(self) -> dict[tuple[str, int], IntervalAnswer]:
        return {answer.key: answer for answer in self.answers}


def deliver_window(
    model: PatrolModel,
    window_id: str,
    frames: int,
    receipts_or_shards: Iterable[Any],
    *,
    archive_id: str | None = None,
) -> WindowDelivery:
    """Reconcile one window's sharded receipts and build its archive.

    ``receipts_or_shards`` is either a flat iterable of :class:`Receipt` /
    receipt mappings or an iterable of site shards (each an iterable of
    receipts).
    """
    reconciliation = reconcile(receipts_or_shards, model, window_id, frames)
    fusion = fuse(model, reconciliation)
    engine = Engine(fusion)
    aid = archive_id or f"archive-{window_id}"
    archive = build_archive(
        archive_id=aid,
        model=model,
        reconciliation=reconciliation,
        fusion=fusion,
        answers=engine.answers,
        log_evidence=engine.log_mass,
    )
    return WindowDelivery(
        archive_id=aid,
        window_id=window_id,
        n=frames,
        model=model,
        reconciliation=reconciliation,
        fusion=fusion,
        engine=engine,
        archive=archive,
    )


def deliver_batch(
    model: PatrolModel,
    windows: Iterable[dict[str, Any]],
) -> tuple[WindowDelivery, ...]:
    """Batch entry: each spec is ``{"window_id", "frames", "receipts"}``."""
    return tuple(
        deliver_window(
            model,
            spec["window_id"],
            int(spec["frames"]),
            spec["receipts"],
            archive_id=spec.get("archive_id"),
        )
        for spec in windows
    )
