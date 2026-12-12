"""Work-order driven byte quotas for fresh acceptance query endpoints.

The archive itself grows linearly with the window frame count once the model,
maximum segment length and channel count are fixed.  A single acceptance query,
however, starts from a brand-new query endpoint holding only the query
conditions and the archive id; the total number of bytes the archive interface
hands to that endpoint (including any prefetch) must stay within the work-order
quota, which may grow at most logarithmically with the window length.

The concrete limit is supplied by the work order.  Supported shapes::

    {"quota": {"kind": "log2_bits", "base_bytes": 256,
               "per_bit_bytes": 64, "floor_bytes": 1024}}

    {"quota": {"kind": "formula", "expression": "1024 + 128 * n.bit_length()"}}
    {"quota": {"kind": "fixed", "bytes": 4096}}
    {"quota_bytes": 8192}
"""

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class WorkOrder:
    work_order_id: str = "default"
    quota_spec: Mapping[str, Any] | None = None
    tolerance_rel: float = 1e-9
    tolerance_abs: float = 1e-12
    subnormal_ulp: int = 1
    archive_linear_factor: float = 1.0
    raw: Mapping[str, Any] | None = None

    def quota_bytes(self, frames: int) -> int:
        spec: Mapping[str, Any] = self.quota_spec or {
            "kind": "log2_bits",
            "base_bytes": 64,
            "per_bit_bytes": 96,
            "floor_bytes": 1024,
        }
        kind = spec.get("kind", "log2_bits")
        if kind == "fixed":
            return int(spec["bytes"])
        if kind == "log2":
            # ceil(log2(n+1)) style growth expressed via bit length.
            bits = max(1, int(frames).bit_length())
            return int(
                spec.get("floor_bytes", 0)
                + spec.get("base_bytes", 0)
                + spec.get("per_bit_bytes", 0) * bits
            )
        if kind == "log2_bits":
            bits = max(1, int(frames).bit_length())
            return int(
                spec.get("floor_bytes", 0)
                + spec.get("base_bytes", 0)
                + spec.get("per_bit_bytes", 0) * bits
            )
        if kind == "formula":
            # Restricted evaluation namespace; work orders are trusted local
            # acceptance artifacts.
            allowed = {"n": int(frames), "log2": lambda x: x.bit_length()}
            return int(eval(spec["expression"], {"__builtins__": {}}, allowed))  # noqa: S307
        raise ValueError(f"unknown quota kind {kind!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkOrder":
        quota = data.get("quota")
        if quota is None:
            for key in (
                "quota_bytes", "max_query_bytes", "query_quota_bytes",
                "byte_quota", "max_bytes_per_query", "quota_limit_bytes",
            ):
                if key in data:
                    quota = {"kind": "fixed", "bytes": int(data[key])}
                    break
        if quota is None and "quota_formula" in data:
            quota = {"kind": "formula", "expression": str(data["quota_formula"])}
        return cls(
            work_order_id=str(data.get("work_order_id", "work-order")),
            quota_spec=quota,
            tolerance_rel=float(data.get("tolerance_rel", 1e-9)),
            tolerance_abs=float(data.get("tolerance_abs", 1e-12)),
            subnormal_ulp=int(data.get("subnormal_ulp", 1)),
            archive_linear_factor=float(data.get("archive_linear_factor", 1.0)),
            raw=data,
        )


DEFAULT_WORK_ORDER = WorkOrder(
    work_order_id="WO-DEFAULT-LOG-QUOTA",
    quota_spec={
        "kind": "log2_bits",
        "base_bytes": 64,
        "per_bit_bytes": 96,
        "floor_bytes": 1024,
    },
)

EXAMPLE_WORK_ORDER = {
    "work_order_id": "WO-PATROL-ACCEPT-001",
    "tolerance_rel": 1e-9,
    "tolerance_abs": 1e-12,
    "subnormal_ulp": 1,
    "quota": {
        "kind": "log2_bits",
        "base_bytes": 64,
        "per_bit_bytes": 96,
        "floor_bytes": 1024,
    },
    "frame_counts": [8, 32, 128, 512, 2048, 8192, 32768],
    "query_samples_per_window": 48,
}
