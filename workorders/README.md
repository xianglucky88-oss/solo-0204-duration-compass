# Work-order JSON format

The runner is standard-library only and accepts UTF-8 JSON.

## Required top-level fields

- `work_order_id`: unique batch identifier.
- `rounds`: nonnegative integer number of EM updates after the round-0 input model.
- `minimum_final_log_evidence`: announced final-round total log evidence threshold.
- `model`: grouped model object.
- `windows`: ordered complete observation windows.
- `station_allocations` (optional): map from allocation name to station name to
  whole-window IDs. If omitted, the runner creates contiguous-half and
  even/odd-interleaved whole-window partitions.

## Model

```json
{
  "states": ["a", "b", "c"],
  "symbols": ["Q", "P"],
  "initial": [0.5, 0.3, 0.2],
  "transition": [[0, 0.6, 0.4], [0.7, 0, 0.3], [0.5, 0.5, 0]],
  "emissions": [[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]],
  "duration_groups": [
    {
      "id": "shared-ab",
      "states": ["a", "b"],
      "lengths": [1, 2, 3],
      "duration": [0.2, 0.5, 0.3]
    }
  ]
}
```

States in one `duration_groups` entry share exactly the same sorted positive
integer lengths and one normalized duration law. Every state must belong to
exactly one group. Diagonal transition probabilities must be zero. Observed
tokens are symbol labels; `null` is marginalized.

## Windows and annotations

```json
{
  "id": "W1",
  "observations": ["Q", null, "P"],
  "annotations": [
    {"id": "ANN-W1-B2", "boundary": 2}
  ]
}
```

`boundary` is an integer frame boundary in half-open window coordinates
(`0..len(observations)`); useful local boundaries are normally `1..n-1`.
Annotation IDs must be unique. The same ID registered at two boundaries is a
contradiction; an out-of-range/non-integer boundary is an invalid registration.
An annotation at `b` forces a segment ending at `b` and the next segment to
start at `b`.

A work-order-level table is also accepted:

```json
"annotations": [
  {"window_id": "W1", "annotation_id": "ANN-X", "boundary": 2}
]
```

## Commands

```sh
python3 -m durationcompass.workorder run \
  --work-order workorders/representative-grouped-work-order.json \
  --output artifacts/representative
```

A rejected batch exits with status `2` and writes `rejection-report.json` and
`rejection-report.md` naming the window and affected annotation identities.
