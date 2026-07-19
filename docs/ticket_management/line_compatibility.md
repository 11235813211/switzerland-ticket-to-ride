# Line Compatibility

**Source:** `src/ticket_management/line_compatibility.py`
**Output:** `data/compatibility/<board>.parquet`

## What it computes

For a pair of tickets AB and CD, answers: **"How much extra track is needed to connect all four cities in a single contiguous line, beyond the two shortest paths taken independently?"**

```
compat(AB, CD) = K - AB - CD
```

Where:
- `AB` = shortest path between cities A and B (in train cars)
- `CD` = shortest path between cities C and D (in train cars)
- `K` = shortest single contiguous path visiting all four cities in any order (no branches)

## Interpreting the scores

| Score | Meaning |
|-------|---------|
| `= 0` | Tickets chain perfectly end-to-end, no wasted track |
| `< 0` | Tickets overlap — shared segments reduce total cost |
| `> 0` | Detour required — the line has to go out of its way to connect all four cities |

Lower is more compatible. The matrix is **symmetric**: `compat(AB, CD) == compat(CD, AB)`.

## Output schema

Symmetric matrix as Parquet. Row and column both represent tickets.

| Column | Type | Description |
|--------|------|-------------|
| `ticket` | str | Row label (ticket) |
| `<ticket_label>` | int | Compatibility score between row and column tickets |

Diagonal is always 0. Reads the ticket list from `data/track_weights/<board>.parquet` if available, otherwise falls back to the board's built-in deck.
