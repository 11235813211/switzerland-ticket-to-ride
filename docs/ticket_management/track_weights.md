# Track Weights

**Source:** `src/ticket_management/track_weights.py`
**Output:** `data/track_weights/<board>.parquet`

## What it computes

For each ticket, enumerates every simple path (no repeated cities, no branching, <= 45 train cars) that connects the ticket's two cities. For each path found:

```
score = ticket_points + sum(track_points for each route on the path)
```

Every edge on that path receives `score / total_cars_on_path`. These per-edge contributions are summed across all valid paths for that ticket.

The result is a weight per edge that reflects how "useful" that edge is for completing a given ticket, accounting for both the ticket's point value and the route-placement points earned along the way.

## Output schema

One row per ticket, columns are edges in board order.

| Column | Type | Description |
|--------|------|-------------|
| `city_a` | str | Ticket start city |
| `city_b` | str | Ticket end city |
| `points` | int | Ticket face value |
| `n_paths` | int | Total simple paths enumerated |
| `<CityX>—<CityY>` | float | Accumulated weight for that edge (78 columns for USA) |

Edge columns follow the same order as `routes:` in the board YAML (doubles collapsed).

## Performance

Uses multiprocessing (one process per ticket). ~5s for the full 30-ticket USA deck on a modern machine (~7.5M total paths).
