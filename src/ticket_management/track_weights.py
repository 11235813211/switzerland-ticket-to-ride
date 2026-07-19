"""Compute per-edge weights for each ticket on a Ticket to Ride board.

For every ticket (city pair), enumerates ALL simple paths that fit in
≤ 45 train cars.  Each path's score = ticket_points + sum(track_points).
Every edge on that path receives  score / total_cars  weight.  The
per-edge weights are written to a Parquet file via Polars in
data/track_weights/<board_name>.parquet.

Output schema (one row per ticket, columns = edges in board order):
    city_a, city_b, points, n_paths, <edge_0_name>, <edge_1_name>, …

Uses multiprocessing (one worker per ticket) for speed.

Usage:
    python track_weights.py                        # default: usa board
    python track_weights.py ../../data/boards/europe.yaml
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import polars as pl

# Allow imports from src/core
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from models import Board, GameConfig, Ticket  # noqa: E402


# ── worker (runs in a subprocess) ────────────────────────────────────────────

def _compute_one_ticket(
    board_path: str,
    city_a: int,
    city_b: int,
    points: int,
    total_trains: int,
) -> tuple[int, int, int, list[float], int]:
    """Enumerate all simple paths for one ticket, return accumulated weights.

    Returns (city_a, city_b, points, weights_list, path_count).
    """
    board = Board(board_path)
    n_edges = len(board.edges)
    weights = [0.0] * n_edges

    adj = board.adj
    edges = board.edges
    visited = [False] * board.n
    path_edges: list[int] = []
    cars = 0
    count = 0

    # Pre-compute track points per edge for fast lookup
    edge_tp = [board.track_points[e.length] for e in edges]

    def dfs(city: int) -> None:
        nonlocal cars, count

        if city == city_b and path_edges:
            total_cars = cars
            score = points
            for eidx in path_edges:
                score += edge_tp[eidx]
            per_car = score / total_cars
            for eidx in path_edges:
                weights[eidx] += per_car
            count += 1
            return  # don't extend past destination

        for nbr, eidx in adj[city]:
            if visited[nbr]:
                continue
            e_len = edges[eidx].length
            if cars + e_len > total_trains:
                continue
            visited[nbr] = True
            path_edges.append(eidx)
            cars += e_len
            dfs(nbr)
            cars -= e_len
            path_edges.pop()
            visited[nbr] = False

    visited[city_a] = True
    dfs(city_a)

    return (city_a, city_b, points, weights, count)


# ── main entry point ─────────────────────────────────────────────────────────

def compute_track_weights(
    board_path: str | Path,
    tickets: list[Ticket] | None = None,
    cfg: GameConfig | None = None,
) -> pl.DataFrame:
    """Compute track weights for all *tickets* (default: board's full deck).

    Writes a Parquet file to data/track_weights/<board>.parquet and
    returns the Polars DataFrame.
    """
    board_path = Path(board_path).resolve()
    board = Board(board_path)
    total_trains = cfg.total_trains if cfg else 45

    if tickets is None:
        tickets = board.tickets

    out_dir = board_path.parent.parent / "track_weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / (board_path.stem + ".parquet")

    # Column names for edges — use the two city names from the board
    edge_names: list[str] = []
    for e in board.edges:
        edge_names.append(f"{board.city_name(e.city_a)}—{board.city_name(e.city_b)}")

    print(f"Board: {board.name}  ({board.n} cities, {len(board.edges)} edges)")
    print(f"Tickets: {len(tickets)}")
    print(f"Output: {out_file}\n")

    t_start = time.time()

    # Collect results keyed by ticket index to preserve order
    rows: list[tuple[str, str, int, int, list[float]]] = [None] * len(tickets)  # type: ignore

    with ProcessPoolExecutor() as pool:
        futures = {
            pool.submit(
                _compute_one_ticket,
                str(board_path),
                t.city_a,
                t.city_b,
                t.points,
                total_trains,
            ): i
            for i, t in enumerate(tickets)
        }

        for future in as_completed(futures):
            idx = futures[future]
            t = tickets[idx]
            city_a, city_b, pts, weights, n_paths = future.result()
            elapsed = time.time() - t_start
            print(
                f"  {board.ticket_str(t):45s}  "
                f"paths={n_paths:>10,}  "
                f"[{elapsed:.1f}s]"
            )
            rows[idx] = (
                board.city_name(city_a),
                board.city_name(city_b),
                pts,
                n_paths,
                weights,
            )

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s")

    # Build Polars DataFrame
    data: dict[str, list] = {
        "city_a": [r[0] for r in rows],
        "city_b": [r[1] for r in rows],
        "points": [r[2] for r in rows],
        "n_paths": [r[3] for r in rows],
    }
    for j, ename in enumerate(edge_names):
        data[ename] = [r[4][j] for r in rows]

    df = pl.DataFrame(data)
    df.write_parquet(out_file)

    print(f"Wrote {out_file}")
    return df


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "base_config.yaml"
    cfg = GameConfig.load(config_path)

    bp = sys.argv[1] if len(sys.argv) > 1 else cfg.board_path
    compute_track_weights(bp, cfg=cfg)
