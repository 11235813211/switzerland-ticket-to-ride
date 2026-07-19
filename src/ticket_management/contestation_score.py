"""Compute per-edge contestation scores for a Ticket to Ride board.

For each edge AB (length L), remove it from the graph and find the
shortest detour from A→B through the remaining edges (Dijkstra, weighted
by edge length).  The contestation score is:

    detour_length - direct_length

A high score means blocking that route forces a large detour; a score of
inf means removing it disconnects the two cities entirely.

Gray routes are discounted by a configurable factor (default 0.5) because
they can be claimed with any color, making them harder to contest.

Output: Parquet file in  data/contestation/<board>.parquet
Columns: city_a, city_b, length, is_double, colors, terrain, detour,
         raw_contestation, contestation

Usage:
    python contestation_score.py                         # default usa board
    python contestation_score.py ../../data/boards/europe.yaml
"""

from __future__ import annotations

import heapq
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from models import Board, GameConfig  # noqa: E402

GRAY_DISCOUNT = 0.5  # multiplier applied to gray-route contestation scores


def _shortest_path_length(
    board: Board,
    src: int,
    dst: int,
    skip_edge: int,
) -> float:
    """Dijkstra from *src* to *dst*, ignoring edge *skip_edge*.

    Returns the shortest path length (in train cars), or float('inf')
    if no path exists.
    """
    dist = [float("inf")] * board.n
    dist[src] = 0.0
    heap: list[tuple[float, int]] = [(0.0, src)]

    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == dst:
            return d
        for nbr, eidx in board.adj[u]:
            if eidx == skip_edge:
                continue
            nd = d + board.edges[eidx].length
            if nd < dist[nbr]:
                dist[nbr] = nd
                heapq.heappush(heap, (nd, nbr))

    return float("inf")


def compute_contestation(
    board_path: str | Path,
    gray_discount: float = GRAY_DISCOUNT,
) -> pl.DataFrame:
    """Compute contestation scores for every edge on the board.

    Returns a Polars DataFrame and writes it to
    ``data/contestation/<board>.parquet``.
    """
    board_path = Path(board_path).resolve()
    board = Board(board_path)

    rows: list[dict] = []
    for eidx, e in enumerate(board.edges):
        detour = _shortest_path_length(board, e.city_a, e.city_b, eidx)
        raw_contest = detour - e.length  # extra cars needed to go around

        # Discount gray routes
        is_gray = all(c == "gray" for c in e.colors)
        contestation = raw_contest * gray_discount if is_gray else raw_contest

        rows.append({
            "city_a": board.city_name(e.city_a),
            "city_b": board.city_name(e.city_b),
            "length": e.length,
            "is_double": e.is_double,
            "colors": "/".join(e.colors),
            "terrain": e.terrain,
            "detour": detour if detour != float("inf") else None,
            "raw_contestation": raw_contest if raw_contest != float("inf") else None,
            "contestation": contestation if contestation != float("inf") else None,
        })

    df = pl.DataFrame(rows)

    # Sort by contestation descending (nulls = disconnected, sort last)
    df = df.sort("contestation", descending=True, nulls_last=True)

    out_dir = board_path.parent.parent / "contestation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / (board_path.stem + ".parquet")
    df.write_parquet(out_file)

    print(f"Board: {board.name}  ({board.n} cities, {len(board.edges)} edges)")
    print(f"Output: {out_file}\n")
    with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=140):
        print(df)

    return df


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "base_config.yaml"
    cfg = GameConfig.load(config_path)
    bp = sys.argv[1] if len(sys.argv) > 1 else cfg.board_path
    compute_contestation(bp)
