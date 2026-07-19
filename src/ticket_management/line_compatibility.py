"""Line-compatibility scores between ticket sets (2-set through 5-set).

For a set of tickets {T1, T2, ..., Tk}, computes the extra train cars
needed to connect all endpoints in a single contiguous line beyond what
the tickets would cost independently:

    compat({T1,..,Tk})  =  K  -  sum(solo_i)

where:
  - solo_i = shortest path between the endpoints of ticket i
  - K      = shortest single contiguous path (Hamiltonian path) visiting
             all deduplicated endpoints

A score of 0 means the tickets chain perfectly with no wasted track.
Negative scores mean the tickets share segments.

Outputs:
  - data/line_compatibility/<board>.parquet         (pairwise matrix)
  - data/line_compatibility/<board>_3.parquet       (3-set, long format)
  - data/line_compatibility/<board>_4.parquet       (4-set, long format)
  - data/line_compatibility/<board>_5.parquet       (5-set, long format)

Usage:
    python line_compatibility.py                              # usa board
    python line_compatibility.py ../../data/boards/europe.yaml
"""

from __future__ import annotations

import sys
import time
from itertools import combinations, permutations
from math import comb
from pathlib import Path

import polars as pl

# Allow imports from src/core
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from models import Board, Ticket  # noqa: E402


# ── shortest-path infrastructure ────────────────────────────────────────────

def _apsp(board: Board) -> list[list[int]]:
    """All-pairs shortest paths in train cars (Floyd-Warshall)."""
    INF = 10**9
    n = board.n
    dist = [[INF] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0
    for e in board.edges:
        if e.length < dist[e.city_a][e.city_b]:
            dist[e.city_a][e.city_b] = e.length
            dist[e.city_b][e.city_a] = e.length
    for k in range(n):
        dk = dist[k]
        for i in range(n):
            dik = dist[i][k]
            if dik >= INF:
                continue
            di = dist[i]
            for j in range(n):
                d = dik + dk[j]
                if d < di[j]:
                    di[j] = d
    return dist


def _min_linear_path(dist: list[list[int]], terminals: list[int]) -> int:
    """Shortest Hamiltonian path through *terminals*.

    Uses brute-force permutation for k <= 7, Held-Karp DP for k > 7.
    """
    terms = list(dict.fromkeys(terminals))  # deduplicate, preserve order
    k = len(terms)
    if k <= 1:
        return 0
    if k == 2:
        return dist[terms[0]][terms[1]]

    if k <= 7:
        # Brute-force with pruning — fast enough for small k
        best = 10**9
        for perm in permutations(terms):
            cost = 0
            for i in range(k - 1):
                cost += dist[perm[i]][perm[i + 1]]
                if cost >= best:
                    break
            else:
                best = cost
        return best

    # Held-Karp DP: O(2^k * k^2)
    INF = 10**9
    full = (1 << k) - 1
    # dp[mask][i] = shortest path visiting nodes in mask, ending at terms[i]
    dp = [[INF] * k for _ in range(1 << k)]
    for i in range(k):
        dp[1 << i][i] = 0

    for mask in range(1, 1 << k):
        for last in range(k):
            if not (mask & (1 << last)):
                continue
            if dp[mask][last] >= INF:
                continue
            for nxt in range(k):
                if mask & (1 << nxt):
                    continue
                new_mask = mask | (1 << nxt)
                cost = dp[mask][last] + dist[terms[last]][terms[nxt]]
                if cost < dp[new_mask][nxt]:
                    dp[new_mask][nxt] = cost

    return min(dp[full])


# ── compatibility ────────────────────────────────────────────────────────────

def _compat_pair(dist: list[list[int]], t1: Ticket, t2: Ticket) -> int:
    """Extra track beyond solo costs for a pair: K - AB - CD."""
    k = _min_linear_path(
        dist, [t1.city_a, t1.city_b, t2.city_a, t2.city_b]
    )
    return k - dist[t1.city_a][t1.city_b] - dist[t2.city_a][t2.city_b]


def _compat_set(dist: list[list[int]], tickets: list[Ticket]) -> int:
    """Extra track beyond solo costs for a k-ticket set.

    compat({T1,..,Tk}) = K - sum(solo_i)
    where K = shortest Hamiltonian path through all deduplicated endpoints.
    """
    terminals = []
    for t in tickets:
        terminals.append(t.city_a)
        terminals.append(t.city_b)
    k = _min_linear_path(dist, terminals)
    solo = sum(dist[t.city_a][t.city_b] for t in tickets)
    return k - solo


# ── computation ────────────────────────────────────────────────────────────

def _resolve_tickets(
    board: Board, board_path: Path, weights_path: Path | None,
) -> list[Ticket]:
    """Resolve ticket list from weights parquet or board deck."""
    if weights_path is not None:
        wdf = pl.read_parquet(weights_path)
        tickets: list[Ticket] = []
        for row in wdf.select("city_a", "city_b", "points").iter_rows():
            tickets.append(
                Ticket(board.city_idx[row[0]], board.city_idx[row[1]], row[2])
            )
        return tickets

    default_w = board_path.parent.parent / "track_weights" / (board_path.stem + ".parquet")
    if default_w.exists():
        return _resolve_tickets(board, board_path, default_w)

    return board.tickets


def compute_line_compatibility(
    board_path: str | Path,
    weights_path: str | Path | None = None,
) -> pl.DataFrame:
    """Build pairwise + multi-set compatibility and write to Parquet.

    Returns the pairwise DataFrame (for backward compatibility).
    """
    board_path = Path(board_path).resolve()
    board = Board(board_path)
    tickets = _resolve_tickets(board, board_path, weights_path)
    n = len(tickets)
    dist = _apsp(board)

    out_dir = board_path.parent.parent / "line_compatibility"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = board_path.stem

    # ── 2-set (pairwise matrix) ──────────────────────────────────────────
    t0 = time.time()
    labels = [board.ticket_str(t) for t in tickets]
    matrix: list[list[int]] = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            v = _compat_pair(dist, tickets[i], tickets[j])
            matrix[i][j] = v
            matrix[j][i] = v

    data: dict[str, list] = {"ticket": labels}
    for j in range(n):
        data[labels[j]] = [matrix[i][j] for i in range(n)]
    df = pl.DataFrame(data)

    pair_file = out_dir / f"{stem}.parquet"
    df.write_parquet(pair_file)
    t1 = time.time()
    print(f"2-set: {pair_file}  ({n}×{n} matrix, {t1-t0:.1f}s)")

    # ── k-set (3, 4, 5) in long format ──────────────────────────────────
    for k in (3, 4, 5):
        total_combos = comb(n, k)
        t_k = time.time()
        rows_t: list[list[int]] = []  # each row: [t0, t1, ..., t(k-1), compat]
        count = 0
        report_every = max(1, total_combos // 40)

        for combo in combinations(range(n), k):
            ticket_set = [tickets[i] for i in combo]
            c = _compat_set(dist, ticket_set)
            rows_t.append(list(combo) + [c])
            count += 1

            if count % report_every == 0 or count == total_combos:
                elapsed = time.time() - t_k
                frac = count / total_combos
                eta = elapsed / frac * (1 - frac) if frac > 0 else 0
                bar_w = 30
                filled = int(bar_w * frac)
                bar = "\u2588" * filled + "\u2591" * (bar_w - filled)
                sys.stdout.write(
                    f"\r  {k}-set [{bar}] {frac*100:5.1f}% | "
                    f"{count}/{total_combos} | "
                    f"{elapsed:.0f}s elapsed | ~{eta:.0f}s left"
                )
                sys.stdout.flush()

        print()  # newline after progress bar

        col_names = [f"t{i}" for i in range(k)] + ["compatibility"]
        kdf = pl.DataFrame(rows_t, schema=col_names, orient="row")

        k_file = out_dir / f"{stem}_{k}.parquet"
        kdf.write_parquet(k_file)
        t_k_end = time.time()
        print(f"  → {k_file}  ({total_combos} combos, {t_k_end-t_k:.1f}s)")

    return df


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) > 1:
        bp = sys.argv[1]
    else:
        bp = Path(__file__).resolve().parents[2] / "data" / "boards" / "usa.yaml"

    df = compute_line_compatibility(bp)

    # Pretty-print a snippet
    print()
    with pl.Config(tbl_cols=6, tbl_rows=10, tbl_width_chars=120, fmt_str_lengths=35):
        print(df)
