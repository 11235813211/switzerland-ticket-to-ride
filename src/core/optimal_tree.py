"""Find the optimal tree (or forest) for a set of Ticket to Ride tickets.

Uses the Dreyfus-Wagner algorithm for minimum-cost Steiner trees,
then evaluates every ticket-completion subset and picks the one with
the highest composite score.

Scoring rules (configurable via GameConfig)
───────────────────────────────────────────
  + unused_train_value  per unused train car
  + board track points for each route claimed
  + ticket face value for each completed ticket
  + 10 / L * longest_train_slope  where L = slope + off-longest cars
"""

from __future__ import annotations

import heapq
from collections import defaultdict

from models import Board, GameConfig, Ticket, TreeResult
from tree_metrics import _difficulty_factor

UNUSED_TICKET_BONUS = 0.0


# ── helpers ──────────────────────────────────────────────────────────────────

def _longest_path_in_forest(board: Board, edge_indices: list[int]) -> int:
    """Weighted diameter (in train cars) of the forest formed by *edge_indices*.

    Runs double-BFS on each connected component and returns the maximum.
    """
    if not edge_indices:
        return 0

    adj: dict[int, list[tuple[int, int]]] = defaultdict(list)
    nodes: set[int] = set()
    for eidx in edge_indices:
        e = board.edges[eidx]
        adj[e.city_a].append((e.city_b, e.length))
        adj[e.city_b].append((e.city_a, e.length))
        nodes.add(e.city_a)
        nodes.add(e.city_b)

    def _bfs_far(start: int) -> tuple[int, int]:
        dist = {start: 0}
        queue = [start]
        far, far_d = start, 0
        while queue:
            nq: list[int] = []
            for u in queue:
                for v, w in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + w
                        nq.append(v)
                        if dist[v] > far_d:
                            far, far_d = v, dist[v]
            queue = nq
        return far, far_d

    best = 0
    visited: set[int] = set()
    for node in nodes:
        if node in visited:
            continue
        far1, _ = _bfs_far(node)
        _, diam = _bfs_far(far1)
        if diam > best:
            best = diam
        seen = {node}
        q = [node]
        while q:
            nq: list[int] = []
            for u in q:
                for v, _ in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        nq.append(v)
            q = nq
        visited |= seen

    return best


# ── Steiner tree (Dreyfus-Wagner) ────────────────────────────────────────────

def _steiner_tree(
    board: Board, terminals: list[int], weights: list[float],
) -> tuple[float, list[int]] | None:
    """Minimum-weight Steiner tree connecting *terminals*.

    *weights* must be non-negative edge weights (one per board edge).
    Returns ``(cost, edge_index_list)`` or ``None`` if the terminals
    cannot be connected.
    """
    k = len(terminals)
    if k <= 1:
        return (0.0, [])

    n = board.n
    INF = float("inf")
    full = (1 << k) - 1

    dp = [[INF] * n for _ in range(1 << k)]
    bt: list[list[tuple | None]] = [[None] * n for _ in range(1 << k)]

    for i, t in enumerate(terminals):
        dp[1 << i][t] = 0.0

    for mask in range(1, full + 1):
        # ── split phase ──────────────────────────────────────────────────
        if mask & (mask - 1):
            low = mask & -mask
            sub = (mask - 1) & mask
            while sub:
                if sub & low:
                    comp = mask ^ sub
                    if comp:
                        for v in range(n):
                            val = dp[sub][v] + dp[comp][v]
                            if val < dp[mask][v]:
                                dp[mask][v] = val
                                bt[mask][v] = ("s", sub, comp)
                sub = (sub - 1) & mask

        # ── relax phase (Dijkstra) ───────────────────────────────────────
        pq: list[tuple[float, int]] = []
        for v in range(n):
            if dp[mask][v] < INF:
                heapq.heappush(pq, (dp[mask][v], v))

        while pq:
            d, u = heapq.heappop(pq)
            if d > dp[mask][u]:
                continue
            for nbr, eidx in board.adj[u]:
                nd = d + weights[eidx]
                if nd < dp[mask][nbr]:
                    dp[mask][nbr] = nd
                    bt[mask][nbr] = ("e", u, eidx)
                    heapq.heappush(pq, (nd, nbr))

    best_v = min(range(n), key=lambda v: dp[full][v])
    if dp[full][best_v] >= INF:
        return None

    used: set[int] = set()

    def _rec(m: int, v: int) -> None:
        info = bt[m][v]
        if info is None:
            return
        if info[0] == "s":
            _, m1, m2 = info
            _rec(m1, v)
            _rec(m2, v)
        else:
            _, u, eidx = info
            used.add(eidx)
            _rec(m, u)

    _rec(full, best_v)
    return (dp[full][best_v], list(used))


# ── scoring ──────────────────────────────────────────────────────────────────

def _score(
    board: Board,
    cfg: GameConfig,
    edge_indices: list[int],
    completed: list[Ticket],
    dropped: list[Ticket],
) -> TreeResult:
    total_cars = sum(board.edges[i].length for i in edge_indices)
    unused = cfg.total_trains - total_cars
    track_pts = sum(board.track_points[board.edges[i].length] for i in edge_indices)
    baseline = cfg.track_length_difficulty_baseline
    discounted_track_pts = sum(
        board.track_points[board.edges[i].length]
        * _difficulty_factor(board.edges[i].length, baseline)
        for i in edge_indices
    )
    ticket_pts = sum(t.points for t in completed)
    longest = _longest_path_in_forest(board, edge_indices)
    off = total_cars - longest
    slope = cfg.longest_train_slope
    L = slope + off
    longest_bonus = 10.0 / L * slope if L > 0 else 10.0
    bonus = UNUSED_TICKET_BONUS * len(dropped)
    total = unused * cfg.unused_train_value + discounted_track_pts + ticket_pts + longest_bonus + bonus

    return TreeResult(
        edges=edge_indices,
        completed=completed,
        dropped=dropped,
        total_cars=total_cars,
        unused_trains=unused,
        track_points=track_pts,
        ticket_points=ticket_pts,
        longest_path=longest,
        longest_train_bonus=longest_bonus,
        unused_ticket_bonus=bonus,
        total_score=total,
    )


# ── main entry point ────────────────────────────────────────────────────────

def find_optimal_tree(
    board: Board, tickets: list[Ticket], cfg: GameConfig | None = None,
) -> TreeResult:
    """Return the highest-scoring tree/forest for *tickets*.

    Enumerates every subset of tickets to complete.  For each subset it
    computes **two** candidate solutions and keeps the better one:

    1. A single connected Steiner tree over all terminal cities.
    2. A Steiner forest — one independent tree per natural component
       (tickets that share a city are forced into the same component).

    If *cfg* is ``None`` a default config is used.
    """
    if cfg is None:
        cfg = GameConfig(
            board_path=None,  # type: ignore[arg-type]
            players=[], num_players=0,
            tickets_per_player=4, tickets_min=2,
            extra_draw_num=3, extra_draw_min_select=1,
            unused_train_value=2.5, total_trains=45, longest_train_slope=1.0,
            contestation_gradient=0.5, compatibility_gradient=0.5,
            compatibility_skew_gradient=0.5, ticket_points_gradient=0.5,
            track_length_difficulty_baseline=0.85,
            random_tickets=False, random_tickets_count=40,
            iterations=3000, seed=None,
        )

    n = len(tickets)
    best: TreeResult | None = None
    min_complete = cfg.tickets_min

    # Precompute weight vectors at different trade-off points and try all
    # for each terminal set.  _score() picks the best tree, covering:
    #   - High effective-utv: favours saving trains
    #   - Low effective-utv: favours earning track points
    #   - Min-car: pure car minimisation
    # Each Steiner tree call is ~1ms so the overhead is negligible.
    baseline = cfg.track_length_difficulty_baseline
    utv = cfg.unused_train_value
    disc = [board.track_points[e.length] * _difficulty_factor(e.length, baseline)
            for e in board.edges]

    def _make_weights(effective_utv: float) -> list[float]:
        raw = [effective_utv * e.length - d for e, d in zip(board.edges, disc)]
        min_raw = min(raw)
        shift = max(0.0, -min_raw) + 0.01
        return [c + shift for c in raw]

    weight_sets = [
        _make_weights(utv),         # net-cost at actual utv
        _make_weights(utv * 0.5),   # track-biased
        _make_weights(utv * 0.25),  # track-heavy
        [float(e.length) for e in board.edges],  # min-car
    ]

    def _try_tree(terms: list[int], completed: list, dropped: list) -> None:
        nonlocal best
        for weights in weight_sets:
            st = _steiner_tree(board, terms, weights)
            if st is not None:
                _, edges = st
                if sum(board.edges[i].length for i in edges) <= cfg.total_trains:
                    result = _score(board, cfg, edges, completed, dropped)
                    if best is None or result.total_score > best.total_score:
                        best = result

    for tmask in range(1 << n):
        completed = [tickets[i] for i in range(n) if tmask & (1 << i)]
        dropped = [tickets[i] for i in range(n) if not (tmask & (1 << i))]

        # Enforce tickets_min: must complete at least this many
        if len(completed) < min_complete:
            continue

        all_terms = list({c for t in completed for c in (t.city_a, t.city_b)})

        # ── option A: single Steiner tree ────────────────────────────────
        _try_tree(all_terms, completed, dropped)

        # ── option B: Steiner forest (per natural component) ─────────────
        par = list(range(len(completed)))

        def _find(x: int) -> int:
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        def _union(x: int, y: int) -> None:
            px, py = _find(x), _find(y)
            if px != py:
                par[px] = py

        owner: dict[int, int] = {}
        for i, t in enumerate(completed):
            for c in (t.city_a, t.city_b):
                if c in owner:
                    _union(i, owner[c])
                else:
                    owner[c] = i

        groups: dict[int, list[int]] = defaultdict(list)
        for i in range(len(completed)):
            groups[_find(i)].append(i)

        if len(groups) > 1:
            for weights in weight_sets:
                all_edges: list[int] = []
                ok = True
                for idxs in groups.values():
                    terms = list(
                        {c for i in idxs for c in (completed[i].city_a, completed[i].city_b)}
                    )
                    st_c = _steiner_tree(board, terms, weights)
                    if st_c is None:
                        ok = False
                        break
                    all_edges.extend(st_c[1])
                if ok:
                    if sum(board.edges[i].length for i in all_edges) <= cfg.total_trains:
                        result = _score(board, cfg, all_edges, completed, dropped)
                        if best is None or result.total_score > best.total_score:
                            best = result

    assert best is not None

    # ── post-processing: augmentation + rerouting ─────────────────────
    # Two complementary improvement passes, repeated until stable:
    #
    # 1. Augmentation — rescue dropped tickets by extending the tree
    #    (e.g. a 3-car route that completes a ticket near the tree).
    # 2. Rerouting — try removing each tree edge and reconnecting via
    #    an alternative board path.  This can linearise branches,
    #    improving the longest-path bonus enough to offset extra cars.

    for _pass in range(3):
        any_improved = False

        # ── 1. augmentation ──────────────────────────────────────────
        aug = True
        while aug:
            aug = False
            tree_nodes = set()
            for eidx in best.edges:
                e = board.edges[eidx]
                tree_nodes.add(e.city_a)
                tree_nodes.add(e.city_b)

            for ticket in list(best.dropped):
                a_in = ticket.city_a in tree_nodes
                b_in = ticket.city_b in tree_nodes

                if a_in and b_in:
                    new_completed = list(best.completed) + [ticket]
                    new_dropped = [t for t in best.dropped if t != ticket]
                    result = _score(board, cfg, list(best.edges),
                                    new_completed, new_dropped)
                    if result.total_score > best.total_score:
                        best = result
                        aug = any_improved = True
                        break
                    continue

                if not a_in and not b_in:
                    continue

                target = ticket.city_b if a_in else ticket.city_a

                dist_t = [float("inf")] * board.n
                prev_e: list[int] = [-1] * board.n
                dist_t[target] = 0.0
                pq: list[tuple[float, int]] = [(0.0, target)]
                while pq:
                    d, u = heapq.heappop(pq)
                    if d > dist_t[u]:
                        continue
                    for nbr, eidx in board.adj[u]:
                        nd = d + board.edges[eidx].length
                        if nd < dist_t[nbr]:
                            dist_t[nbr] = nd
                            prev_e[nbr] = eidx
                            heapq.heappush(pq, (nd, nbr))

                attach = sorted(
                    ((dist_t[tn], tn) for tn in tree_nodes
                     if dist_t[tn] < float("inf")),
                )
                for _, tn in attach[:5]:
                    path: list[int] = []
                    cur = tn
                    while cur != target:
                        ei = prev_e[cur]
                        path.append(ei)
                        e = board.edges[ei]
                        cur = e.city_b if e.city_a == cur else e.city_a

                    new_edge_set = set(best.edges) | set(path)
                    new_edges = list(new_edge_set)
                    total = sum(board.edges[i].length for i in new_edges)
                    if total > cfg.total_trains:
                        continue
                    new_completed = list(best.completed) + [ticket]
                    new_dropped = [t for t in best.dropped if t != ticket]
                    result = _score(board, cfg, new_edges,
                                    new_completed, new_dropped)
                    if result.total_score > best.total_score:
                        best = result
                        aug = any_improved = True
                        break

                if aug:
                    break

        # ── 2. rerouting ─────────────────────────────────────────────
        # For each tree edge, remove it (splitting the tree into two
        # components) and find the shortest board path that reconnects
        # them.  The new path may go through non-tree nodes, creating
        # a longer but more linear topology.
        reroute = True
        while reroute:
            reroute = False
            edge_set = set(best.edges)

            tree_adj_r: dict[int, list[tuple[int, int]]] = defaultdict(list)
            tnodes: set[int] = set()
            for eidx in best.edges:
                e = board.edges[eidx]
                tree_adj_r[e.city_a].append((e.city_b, eidx))
                tree_adj_r[e.city_b].append((e.city_a, eidx))
                tnodes.add(e.city_a)
                tnodes.add(e.city_b)

            for remove_eidx in list(best.edges):
                re = board.edges[remove_eidx]

                # Find component containing re.city_a after removal
                comp_a: set[int] = {re.city_a}
                stack = [re.city_a]
                while stack:
                    u = stack.pop()
                    for nbr, eidx in tree_adj_r[u]:
                        if eidx != remove_eidx and nbr not in comp_a:
                            comp_a.add(nbr)
                            stack.append(nbr)

                comp_b = tnodes - comp_a

                # Multi-source Dijkstra from comp_a → first comp_b node
                dist_r: dict[int, float] = {node: 0.0 for node in comp_a}
                prev_e_r: dict[int, int] = {}
                pq_r: list[tuple[float, int]] = [
                    (0.0, node) for node in comp_a
                ]
                heapq.heapify(pq_r)

                found: int | None = None
                while pq_r:
                    d, u = heapq.heappop(pq_r)
                    if d > dist_r.get(u, float("inf")):
                        continue
                    if u in comp_b:
                        found = u
                        break
                    for nbr, eidx in board.adj[u]:
                        if eidx == remove_eidx:
                            continue
                        nd = d + board.edges[eidx].length
                        if nd < dist_r.get(nbr, float("inf")):
                            dist_r[nbr] = nd
                            prev_e_r[nbr] = eidx
                            heapq.heappush(pq_r, (nd, nbr))

                if found is None:
                    continue

                # Trace reconnection path back to comp_a
                path_r: list[int] = []
                cur = found
                while cur not in comp_a:
                    ei = prev_e_r[cur]
                    path_r.append(ei)
                    e = board.edges[ei]
                    cur = e.city_b if e.city_a == cur else e.city_a

                new_edge_set = (edge_set - {remove_eidx}) | set(path_r)
                new_edges = list(new_edge_set)
                total = sum(board.edges[i].length for i in new_edges)
                if total > cfg.total_trains:
                    continue

                result = _score(board, cfg, new_edges,
                                list(best.completed), list(best.dropped))
                if result.total_score > best.total_score:
                    best = result
                    reroute = any_improved = True
                    break

        if not any_improved:
            break

    return best


# ── convenience ──────────────────────────────────────────────────────────────

def print_result(board: Board, res: TreeResult, cfg: GameConfig | None = None) -> None:
    """Pretty-print a TreeResult."""
    utv = cfg.unused_train_value if cfg else 2.5
    total_trains = cfg.total_trains if cfg else 45

    print("=" * 60)
    print("OPTIMAL TREE RESULT")
    print("=" * 60)

    print(f"\n  Completed tickets ({len(res.completed)}):")
    for t in res.completed:
        print(f"    + {board.ticket_str(t)}")

    print(f"\n  Dropped tickets ({len(res.dropped)}):")
    for t in res.dropped:
        print(f"    - {board.ticket_str(t)}")

    print(f"\n  Routes claimed ({len(res.edges)}):")
    for eidx in res.edges:
        print(f"    * {board.edge_str(eidx)}")

    print(f"\n  -- Score breakdown --")
    print(f"    Train cars used:       {res.total_cars} / {total_trains}")
    print(f"    Unused-train bonus:    {res.unused_trains * utv:+.1f}")
    print(f"    Track points:          {res.track_points:+.1f}")
    print(f"    Ticket points:         {res.ticket_points:+.1f}")
    print(f"    Longest path:          {res.longest_path} cars")
    print(f"    Longest-train bonus:   {res.longest_train_bonus:+.1f}")
    print(f"    Unused-ticket bonus:   {res.unused_ticket_bonus:+.1f}")
    print(f"    ---------------------------------")
    print(f"    TOTAL SCORE:           {res.total_score:.1f}")
    print()


# ── quick smoke test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    from pathlib import Path

    config_path = Path(__file__).resolve().parents[2] / "configs" / "base_config.yaml"
    cfg = GameConfig.load(config_path)
    board = Board(cfg.board_path)

    sample = board.tickets[:4]
    print("Input tickets:")
    for t in sample:
        print(f"  {board.ticket_str(t)}")
    print()

    result = find_optimal_tree(board, sample, cfg)
    print_result(board, result, cfg)
