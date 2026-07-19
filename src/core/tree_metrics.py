"""Per-player tree metrics for Ticket to Ride deal evaluation.

Given one TreeResult per player, computes:
  - unused_train_points    (unused trains * value)            [+]
  - route_points           (sum of track-length point values) [+]
  - ticket_points          (sum of completed ticket face values) [+]
  - longest_train_points   (probabilistic longest-train bonus) [+]
  - contestation_score     (route conflict penalty)           [-]
  - avg_dealt_tickets      (mean dealt-ticket value, scaled)  [+]
  - compatibility_score    (ticket incompatibility penalty)   [-]
  - compatibility_skew     (compat distribution skewness)     [+]
  - difficulty_points      (difficulty-scaled route points)    [+, replaces route in fairness]
  - raw_points             (unused + ticket + route)
  - fairness_points        (sum of components; uses difficulty_pts instead of route_pts)
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from itertools import permutations

from models import Board, GameConfig, Ticket, TreeResult

GRAY_DISCOUNT = 0.5


def _difficulty_factor(length: int, baseline: float) -> float:
    """Sigmoid difficulty scaling: short routes ≈ 1.0, long routes → baseline."""
    return (1 - baseline) / (1 + math.exp(0.9 * (length - 4))) + baseline


# ── precomputation helpers ───────────────────────────────────────────────────

def _contestation_values(board: Board) -> list[float]:
    """Per-edge contestation score (detour - direct, gray-discounted)."""
    values: list[float] = []
    for eidx, e in enumerate(board.edges):
        dist = [float("inf")] * board.n
        dist[e.city_a] = 0.0
        heap: list[tuple[float, int]] = [(0.0, e.city_a)]
        detour = float("inf")
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            if u == e.city_b:
                detour = d
                break
            for nbr, ei in board.adj[u]:
                if ei == eidx:
                    continue
                nd = d + board.edges[ei].length
                if nd < dist[nbr]:
                    dist[nbr] = nd
                    heapq.heappush(heap, (nd, nbr))
        raw = detour - e.length
        is_gray = all(c == "gray" for c in e.colors)
        values.append(raw * GRAY_DISCOUNT if is_gray else raw)
    return values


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
    terms = list(dict.fromkeys(terminals))
    k = len(terms)
    if k <= 1:
        return 0
    if k == 2:
        return dist[terms[0]][terms[1]]

    if k <= 7:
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
    return min(dp[(1 << k) - 1])


def _compat(dist: list[list[int]], t1: Ticket, t2: Ticket) -> int:
    """Extra track beyond solo costs: K - AB - CD (symmetric)."""
    k = _min_linear_path(
        dist, [t1.city_a, t1.city_b, t2.city_a, t2.city_b]
    )
    return k - dist[t1.city_a][t1.city_b] - dist[t2.city_a][t2.city_b]


# ── result type ──────────────────────────────────────────────────────────────

@dataclass(slots=True)
class PlayerMetrics:
    unused_train_points: float
    route_points: float
    ticket_points: float
    longest_train_points: float
    contestation_score: float       # negative (penalty)
    avg_dealt_tickets: float        # positive (benefit)
    compatibility_score: float      # negative (penalty)
    compatibility_skew: float       # positive
    difficulty_points: float        # positive (benefit)
    raw_points: float
    fairness_points: float


# ── main entry point ─────────────────────────────────────────────────────────

def compute_metrics(
    board: Board,
    cfg: GameConfig,
    results: list[TreeResult],
) -> list[PlayerMetrics]:
    """Compute per-player metrics from tree results.

    Dealt tickets for each player are derived from
    ``result.completed + result.dropped``.
    """
    n_players = len(results)

    # Derive dealt tickets per player
    dealt: list[list[Ticket]] = [
        list(r.completed) + list(r.dropped) for r in results
    ]

    # ── precompute ───────────────────────────────────────────────────────
    contest_vals = _contestation_values(board)
    dist = _apsp(board)

    # Adjacency set for O(1) "does a direct route exist?" queries
    edge_pair_set: set[tuple[int, int]] = set()
    for e in board.edges:
        edge_pair_set.add((min(e.city_a, e.city_b), max(e.city_a, e.city_b)))

    def has_route(a: int, b: int) -> bool:
        return (min(a, b), max(a, b)) in edge_pair_set

    # Per-player edge sets and endpoint lists
    player_edges: list[set[int]] = [set(r.edges) for r in results]
    player_endpoints: list[list[tuple[int, int, int]]] = []
    for p in range(n_players):
        eps = []
        for eidx in player_edges[p]:
            e = board.edges[eidx]
            eps.append((e.city_a, e.city_b, eidx))
        player_endpoints.append(eps)

    # ── 1-3: basic point metrics ─────────────────────────────────────────
    unused_pts = [r.unused_trains * cfg.unused_train_value for r in results]
    route_pts = [float(r.track_points) for r in results]
    ticket_pts = [float(r.ticket_points) for r in results]

    # ── 4: probabilistic longest train ───────────────────────────────────
    #  Per-player: 10 / (slope + off) * slope, then normalised across players
    slope = cfg.longest_train_slope
    inv = [slope / (slope + r.total_cars - r.longest_path) for r in results]
    S = sum(inv)
    longest_pts = [i / S * n_players * 10.0 for i in inv] if S > 0 else [10.0] * n_players

    # ── 5: contestation ──────────────────────────────────────────────────
    contest_scores = [0.0] * n_players

    # 5a — shared routes
    edge_users: dict[int, list[int]] = {}
    for p, eset in enumerate(player_edges):
        for eidx in eset:
            edge_users.setdefault(eidx, []).append(p)

    for eidx, users in edge_users.items():
        if len(users) < 2:
            continue
        e = board.edges[eidx]
        # In 4+ player games, double tracks are immune
        if n_players >= 4 and e.is_double:
            continue
        k = len(users)
        for p in users:
            contest_scores[p] += (k - 1) * contest_vals[eidx]

    # 5b — parallel routes  &  5c — shared-vertex routes
    for p1 in range(n_players):
        for p2 in range(p1 + 1, n_players):
            for x, y, ei1 in player_endpoints[p1]:
                for w, z, ei2 in player_endpoints[p2]:
                    if ei1 == ei2:
                        continue  # handled in 5a

                    # Check shared vertices
                    verts1 = {x, y}
                    shared = verts1 & {w, z}
                    if shared:
                        # 5c: shared vertex — each gets half their own edge's value
                        contest_scores[p1] += 0.5 * contest_vals[ei1]
                        contest_scores[p2] += 0.5 * contest_vals[ei2]
                        continue

                    # 5b: parallel — X≠W, Y≠Z guaranteed (no shared vertices)
                    if (has_route(x, w) and has_route(y, z)) or \
                       (has_route(x, z) and has_route(y, w)):
                        contest_scores[p1] += 0.5 * contest_vals[ei1]
                        contest_scores[p2] += 0.5 * contest_vals[ei2]

    # Normalize by trains played, scale by gradient — NEGATIVE (penalty)
    for p in range(n_players):
        cars = results[p].total_cars
        if cars > 0:
            contest_scores[p] = -(contest_scores[p] / cars * cfg.contestation_gradient)
        else:
            contest_scores[p] = 0.0

    # ── 6: average dealt ticket points (positive — benefit) ──────────────
    avg_dealt_pts: list[float] = []
    for tickets in dealt:
        if tickets:
            avg_dealt_pts.append(
                sum(t.points for t in tickets) / len(tickets) * cfg.ticket_points_gradient
            )
        else:
            avg_dealt_pts.append(0.0)

    # ── 7 & 8: compatibility and compatibility skew ──────────────────────
    compat_scores: list[float] = []
    compat_skews: list[float] = []

    for tickets_hand in dealt:
        n_t = len(tickets_hand)
        if n_t < 2:
            compat_scores.append(0.0)
            compat_skews.append(0.0)
            continue

        # 7: full-hand k-set compatibility (computed on-the-fly)
        terminals = []
        for t in tickets_hand:
            terminals.append(t.city_a)
            terminals.append(t.city_b)
        k_path = _min_linear_path(dist, terminals)
        solo_sum = sum(dist[t.city_a][t.city_b] for t in tickets_hand)
        full_compat = float(k_path - solo_sum)

        # NEGATIVE (higher raw compat = less compatible = penalty)
        compat_scores.append(-(full_compat / n_t) * cfg.compatibility_gradient)

        # 8: skewness — uses pairwise values (measures pair distribution)
        values: list[float] = []
        for i in range(n_t):
            for j in range(i + 1, n_t):
                c = float(_compat(dist, tickets_hand[i], tickets_hand[j]))
                values.append(c)

        sq = [v * v for v in values]
        n_sq = len(sq)
        mean = sum(sq) / n_sq
        variance = sum((s - mean) ** 2 for s in sq) / n_sq
        if variance > 0:
            std = variance ** 0.5
            m3 = sum((s - mean) ** 3 for s in sq) / n_sq
            skew = abs(m3 / (std ** 3))
        else:
            skew = 0.0
        compat_skews.append(skew * cfg.compatibility_skew_gradient)

    # ── 9: difficulty-adjusted route points ───────────────────────────────
    baseline = cfg.track_length_difficulty_baseline
    difficulty_pts: list[float] = []
    for r in results:
        total = 0.0
        for eidx in r.edges:
            e = board.edges[eidx]
            total += board.track_points[e.length] * _difficulty_factor(e.length, baseline)
        difficulty_pts.append(total)

    # ── 10 & 11: raw and fairness points ─────────────────────────────────
    # difficulty_pts replaces route_pts in fairness (scaled version)
    metrics: list[PlayerMetrics] = []
    for p in range(n_players):
        raw = unused_pts[p] + ticket_pts[p] + route_pts[p]
        fairness = (
            unused_pts[p] + difficulty_pts[p] + ticket_pts[p]
            + longest_pts[p]
            + contest_scores[p]      # negative
            + avg_dealt_pts[p]       # positive
            + compat_scores[p]       # negative
            + compat_skews[p]        # positive
        )
        metrics.append(PlayerMetrics(
            unused_train_points=unused_pts[p],
            route_points=route_pts[p],
            ticket_points=ticket_pts[p],
            longest_train_points=longest_pts[p],
            contestation_score=contest_scores[p],
            avg_dealt_tickets=avg_dealt_pts[p],
            compatibility_score=compat_scores[p],
            compatibility_skew=compat_skews[p],
            difficulty_points=difficulty_pts[p],
            raw_points=raw,
            fairness_points=fairness,
        ))

    return metrics
