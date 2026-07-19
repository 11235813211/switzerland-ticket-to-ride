"""Fair ticket deal optimizer for Ticket to Ride.

Minimizes a composite cost via simulated annealing:

  cost = var(unused_train_pts)
       + var(difficulty_route_pts + longest_train_bonus)
       + var(ticket_pts)
       + var(fairness_total)
       + quality_cost

The first four terms enforce multi-dimensional fairness (no single
component can be traded off invisibly).  ``quality_cost`` is the negative
mean of gradient-weighted quality metrics (contestation, compatibility,
compat-skew, avg-dealt-tickets), rewarding deals with better overall
quality.  Gradients control both the directional push and the weight
inside ``fairness_total``.

Board-level data (contestation, APSP, compatibility matrix) is
precomputed once; per-hand Steiner tree results are cached so repeated
evaluations of the same hand are O(1).

Usage:
    python optimizer.py                          # default config
    python optimizer.py ../../configs/custom.yaml
"""

from __future__ import annotations

import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from tree_metrics import _difficulty_factor  # noqa: E402 — shared helper

import polars as pl

from models import Board, GameConfig, TreeResult
from optimal_tree import find_optimal_tree
from tree_metrics import PlayerMetrics

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ── load precomputed board data from parquet ─────────────────────────────────

def _load_contestation(board: Board, board_path: Path) -> list[float]:
    """Load per-edge contestation values from parquet, mapped to edge indices."""
    board_stem = board_path.stem
    parquet_path = _PROJECT_ROOT / "data" / "contestation" / f"{board_stem}.parquet"
    df = pl.read_parquet(parquet_path)

    # Build lookup: (city_a_name, city_b_name) -> contestation value
    lookup: dict[tuple[str, str], float] = {}
    for row in df.iter_rows(named=True):
        a, b = row["city_a"], row["city_b"]
        val = float(row["contestation"])
        lookup[(a, b)] = val
        lookup[(b, a)] = val

    # Map to edge indices
    vals: list[float] = []
    for e in board.edges:
        a_name = board.city_name(e.city_a)
        b_name = board.city_name(e.city_b)
        vals.append(lookup.get((a_name, b_name), 0.0))
    return vals


def _load_compatibility(board: Board, board_path: Path) -> list[list[int]]:
    """Load pairwise ticket compatibility matrix from parquet."""
    board_stem = board_path.stem
    parquet_path = _PROJECT_ROOT / "data" / "line_compatibility" / f"{board_stem}.parquet"
    df = pl.read_parquet(parquet_path)

    # Build label → ticket index mapping
    label_to_idx: dict[str, int] = {}
    for i, t in enumerate(board.tickets):
        label_to_idx[board.ticket_str(t)] = i

    # Column names (skip first "ticket" column)
    col_labels = df.columns[1:]
    col_indices = [label_to_idx[lbl] for lbl in col_labels]

    # Row labels from first column
    row_labels = df["ticket"].to_list()
    row_indices = [label_to_idx[lbl] for lbl in row_labels]

    n = len(board.tickets)
    matrix = [[0] * n for _ in range(n)]

    for r, row_idx in enumerate(row_indices):
        for c, col_idx in enumerate(col_indices):
            matrix[row_idx][col_idx] = int(df[r, c + 1])

    return matrix


def _load_compat_kset(board_path: Path, k: int) -> dict[frozenset[int], int]:
    """Load k-set compatibility from parquet into a frozenset→int dict."""
    board_stem = board_path.stem
    parquet_path = _PROJECT_ROOT / "data" / "line_compatibility" / f"{board_stem}_{k}.parquet"
    if not parquet_path.exists():
        return {}
    df = pl.read_parquet(parquet_path)
    result: dict[frozenset[int], int] = {}
    t_cols = [f"t{i}" for i in range(k)]
    for row in df.iter_rows(named=True):
        key = frozenset(row[c] for c in t_cols)
        result[key] = int(row["compatibility"])
    return result


# ── optimization context (precomputed, reused across all iterations) ─────────

class OptimizationContext:
    """Board-level precomputed data + TreeResult cache."""

    __slots__ = (
        "board", "cfg", "contest_vals", "compat", "compat_kset",
        "edge_pair_set", "ticket_pts", "tree_cache",
    )

    def __init__(self, board: Board, cfg: GameConfig) -> None:
        self.board = board
        self.cfg = cfg

        t0 = time.time()
        self.contest_vals = _load_contestation(board, cfg.board_path)
        t1 = time.time()
        self.compat = _load_compatibility(board, cfg.board_path)
        t2 = time.time()

        # Load k-set compat for the hand size used by this config
        tpp = cfg.tickets_per_player
        self.compat_kset: dict[frozenset[int], int] = {}
        if 3 <= tpp <= 5:
            self.compat_kset = _load_compat_kset(cfg.board_path, tpp)
        t3 = time.time()

        print(
            f"Loaded precomputed data: contestation {t1-t0:.2f}s, "
            f"compatibility(pair) {t2-t1:.2f}s"
            + (f", compatibility({tpp}-set) {t3-t2:.2f}s" if self.compat_kset else "")
        )

        self.edge_pair_set: set[tuple[int, int]] = set()
        for e in board.edges:
            self.edge_pair_set.add(
                (min(e.city_a, e.city_b), max(e.city_a, e.city_b))
            )

        self.ticket_pts = [t.points for t in board.tickets]
        self.tree_cache: dict[frozenset[int], TreeResult] = {}

    def get_tree(self, hand: frozenset[int]) -> TreeResult:
        result = self.tree_cache.get(hand)
        if result is not None:
            return result
        tickets = [self.board.tickets[i] for i in hand]
        result = find_optimal_tree(self.board, tickets, self.cfg)
        self.tree_cache[hand] = result
        return result


# ── evaluation helpers ───────────────────────────────────────────────────────

def _var(vals: list[float]) -> float:
    """Population variance of a list of values."""
    n = len(vals)
    m = sum(vals) / n
    return sum((v - m) ** 2 for v in vals) / n


@dataclass(slots=True)
class _EvalResult:
    """Internal evaluation result carrying cost + component breakdown."""
    cost: float
    metrics: list[PlayerMetrics]
    var_unused: float
    var_route_longest: float
    var_ticket: float
    var_fairness: float
    quality_cost: float


# ── fast deal evaluation ─────────────────────────────────────────────────────

def _evaluate(
    ctx: OptimizationContext,
    hands: list[frozenset[int]],
) -> _EvalResult:
    """Evaluate a deal.  Returns an _EvalResult with composite cost."""
    board = ctx.board
    cfg = ctx.cfg
    n = len(hands)

    results = [ctx.get_tree(h) for h in hands]

    # ── 1-3: basic points (from TreeResult) ──────────────────────────────
    unused_pts = [r.unused_trains * cfg.unused_train_value for r in results]
    route_pts = [float(r.track_points) for r in results]
    ticket_pts = [float(r.ticket_points) for r in results]

    # ── 4: probabilistic longest train ───────────────────────────────────
    slope = cfg.longest_train_slope
    inv = [slope / (slope + r.total_cars - r.longest_path) for r in results]
    S = sum(inv)
    if S > 0:
        longest_pts = [i / S * n * 10.0 for i in inv]
    else:
        longest_pts = [10.0] * n

    # ── 5: contestation ──────────────────────────────────────────────────
    contest = [0.0] * n
    cv = ctx.contest_vals
    eps = ctx.edge_pair_set

    # per-player edge info
    p_edges: list[set[int]] = [set(r.edges) for r in results]
    p_ep: list[list[tuple[int, int, int]]] = []
    for p in range(n):
        info = []
        for eidx in p_edges[p]:
            e = board.edges[eidx]
            info.append((e.city_a, e.city_b, eidx))
        p_ep.append(info)

    # 5a: shared routes
    edge_users: dict[int, list[int]] = {}
    for p in range(n):
        for eidx in p_edges[p]:
            edge_users.setdefault(eidx, []).append(p)

    for eidx, users in edge_users.items():
        k = len(users)
        if k < 2:
            continue
        e = board.edges[eidx]
        if n >= 4 and e.is_double:
            continue
        val = cv[eidx]
        for p in users:
            contest[p] += (k - 1) * val

    # 5b/c: parallel & shared-vertex
    for p1 in range(n):
        for p2 in range(p1 + 1, n):
            for x, y, ei1 in p_ep[p1]:
                for w, z, ei2 in p_ep[p2]:
                    if ei1 == ei2:
                        continue
                    if {x, y} & {w, z}:
                        contest[p1] += 0.5 * cv[ei1]
                        contest[p2] += 0.5 * cv[ei2]
                        continue
                    if ((min(x, w), max(x, w)) in eps and
                            (min(y, z), max(y, z)) in eps) or \
                       ((min(x, z), max(x, z)) in eps and
                            (min(y, w), max(y, w)) in eps):
                        contest[p1] += 0.5 * cv[ei1]
                        contest[p2] += 0.5 * cv[ei2]

    # Normalize by trains played, scale by gradient — NEGATIVE (penalty)
    for p in range(n):
        cars = results[p].total_cars
        contest[p] = -(contest[p] / cars * cfg.contestation_gradient) if cars > 0 else 0.0

    # ── 6: average dealt ticket points (positive — benefit) ──────────────
    tp = ctx.ticket_pts
    avg_dealt = [
        sum(tp[i] for i in h) / len(h) * cfg.ticket_points_gradient
        for h in hands
    ]

    # ── 7 & 8: compatibility score and skew (precomputed data) ───────────
    cm = ctx.compat
    kset = ctx.compat_kset
    compat_scores: list[float] = []
    compat_skews: list[float] = []

    for hand in hands:
        idx = sorted(hand)
        nt = len(idx)

        # 7: full-hand compatibility — use k-set if available, else pairwise sum
        if kset and frozenset(idx) in kset:
            full_compat = float(kset[frozenset(idx)])
        else:
            # Fallback: sum of unique pairwise compat
            full_compat = 0.0
            for i in range(nt):
                for j in range(i + 1, nt):
                    full_compat += float(cm[idx[i]][idx[j]])

        # NEGATIVE (higher raw compat = less compatible = penalty)
        compat_scores.append(-(full_compat / nt) * cfg.compatibility_gradient)

        # 8: skewness — always uses pairwise values (measures pair distribution)
        values: list[float] = []
        for i in range(nt):
            for j in range(i + 1, nt):
                values.append(float(cm[idx[i]][idx[j]]))

        if len(values) < 2:
            compat_skews.append(0.0)
            continue

        sq = [v * v for v in values]
        n_sq = len(sq)
        mean_sq = sum(sq) / n_sq
        var = sum((s - mean_sq) ** 2 for s in sq) / n_sq
        if var > 0:
            std = var ** 0.5
            m3 = sum((s - mean_sq) ** 3 for s in sq) / n_sq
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

    # ── 10 & 11: aggregate ───────────────────────────────────────────────
    # difficulty_pts replaces route_pts in fairness (scaled version)
    metrics: list[PlayerMetrics] = []
    for p in range(n):
        raw = unused_pts[p] + ticket_pts[p] + route_pts[p]
        fairness = (
            unused_pts[p] + difficulty_pts[p] + ticket_pts[p]
            + longest_pts[p]
            + contest[p]             # negative
            + avg_dealt[p]           # positive
            + compat_scores[p]       # negative
            + compat_skews[p]        # positive
        )
        metrics.append(PlayerMetrics(
            unused_train_points=unused_pts[p],
            route_points=route_pts[p],
            ticket_points=ticket_pts[p],
            longest_train_points=longest_pts[p],
            contestation_score=contest[p],
            avg_dealt_tickets=avg_dealt[p],
            compatibility_score=compat_scores[p],
            compatibility_skew=compat_skews[p],
            difficulty_points=difficulty_pts[p],
            raw_points=raw,
            fairness_points=fairness,
        ))

    # ── multi-component cost ──────────────────────────────────────────────
    unused_vals = [m.unused_train_points for m in metrics]
    route_long_vals = [m.difficulty_points + m.longest_train_points for m in metrics]
    ticket_vals = [m.ticket_points for m in metrics]
    fairness_vals = [m.fairness_points for m in metrics]

    v_unused = _var(unused_vals)
    v_route_long = _var(route_long_vals)
    v_ticket = _var(ticket_vals)
    v_fairness = _var(fairness_vals)

    # Quality direction: reward better overall quality.
    # Quality metrics already have gradients and signs baked in
    # (negative = penalty, positive = benefit).  Negating the mean
    # turns "higher quality → lower cost".
    quality_mean = sum(
        m.contestation_score + m.avg_dealt_tickets
        + m.compatibility_score + m.compatibility_skew
        for m in metrics
    ) / n
    quality_cost = -quality_mean

    cost = v_unused + v_route_long + v_ticket + v_fairness + quality_cost

    return _EvalResult(
        cost=cost,
        metrics=metrics,
        var_unused=v_unused,
        var_route_longest=v_route_long,
        var_ticket=v_ticket,
        var_fairness=v_fairness,
        quality_cost=quality_cost,
    )


# ── result type ──────────────────────────────────────────────────────────────

@dataclass(slots=True)
class DealResult:
    hands: list[list[int]]
    player_names: list[str]
    metrics: list[PlayerMetrics]
    cost: float               # composite cost (what SA minimizes)
    var_unused: float
    var_route_longest: float
    var_ticket: float
    var_fairness: float
    quality_cost: float
    deviation: float          # std dev of fairness (convenience)
    iterations: int
    cache_size: int
    elapsed: float


# ── optimizer ────────────────────────────────────────────────────────────────

def optimize(board: Board, cfg: GameConfig) -> DealResult:
    """Find the fairest ticket deal via simulated annealing."""
    rng = random.Random(cfg.seed)
    ctx = OptimizationContext(board, cfg)

    n = cfg.num_players
    tpp = cfg.tickets_per_player
    n_tickets = len(board.tickets)

    if n * tpp > n_tickets:
        raise ValueError(
            f"Need {n*tpp} tickets ({n}×{tpp}) but board only has {n_tickets}"
        )

    # ── initialise: snake draft by ticket value ──────────────────────────
    order = sorted(
        range(n_tickets), key=lambda i: board.tickets[i].points, reverse=True
    )
    hands_list: list[list[int]] = [[] for _ in range(n)]
    dealt: set[int] = set()

    for rnd in range(tpp):
        player_order = list(range(n)) if rnd % 2 == 0 else list(range(n - 1, -1, -1))
        for p in player_order:
            for t in order:
                if t not in dealt:
                    hands_list[p].append(t)
                    dealt.add(t)
                    break

    hands = [frozenset(h) for h in hands_list]
    pool = set(range(n_tickets)) - dealt

    print(
        f"\nOptimizing: {n} players × {tpp} tickets from {n_tickets}  "
        f"({cfg.iterations} iterations)"
    )
    sys.stdout.write("Computing initial trees...")
    sys.stdout.flush()
    t_init = time.time()
    cur = _evaluate(ctx, hands)
    print(f" done ({time.time()-t_init:.1f}s)")
    print(f"Initial cost: {cur.cost:.2f}  (fairness σ = {cur.var_fairness**0.5:.2f})\n")

    best = cur
    best_hands = list(hands)

    # ── SA schedule ──────────────────────────────────────────────────────
    T_start = max(cur.cost * 0.3, 1.0)
    T_end = 0.001
    alpha = (T_end / T_start) ** (1.0 / max(cfg.iterations, 1))
    T = T_start

    no_improve = 0
    t_start = time.time()

    for it in range(cfg.iterations):
        # ── propose move ─────────────────────────────────────────────────
        if pool and rng.random() < 0.5:
            # swap one player ticket with pool
            p = rng.randrange(n)
            t_out = rng.choice(list(hands[p]))
            t_in = rng.choice(list(pool))
            new_hands = list(hands)
            new_hands[p] = (hands[p] - {t_out}) | {t_in}
            new_pool = (pool - {t_in}) | {t_out}
        else:
            # swap between two players
            p1, p2 = rng.sample(range(n), 2)
            t1 = rng.choice(list(hands[p1]))
            t2 = rng.choice(list(hands[p2]))
            new_hands = list(hands)
            new_hands[p1] = (hands[p1] - {t1}) | {t2}
            new_hands[p2] = (hands[p2] - {t2}) | {t1}
            new_pool = pool

        new = _evaluate(ctx, new_hands)

        delta = new.cost - cur.cost
        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
            hands = new_hands
            pool = new_pool
            cur = new

            if new.cost < best.cost:
                best = new
                best_hands = list(hands)
                no_improve = 0
            else:
                no_improve += 1
        else:
            no_improve += 1

        T *= alpha

        # ── restart from best if stuck ───────────────────────────────────
        if no_improve > cfg.iterations // 5:
            hands = list(best_hands)
            pool = set(range(n_tickets)) - set().union(*best_hands)
            cur = best
            no_improve = 0
            T = max(T, T_start * 0.1)

        # ── progress bar ──────────────────────────────────────────────────
        if (it + 1) % max(1, cfg.iterations // 40) == 0 or it == cfg.iterations - 1:
            elapsed = time.time() - t_start
            frac = (it + 1) / cfg.iterations
            eta = elapsed / frac * (1 - frac) if frac > 0 else 0
            bar_w = 30
            filled = int(bar_w * frac)
            bar = "\u2588" * filled + "\u2591" * (bar_w - filled)
            sys.stdout.write(
                f"\r  [{bar}] {frac*100:5.1f}% | "
                f"{elapsed:.0f}s elapsed | ~{eta:.0f}s left | "
                f"best={best.cost:.3f} T={T:.4f} "
                f"cache={len(ctx.tree_cache)}"
            )
            sys.stdout.flush()

    elapsed = time.time() - t_start
    print()  # newline after progress bar

    return DealResult(
        hands=[sorted(h) for h in best_hands],
        player_names=cfg.players[:n],
        metrics=best.metrics,
        cost=best.cost,
        var_unused=best.var_unused,
        var_route_longest=best.var_route_longest,
        var_ticket=best.var_ticket,
        var_fairness=best.var_fairness,
        quality_cost=best.quality_cost,
        deviation=best.var_fairness ** 0.5,
        iterations=cfg.iterations,
        cache_size=len(ctx.tree_cache),
        elapsed=elapsed,
    )


# ── pretty-print ─────────────────────────────────────────────────────────────

def print_deal(board: Board, result: DealResult) -> None:
    """Print the optimized deal and per-player metrics."""
    print("=" * 68)
    print("OPTIMIZED DEAL")
    print("=" * 68)
    print(
        f"  cost: {result.cost:.3f}  |  "
        f"{result.iterations} iters in {result.elapsed:.1f}s  |  "
        f"cache: {result.cache_size} hands"
    )

    for name, hand, m in zip(result.player_names, result.hands, result.metrics):
        print(f"\n{'─' * 68}")
        print(f"  {name}")
        print(f"{'─' * 68}")
        print(f"  Tickets dealt:")
        for i in hand:
            t = board.tickets[i]
            print(f"    {board.ticket_str(t)}")
        print()
        print(f"    unused_train_pts:  {m.unused_train_points:>7.1f}")
        print(f"    route_pts:         {m.route_points:>7.1f}")
        print(f"    ticket_pts:        {m.ticket_points:>7.1f}")
        print(f"    longest_train_pts: {m.longest_train_points:>7.1f}")
        print(f"    contestation:      {m.contestation_score:>7.3f}")
        print(f"    avg_dealt_tickets: {m.avg_dealt_tickets:>7.1f}")
        print(f"    compatibility:     {m.compatibility_score:>7.1f}")
        print(f"    compat_skew:       {m.compatibility_skew:>7.3f}")
        print(f"    difficulty_pts:    {m.difficulty_points:>7.1f}")
        print(f"    {'─' * 30}")
        print(f"    raw_points:        {m.raw_points:>7.1f}")
        print(f"    fairness_points:   {m.fairness_points:>7.1f}")

    fair = [m.fairness_points for m in result.metrics]
    print(f"\n{'=' * 68}")
    print(
        f"  Component σ:  unused={result.var_unused**0.5:.2f}  "
        f"route+longest={result.var_route_longest**0.5:.2f}  "
        f"ticket={result.var_ticket**0.5:.2f}  "
        f"fairness={result.deviation:.2f}"
    )
    if result.quality_cost != 0:
        print(f"  Quality cost: {result.quality_cost:+.3f}")
    print(
        f"  Fairness: {min(fair):.1f} – {max(fair):.1f}  "
        f"(spread {max(fair)-min(fair):.1f})  |  "
        f"total cost: {result.cost:.3f}"
    )
    print(f"{'=' * 68}\n")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    config_path = (
        sys.argv[1] if len(sys.argv) > 1
        else project_root / "configs" / "base_config.yaml"
    )
    cfg = GameConfig.load(config_path)
    board = Board(cfg.board_path)

    result = optimize(board, cfg)
    print_deal(board, result)
