"""Generate all deal output artifacts.

Directory layout under ``outputs/``:
    <timestamp>/
        admin/master.html      — full report with images, tables, metrics
        live/<Name>.html       — per-player ticket card (simple, shareable)
        backend/kept_tickets.yaml
        backend/player_state.json

Only one timestamped run folder lives in outputs/ at a time.
Previous runs are moved into outputs/archive/ automatically.
"""

from __future__ import annotations

import base64
import json
import shutil
import sys
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "board_visualization"))

from models import Board, GameConfig, Ticket, TreeResult  # noqa: E402
from optimizer import DealResult  # noqa: E402
from tree_metrics import PlayerMetrics  # noqa: E402

from ticket_visualization import TICKET_COLORS, CITY_INACTIVE  # noqa: E402
from tree_visualization import ROUTE_COLOR, ROUTE_OUTLINE, CITY_ACTIVE  # noqa: E402
from trees_visualization import draw_all_trees  # noqa: E402


# ── image helpers ────────────────────────────────────────────────────────────

def _board_img(board: Board) -> np.ndarray:
    img = cv2.imread(str(board.board_image_path))
    return cv2.addWeighted(img, 0.70, np.zeros_like(img), 0.35, 0)


def _draw_player_tickets(board: Board, tickets: list[Ticket]) -> np.ndarray:
    img = _board_img(board)
    for cidx in range(board.n):
        if cidx in board.city_coords:
            x, y = board.city_coords[cidx]
            cv2.circle(img, (x, y), 4, CITY_INACTIVE, -1, cv2.LINE_AA)
    for i, t in enumerate(tickets):
        color = TICKET_COLORS[i % len(TICKET_COLORS)]
        a, b = t.city_a, t.city_b
        if a in board.city_coords and b in board.city_coords:
            cv2.line(img, board.city_coords[a], board.city_coords[b],
                     (0, 0, 0), 9, cv2.LINE_AA)
            cv2.line(img, board.city_coords[a], board.city_coords[b],
                     color, 6, cv2.LINE_AA)
    for i, t in enumerate(tickets):
        color = TICKET_COLORS[i % len(TICKET_COLORS)]
        for cidx in (t.city_a, t.city_b):
            if cidx in board.city_coords:
                x, y = board.city_coords[cidx]
                cv2.circle(img, (x, y), 17, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 14, color, -1, cv2.LINE_AA)
    return img


def _draw_player_tree(board: Board, result: TreeResult) -> np.ndarray:
    img = _board_img(board)
    cities_in_tree: set[int] = set()
    for eidx in result.edges:
        e = board.edges[eidx]
        cities_in_tree.add(e.city_a)
        cities_in_tree.add(e.city_b)
    for eidx in result.edges:
        e = board.edges[eidx]
        if e.city_a in board.city_coords and e.city_b in board.city_coords:
            pt1, pt2 = board.city_coords[e.city_a], board.city_coords[e.city_b]
            cv2.line(img, pt1, pt2, ROUTE_OUTLINE, 12, cv2.LINE_AA)
            cv2.line(img, pt1, pt2, ROUTE_COLOR, 8, cv2.LINE_AA)
    for cidx in range(board.n):
        if cidx not in board.city_coords:
            continue
        x, y = board.city_coords[cidx]
        if cidx in cities_in_tree:
            cv2.circle(img, (x, y), 8, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 6, CITY_ACTIVE, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (x, y), 4, CITY_INACTIVE, -1, cv2.LINE_AA)
    all_tickets = list(result.completed) + list(result.dropped)
    for i, t in enumerate(all_tickets):
        color = TICKET_COLORS[i % len(TICKET_COLORS)]
        for cidx in (t.city_a, t.city_b):
            if cidx in board.city_coords:
                x, y = board.city_coords[cidx]
                cv2.circle(img, (x, y), 17, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 14, color, -1, cv2.LINE_AA)
    return img


def _img_to_data_uri(img_bgr: np.ndarray, *, quality: int = 85) -> str:
    _, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ── folder management ────────────────────────────────────────────────────────

def _prepare_output_dir(outputs_root: Path) -> Path:
    """Create a timestamped run folder, archiving any previous run.

    Returns the new run folder path.
    """
    outputs_root.mkdir(parents=True, exist_ok=True)
    archive_dir = outputs_root / "archive"
    archive_dir.mkdir(exist_ok=True)

    # Move any existing non-archive folders into archive/
    for item in sorted(outputs_root.iterdir()):
        if item.name == "archive" or not item.is_dir():
            continue
        dest = archive_dir / item.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(item), str(dest))
        print(f"Archived previous run: {item.name}")

    # Clean stray files (e.g. old deal_summary.html)
    for item in outputs_root.iterdir():
        if item.is_file():
            item.unlink()

    # Create new timestamped folder
    ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir = outputs_root / ts
    (run_dir / "admin").mkdir(parents=True)
    (run_dir / "live").mkdir()
    (run_dir / "backend").mkdir()

    return run_dir


# ── per-player live HTML ─────────────────────────────────────────────────────

_PLAYER_CSS = """\
body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 30px 40px;
       background: #1a1a2e; color: #e0e0e0; }
h1 { color: #f0c040; }
table { border-collapse: separate; border-spacing: 0; margin: 16px 0;
        border-radius: 8px; overflow: hidden; border: 1px solid #333; }
th, td { padding: 8px 16px; border-bottom: 1px solid #2a2a44; }
th { background: #16213e; color: #f0c040; text-align: left; font-weight: 700; }
td { background: #1a1a2e; }
tr:nth-child(odd) td { background: #1e1e38; }
tr:nth-child(even) td { background: #16213e; }
tr:last-child td { border-bottom: none; }
.num { color: #f0c040; font-weight: bold; }
"""


def _write_player_html(
    board: Board,
    name: str,
    tickets: list[Ticket],
    live_dir: Path,
) -> Path:
    """Write a simple per-player ticket card to live/<Name>.html."""
    parts = [f"""\
<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<title>{name}'s Tickets</title>
<style>{_PLAYER_CSS}</style>
</head><body>
<h1>{name}'s Tickets</h1>
<table>
<tr><th>#</th><th>City A</th><th>City B</th><th>Points</th></tr>
"""]
    for i, t in enumerate(tickets, 1):
        parts.append(
            f"<tr><td class='num'>#{i}</td>"
            f"<td>{board.city_name(t.city_a)}</td>"
            f"<td>{board.city_name(t.city_b)}</td>"
            f"<td>{t.points}</td></tr>\n"
        )
    parts.append("</table>\n</body></html>")
    out = live_dir / f"{name}.html"
    out.write_text("".join(parts), encoding="utf-8")
    return out


# ── backend files ────────────────────────────────────────────────────────────

def _write_backend(
    board: Board,
    deal: DealResult,
    results: list[TreeResult],
    backend_dir: Path,
) -> None:
    """Write kept_tickets.yaml and player_state.json."""
    n = len(deal.player_names)

    # ── kept_tickets.yaml ────────────────────────────────────────────────
    kt: dict[str, list[dict]] = {}
    for p in range(n):
        name = deal.player_names[p]
        tickets = [board.tickets[i] for i in deal.hands[p]]
        kt[name] = [
            {
                "num": i + 1,
                "city_a": board.city_name(t.city_a),
                "city_b": board.city_name(t.city_b),
                "points": t.points,
            }
            for i, t in enumerate(tickets)
        ]
    (backend_dir / "kept_tickets.yaml").write_text(
        yaml.dump(kt, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )

    # ── player_state.json ────────────────────────────────────────────────
    players = []
    for p in range(n):
        r = results[p]
        m = deal.metrics[p]
        tickets = [board.tickets[i] for i in deal.hands[p]]
        players.append({
            "name": deal.player_names[p],
            "tickets": [
                {
                    "num": i + 1,
                    "city_a": board.city_name(t.city_a),
                    "city_b": board.city_name(t.city_b),
                    "points": t.points,
                }
                for i, t in enumerate(tickets)
            ],
            "tree_result": {
                "edges_used": len(r.edges),
                "total_cars": r.total_cars,
                "unused_trains": r.unused_trains,
                "track_points": r.track_points,
                "ticket_points": r.ticket_points,
                "longest_path": r.longest_path,
                "longest_train_bonus": r.longest_train_bonus,
                "total_score": r.total_score,
                "completed": [board.ticket_str(t) for t in r.completed],
                "dropped": [board.ticket_str(t) for t in r.dropped],
            },
            "metrics": asdict(m),
        })

    state = {
        "timestamp": datetime.now().isoformat(),
        "board": board.name,
        "deviation": deal.deviation,
        "iterations": deal.iterations,
        "players": players,
    }
    (backend_dir / "player_state.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8",
    )


# ── master HTML ──────────────────────────────────────────────────────────────

_PLAYER_COLORS_CSS = [
    "#e05555",   # red
    "#4ea8de",   # blue
    "#4ecb71",   # green
    "#e0a030",   # amber
    "#b070d0",   # violet
    "#50d0d0",   # cyan
]

_CSS = """\
body { font-family: 'Segoe UI', system-ui, sans-serif; margin: 30px 50px;
       background: #1a1a2e; color: #e0e0e0; line-height: 1.5; }
h1 { color: #f0c040; border-bottom: 2px solid #f0c040; padding-bottom: 10px;
     margin-bottom: 20px; font-size: 1.8em; }
h2 { color: #f0c040; margin-top: 44px; margin-bottom: 16px; font-size: 1.25em; }
h3 { color: #c0c0c0; margin-top: 28px; margin-bottom: 10px; }
p { margin: 8px 0 16px 0; }
.player-section { margin-bottom: 50px; padding-bottom: 10px;
                  border-bottom: 1px solid #333; }
.img-row { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 12px; }
.img-row img { max-width: 48%; border: 2px solid #333; border-radius: 6px; }
.combined-img img { max-width: 96%; border: 2px solid #444; border-radius: 6px;
                    margin: 12px 0; }
table { border-collapse: separate; border-spacing: 0; margin: 12px 0 24px 0;
        min-width: 500px; border-radius: 8px; overflow: hidden;
        border: 1px solid #333; }
th, td { padding: 8px 16px; text-align: right; border-bottom: 1px solid #2a2a44; }
th { background: #16213e; color: #f0c040; font-weight: 700; }
td { background: #1a1a2e; }
tr:nth-child(odd) td { background: #1e1e38; }
tr:nth-child(even) td { background: #16213e; }
tr:last-child td { border-bottom: none; }
td:first-child, th:first-child { text-align: left; }
.label { font-weight: 600; color: #c0c0c0; }
.num { color: #f0c040; font-weight: bold; }
.completed { color: #4ecb71; }
.dropped { color: #e05555; }
.metric-good { color: #4ecb71; }
.metric-bad { color: #e05555; }
.player-name { font-weight: 700; }
"""


def _generate_master_html(
    board: Board,
    cfg: GameConfig,
    deal: DealResult,
    results: list[TreeResult],
    master_path: Path,
) -> None:
    n = len(deal.player_names)
    metrics = deal.metrics

    # Generate images
    ticket_imgs: list[str] = []
    tree_imgs: list[str] = []
    for p in range(n):
        tickets = [board.tickets[i] for i in deal.hands[p]]
        ticket_imgs.append(_img_to_data_uri(_draw_player_tickets(board, tickets)))
        tree_imgs.append(_img_to_data_uri(_draw_player_tree(board, results[p])))
    combined_img = _img_to_data_uri(
        draw_all_trees(board, results, deal.player_names)
    )

    # Stat helpers
    metric_names = [f.name for f in fields(PlayerMetrics)]
    metric_labels = {
        "unused_train_points": "Unused Train Pts",
        "route_points": "Route Pts",
        "ticket_points": "Ticket Pts",
        "longest_train_points": "Longest Train Pts",
        "contestation_score": "Contestation",
        "avg_dealt_tickets": "Avg Dealt Tickets",
        "compatibility_score": "Compatibility",
        "compatibility_skew": "Compat Skew",
        "difficulty_points": "Difficulty Pts",
        "raw_points": "Raw Points",
        "fairness_points": "Fairness Points",
    }
    tree_stat_names = [
        ("total_cars", "Cars Used"),
        ("unused_trains", "Unused Trains"),
        ("track_points", "Track Points"),
        ("ticket_points", "Ticket Points"),
        ("longest_path", "Longest Path"),
        ("longest_train_bonus", "Longest Bonus"),
        ("total_score", "Tree Score"),
    ]

    def _stat_cells(values: list[float]) -> str:
        if len(values) < 2:
            m = values[0] if values else 0
            return f"<td>{m:.2f}</td><td>—</td><td>—</td>"
        m = mean(values)
        s = stdev(values)
        lo, hi = min(values), max(values)
        return (
            f"<td>{m:.2f}</td>"
            f"<td>{s:.2f}</td>"
            f"<td>{lo:.1f} – {hi:.1f}</td>"
        )

    def _val_cells(values: list[float], fmt: str = ".1f",
                   high_good: bool = True) -> str:
        """Render value cells with color coding for best/worst."""
        if not values:
            return ""
        lo, hi = min(values), max(values)
        parts = []
        for v in values:
            cls = ""
            if hi > lo:
                if v == hi:
                    cls = ' class="metric-good"' if high_good else ' class="metric-bad"'
                elif v == lo:
                    cls = ' class="metric-bad"' if high_good else ' class="metric-good"'
            parts.append(f"<td{cls}>{v:{fmt}}</td>")
        return "".join(parts)

    # Per-player color classes
    player_css_extra = "\n".join(
        f".player-{p} {{ color: {_PLAYER_COLORS_CSS[p % len(_PLAYER_COLORS_CSS)]}; }}"
        for p in range(n)
    )

    # Build HTML
    parts: list[str] = []
    parts.append(f"""\
<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<title>Deal Summary — {board.name}</title>
<style>{_CSS}
{player_css_extra}
</style>
</head><body>
<h1>Deal Summary — {board.name}</h1>
<p>
  {n} players &middot; {cfg.tickets_per_player} tickets each &middot;
  deviation &sigma; = {deal.deviation:.3f} &middot;
  {deal.iterations} iterations in {deal.elapsed:.1f}s
</p>
""")

    # Per-player sections
    for p in range(n):
        name = deal.player_names[p]
        r = results[p]
        tickets = [board.tickets[i] for i in deal.hands[p]]
        completed_set = {(t.city_a, t.city_b, t.points) for t in r.completed}

        parts.append(f'<div class="player-section">')
        parts.append(f'<h2 class="player-{p}">{name}</h2>')

        # Ticket table
        parts.append(
            "<table><tr><th>#</th><th>Route</th>"
            "<th>Points</th><th>Status</th></tr>"
        )
        for i, t in enumerate(tickets, 1):
            key = (t.city_a, t.city_b, t.points)
            if key in completed_set:
                status_html = '<span class="completed">&#10003; completed</span>'
            else:
                status_html = '<span class="dropped">&#10007; dropped</span>'
            parts.append(
                f"<tr><td class='num'>#{i}</td>"
                f"<td style='text-align:left'>"
                f"{board.city_name(t.city_a)} &rarr; {board.city_name(t.city_b)}</td>"
                f"<td>{t.points}</td>"
                f"<td style='text-align:center'>{status_html}</td></tr>"
            )
        parts.append("</table>")

        # Images
        parts.append('<div class="img-row">')
        parts.append(f'<img src="{ticket_imgs[p]}" alt="{name} tickets">')
        parts.append(f'<img src="{tree_imgs[p]}" alt="{name} tree">')
        parts.append("</div></div>")

    # Combined trees
    parts.append("<h2>All Trees Combined</h2>")
    parts.append(
        f'<div class="combined-img">'
        f'<img src="{combined_img}" alt="all trees"></div>'
    )

    # Table 1: tree result stats
    # high_good: True for points/score, False for things like unused_trains
    tree_high_good = {
        "total_cars": True, "unused_trains": False, "track_points": True,
        "ticket_points": True, "longest_path": True,
        "longest_train_bonus": True, "total_score": True,
    }
    parts.append("<h2>Tree Result Stats</h2><table><tr><th>Metric</th>")
    for pi, pn in enumerate(deal.player_names):
        parts.append(f'<th class="player-{pi}">{pn}</th>')
    parts.append("<th>Mean</th><th>&sigma;</th><th>Range</th></tr>")
    for attr, label in tree_stat_names:
        vals = [float(getattr(results[p], attr)) for p in range(n)]
        hg = tree_high_good.get(attr, True)
        parts.append(f"<tr><td class='label'>{label}</td>")
        parts.append(_val_cells(vals, ".1f", hg))
        parts.append(_stat_cells(vals) + "</tr>")
    parts.append("</table>")

    # Table 2: fairness metrics
    # Signs are now baked in: positive = good, negative = bad
    # So high_good=True for all (higher fairness_points = better,
    # contestation/compat are already negative when bad)
    fairness_high_good = {
        "unused_train_points": True, "route_points": True,
        "ticket_points": True, "longest_train_points": True,
        "contestation_score": True, "avg_dealt_tickets": True,
        "compatibility_score": True, "compatibility_skew": True,
        "difficulty_points": True,
        "raw_points": True, "fairness_points": True,
    }
    parts.append("<h2>Fairness Metrics</h2><table><tr><th>Metric</th>")
    for pi, pn in enumerate(deal.player_names):
        parts.append(f'<th class="player-{pi}">{pn}</th>')
    parts.append("<th>Mean</th><th>&sigma;</th><th>Range</th></tr>")
    for mname in metric_names:
        label = metric_labels.get(mname, mname)
        vals = [float(getattr(metrics[p], mname)) for p in range(n)]
        hg = fairness_high_good.get(mname, True)
        parts.append(f"<tr><td class='label'>{label}</td>")
        parts.append(_val_cells(vals, ".2f", hg))
        parts.append(_stat_cells(vals) + "</tr>")
    parts.append("</table>")

    # Table 3: dealt tickets (numbered)
    parts.append(
        "<h2>Dealt Tickets</h2><table>"
        "<tr><th>Player</th><th>#</th><th>Route</th>"
        "<th>Pts</th><th>Status</th></tr>"
    )
    for p in range(n):
        r = results[p]
        tickets = [board.tickets[i] for i in deal.hands[p]]
        completed_set_p = {(t.city_a, t.city_b, t.points) for t in r.completed}
        for i, t in enumerate(tickets, 1):
            key = (t.city_a, t.city_b, t.points)
            if key in completed_set_p:
                st = '<span class="completed">&#10003;</span>'
            else:
                st = '<span class="dropped">&#10007;</span>'
            name_cell = (
                f"<td class='label player-name player-{p}'>"
                f"{deal.player_names[p]}</td>"
                if i == 1
                else f"<td></td>"
            )
            parts.append(
                f"<tr>{name_cell}"
                f"<td class='num'>#{i}</td>"
                f"<td style='text-align:left'>"
                f"{board.city_name(t.city_a)} &rarr; {board.city_name(t.city_b)}</td>"
                f"<td>{t.points}</td>"
                f"<td style='text-align:center'>{st}</td></tr>"
            )
    parts.append("</table></body></html>")

    html = "\n".join(parts)
    master_path.write_text(html, encoding="utf-8")
    print(f"Wrote {master_path}  ({len(html):,} bytes)")


# ── public entry point ───────────────────────────────────────────────────────

def generate_outputs(
    board: Board,
    cfg: GameConfig,
    deal: DealResult,
    results: list[TreeResult],
    outputs_root: Path,
) -> Path:
    """Generate all output artifacts and return the run folder path."""
    run_dir = _prepare_output_dir(outputs_root)
    n = len(deal.player_names)

    # admin/master.html
    _generate_master_html(
        board, cfg, deal, results, run_dir / "admin" / "master.html"
    )

    # live/<Name>.html
    for p in range(n):
        name = deal.player_names[p]
        tickets = [board.tickets[i] for i in deal.hands[p]]
        path = _write_player_html(board, name, tickets, run_dir / "live")
        print(f"Wrote {path}")

    # backend/
    _write_backend(board, deal, results, run_dir / "backend")
    print(f"Wrote {run_dir / 'backend' / 'kept_tickets.yaml'}")
    print(f"Wrote {run_dir / 'backend' / 'player_state.json'}")

    print(f"\nAll outputs in: {run_dir}")
    return run_dir
