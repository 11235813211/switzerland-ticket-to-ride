"""Generate output artifacts for Switzerland Ticket to Ride.

Directory layout under ``outputs/``:
    <timestamp>/
        live/<Name>.html       -- per-player interactive page
        backend/kept_tickets.yaml
        backend/player_state.json
        backend/deal.json      -- deck state + ticket mappings

Only one timestamped run folder lives in outputs/ at a time.
Previous runs are moved into outputs/archive/ automatically.
"""

from __future__ import annotations

import base64
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

# Board image scale factor for HTML embedding
IMG_SCALE = 0.4


# ── folder management ────────────────────────────────────────────────────────

def prepare_output_dir(outputs_root: Path) -> Path:
    """Create a timestamped run folder, archiving any previous run."""
    outputs_root.mkdir(parents=True, exist_ok=True)
    archive_dir = outputs_root / "archive"
    archive_dir.mkdir(exist_ok=True)

    for item in sorted(outputs_root.iterdir()):
        if item.name == "archive" or not item.is_dir():
            continue
        dest = archive_dir / item.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(item), str(dest))
        print(f"  Archived previous run: {item.name}")

    for item in outputs_root.iterdir():
        if item.is_file():
            item.unlink()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = outputs_root / ts
    (run_dir / "live").mkdir(parents=True)
    (run_dir / "backend").mkdir()
    return run_dir


# ── image helpers ────────────────────────────────────────────────────────────

def load_board_image_b64(
    board_image_path: Path, scale: float = IMG_SCALE,
) -> tuple[str, int, int]:
    """Load board image, resize, darken, return (data_uri, width, height)."""
    img = cv2.imread(str(board_image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {board_image_path}")
    h, w = img.shape[:2]
    nw, nh = int(w * scale), int(h * scale)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    img = cv2.addWeighted(img, 0.88, np.zeros_like(img), 0.12, 0)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 78])
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", nw, nh


def scale_coords(
    city_coords_list: list[dict], scale: float = IMG_SCALE,
) -> dict[str, list[int]]:
    """Convert city_coords list to {name: [x, y]} scaled."""
    return {
        entry["city"]: [int(entry["x"] * scale), int(entry["y"] * scale)]
        for entry in city_coords_list
    }


# ── HTML generation ──────────────────────────────────────────────────────────

_CSS = """\
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #121225; color: #e0e0e0;
    padding: 20px 28px;
}
h1 { color: #f0c040; margin-bottom: 12px; font-size: 1.6em; }
.controls {
    display: flex; align-items: center; gap: 16px;
    margin-top: 18px; margin-bottom: 12px; flex-wrap: wrap;
}
.controls select, .controls input {
    font-size: 16px; padding: 8px 12px;
    background: #1e1e38; color: #e0e0e0;
    border: 1px solid #444; border-radius: 6px;
}
.controls input[type=number] { width: 64px; }
.controls select:focus, .controls input:focus { outline: none; border-color: #f0c040; }
.controls label { font-size: 14px; color: #aaa; }
.search-wrap { position: relative; }
.suggestions {
    position: absolute; top: 100%; left: 0; right: 0;
    background: #1e1e38; border: 1px solid #555; border-radius: 0 0 6px 6px;
    max-height: 220px; overflow-y: auto; z-index: 50; display: none;
}
.suggestions div {
    padding: 8px 12px; cursor: pointer; font-size: 15px;
}
.suggestions div:hover, .suggestions div.active { background: #333; color: #f0c040; }
.map-wrap {
    position: relative; display: inline-block;
    border: 2px solid #333; border-radius: 6px; overflow: hidden;
    max-width: 100%;
}
canvas { display: block; max-width: 100%; height: auto; }
table {
    border-collapse: separate; border-spacing: 0;
    border-radius: 8px; overflow: hidden; border: 1px solid #333;
    width: 100%;
}
th, td { padding: 7px 14px; border-bottom: 1px solid #2a2a44; text-align: left; }
th { background: #16213e; color: #f0c040; font-weight: 700; }
td { background: #1a1a2e; }
tr:nth-child(odd) td { background: #1e1e38; }
tr:nth-child(even) td { background: #16213e; }
tr:last-child td { border-bottom: none; }
.num { color: #f0c040; font-weight: bold; }
.panel { margin-top: 10px; }
#routes-controls { display: none; }
#route-info { margin-top: 10px; font-size: 14px; }
@media (max-width: 600px) {
    body { padding: 12px 10px; }
    h1 { font-size: 1.3em; }
    th, td { padding: 8px 10px; font-size: 15px; }
    .controls select, .controls input { font-size: 16px; padding: 10px 12px; }
    .controls label { font-size: 15px; }
    .suggestions div { padding: 10px 12px; font-size: 16px; }
    #route-info th, #route-info td { font-size: 15px; }
}
"""

_JS_TEMPLATE = """\
(function() {
const BOARD_IMG_SRC = __BOARD_IMG_SRC__;
const W = __W__;
const H = __H__;
const COORDS = __COORDS__;
const TICKETS = __TICKETS__;
const ROUTES = __ROUTES__;
const CITY_NAMES = Object.keys(COORDS).sort();

const TICKET_COLORS = [
    '#ff4444','#44bbff','#33dd55','#ffaa33','#bb55ff',
    '#ff44bb','#33eebb','#eeee33','#ff8844','#5588ff'
];

// Compute global min/max route length for filter defaults
const allLens = ROUTES.map(r => r[2]);
const ROUTE_MIN = Math.min(...allLens), ROUTE_MAX = Math.max(...allLens);

const canvas = document.getElementById('map-canvas');
const ctx = canvas.getContext('2d');
canvas.width = W;
canvas.height = H;

const modeSelect = document.getElementById('mode-select');
const routesCtrl = document.getElementById('routes-controls');
const cityInput = document.getElementById('city-input');
const sugBox = document.getElementById('city-suggestions');
const routeInfo = document.getElementById('route-info');
const minLenInput = document.getElementById('min-len');
const maxLenInput = document.getElementById('max-len');

// Set filter defaults (max defaults to 8 for usability)
minLenInput.value = ROUTE_MIN;
minLenInput.min = ROUTE_MIN; minLenInput.max = ROUTE_MAX;
maxLenInput.value = Math.min(8, ROUTE_MAX);
maxLenInput.min = ROUTE_MIN; maxLenInput.max = ROUTE_MAX;

let boardImg = new Image();
let selectedCity = '';

function stripAccents(s) {
    return s.normalize('NFD').replace(/[\\u0300-\\u036f]/g, '');
}
function getMinLen() { return parseInt(minLenInput.value) || ROUTE_MIN; }
function getMaxLen() { return parseInt(maxLenInput.value) || ROUTE_MAX; }

boardImg.onload = () => redraw();
boardImg.src = BOARD_IMG_SRC;

function redraw() {
    ctx.drawImage(boardImg, 0, 0, W, H);
    ctx.fillStyle = 'rgba(0,0,0,0.12)';
    ctx.fillRect(0, 0, W, H);

    if (modeSelect.value === 'tickets') {
        drawTickets();
    } else {
        drawRoutes();
    }
    drawCityDots();
}

function drawTickets() {
    for (let i = 0; i < TICKETS.length; i++) {
        const t = TICKETS[i];
        const a = COORDS[t.from], b = COORDS[t.to];
        if (!a || !b) continue;
        const c = TICKET_COLORS[i % TICKET_COLORS.length];
        ctx.strokeStyle = '#000';
        ctx.lineWidth = 8;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        ctx.strokeStyle = c;
        ctx.lineWidth = 5;
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
    }
    for (let i = 0; i < TICKETS.length; i++) {
        const t = TICKETS[i];
        const c = TICKET_COLORS[i % TICKET_COLORS.length];
        for (const name of [t.from, t.to]) {
            const p = COORDS[name];
            if (!p) continue;
            ctx.beginPath(); ctx.arc(p[0], p[1], 10, 0, Math.PI*2);
            ctx.fillStyle = '#000'; ctx.fill();
            ctx.beginPath(); ctx.arc(p[0], p[1], 8, 0, Math.PI*2);
            ctx.fillStyle = c; ctx.fill();
        }
    }
}

function drawRoutes() {
    if (!selectedCity) return;
    const cp = COORDS[selectedCity];
    if (!cp) return;
    const lo = getMinLen(), hi = getMaxLen();
    const connected = ROUTES.filter(r =>
        (r[0] === selectedCity || r[1] === selectedCity) && r[2] >= lo && r[2] <= hi
    );
    for (const r of connected) {
        const other = r[0] === selectedCity ? r[1] : r[0];
        const op = COORDS[other];
        if (!op) continue;
        const len = r[2];
        ctx.strokeStyle = '#000';
        ctx.lineWidth = 8;
        ctx.beginPath(); ctx.moveTo(cp[0], cp[1]); ctx.lineTo(op[0], op[1]); ctx.stroke();
        ctx.strokeStyle = '#ffee44';
        ctx.lineWidth = 5;
        ctx.beginPath(); ctx.moveTo(cp[0], cp[1]); ctx.lineTo(op[0], op[1]); ctx.stroke();
        // length label at midpoint
        const mx = (cp[0] + op[0]) / 2, my = (cp[1] + op[1]) / 2;
        ctx.font = 'bold 15px sans-serif';
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        const txt = String(len);
        const tw = ctx.measureText(txt).width + 10;
        ctx.fillStyle = 'rgba(0,0,0,0.85)';
        const rx = mx - tw/2, ry = my - 11;
        ctx.beginPath();
        ctx.moveTo(rx+4, ry); ctx.lineTo(rx+tw-4, ry);
        ctx.quadraticCurveTo(rx+tw, ry, rx+tw, ry+4);
        ctx.lineTo(rx+tw, ry+18);
        ctx.quadraticCurveTo(rx+tw, ry+22, rx+tw-4, ry+22);
        ctx.lineTo(rx+4, ry+22);
        ctx.quadraticCurveTo(rx, ry+22, rx, ry+18);
        ctx.lineTo(rx, ry+4);
        ctx.quadraticCurveTo(rx, ry, rx+4, ry);
        ctx.fill();
        ctx.fillStyle = '#fff';
        ctx.fillText(txt, mx, my);
    }
    // highlight selected city
    ctx.beginPath(); ctx.arc(cp[0], cp[1], 14, 0, Math.PI*2);
    ctx.fillStyle = '#000'; ctx.fill();
    ctx.beginPath(); ctx.arc(cp[0], cp[1], 11, 0, Math.PI*2);
    ctx.fillStyle = '#f0c040'; ctx.fill();
    updateRouteTable(connected);
}

function updateRouteTable(connected) {
    if (!connected.length) {
        routeInfo.innerHTML = '<em>No routes from this city in that length range.</em>';
        return;
    }
    let html = '<table><tr><th>To</th><th>Length</th></tr>';
    const sorted = connected.slice().sort((a,b) => {
        const oa = a[0] === selectedCity ? a[1] : a[0];
        const ob = b[0] === selectedCity ? b[1] : b[0];
        return oa.localeCompare(ob);
    });
    for (const r of sorted) {
        const other = r[0] === selectedCity ? r[1] : r[0];
        html += '<tr><td>'+other+'</td><td class="num">'+r[2]+'</td></tr>';
    }
    html += '</table>';
    routeInfo.innerHTML = html;
}

function drawCityDots() {
    ctx.font = '13px sans-serif';
    ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
    for (const [name, pos] of Object.entries(COORDS)) {
        const isSelected = (modeSelect.value === 'routes' && name === selectedCity);
        if (!isSelected) {
            ctx.beginPath(); ctx.arc(pos[0], pos[1], 4, 0, Math.PI*2);
            ctx.fillStyle = '#cc3333'; ctx.fill();
        }
        ctx.fillStyle = 'rgba(0,0,0,0.65)';
        ctx.fillRect(pos[0]+5, pos[1]-16, ctx.measureText(name).width+6, 17);
        ctx.fillStyle = '#ddd';
        ctx.fillText(name, pos[0]+8, pos[1]-2);
    }
}

// Mode switching — ticket table always visible; toggle routes controls
modeSelect.addEventListener('change', () => {
    const isRoutes = modeSelect.value === 'routes';
    routesCtrl.style.display = isRoutes ? 'flex' : 'none';
    redraw();
});

// Min/max length filter changes trigger redraw
minLenInput.addEventListener('change', redraw);
maxLenInput.addEventListener('change', redraw);

// City search autocomplete
cityInput.addEventListener('input', () => {
    const q = stripAccents(cityInput.value.trim().toLowerCase());
    if (!q) { sugBox.style.display = 'none'; return; }
    const matches = CITY_NAMES.filter(n => stripAccents(n.toLowerCase()).includes(q)).slice(0, 8);
    if (!matches.length) { sugBox.style.display = 'none'; return; }
    sugBox.innerHTML = matches.map(m => '<div data-city="'+m+'">'+m+'</div>').join('');
    sugBox.style.display = 'block';
});

sugBox.addEventListener('click', (e) => {
    const city = e.target.dataset.city;
    if (city) selectCity(city);
});

cityInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
        const q = stripAccents(cityInput.value.trim().toLowerCase());
        const match = CITY_NAMES.find(n => stripAccents(n.toLowerCase()).startsWith(q))
                   || CITY_NAMES.find(n => stripAccents(n.toLowerCase()).includes(q));
        if (match) selectCity(match);
    }
});

function selectCity(name) {
    selectedCity = name;
    cityInput.value = name;
    sugBox.style.display = 'none';
    redraw();
}

// Click map to select nearest city (routes mode only)
canvas.addEventListener('click', (e) => {
    if (modeSelect.value !== 'routes') return;
    const rect = canvas.getBoundingClientRect();
    const sx = canvas.width / rect.width, sy = canvas.height / rect.height;
    const cx = (e.clientX - rect.left) * sx, cy = (e.clientY - rect.top) * sy;
    let best = null, bestD = Infinity;
    for (const [name, pos] of Object.entries(COORDS)) {
        const d = Math.hypot(pos[0]-cx, pos[1]-cy);
        if (d < bestD) { bestD = d; best = name; }
    }
    if (best && bestD < 40) selectCity(best);
});

// Auto-reload via SSE (silent fail when not hosted)
try {
    const es = new EventSource('/events');
    es.onmessage = () => location.reload();
    es.onerror = () => {};
} catch(e) {}

})();
"""


def _build_player_html(
    player_name: str,
    tickets: list[dict],
    all_routes: list,
    city_coords_scaled: dict[str, list[int]],
    board_img_b64: str,
    img_w: int,
    img_h: int,
) -> str:
    """Build a self-contained interactive HTML page for one player.

    *tickets*: list of {num, from, to, points} dicts (display-order).
    *all_routes*: raw route list from board YAML.
    """
    tickets_json = json.dumps(tickets)
    routes_json = json.dumps(all_routes)
    coords_json = json.dumps(city_coords_scaled)

    js = _JS_TEMPLATE
    js = js.replace("__BOARD_IMG_SRC__", json.dumps(board_img_b64))
    js = js.replace("__W__", str(img_w))
    js = js.replace("__H__", str(img_h))
    js = js.replace("__COORDS__", coords_json)
    js = js.replace("__TICKETS__", tickets_json)
    js = js.replace("__ROUTES__", routes_json)

    rows = []
    for t in tickets:
        rows.append(
            f"<tr><td class='num'>#{t['num']}</td>"
            f"<td>{t['from']}</td><td>{t['to']}</td>"
            f"<td>{t['points']}</td></tr>"
        )
    ticket_table = "\n".join(rows)

    return f"""\
<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>{player_name}'s Tickets</title>
<style>{_CSS}</style>
</head><body>
<h1>{player_name}'s Tickets</h1>
<div id="tickets-panel" class="panel">
  <table>
    <tr><th>#</th><th>From</th><th>To</th><th>Pts</th></tr>
    {ticket_table}
  </table>
</div>
<div class="controls">
  <select id="mode-select">
    <option value="tickets" selected>Tickets</option>
    <option value="routes">Routes</option>
  </select>
</div>
<div id="routes-controls" class="controls" style="display:none">
  <div class="search-wrap">
    <input id="city-input" type="text" placeholder="Search city..." autocomplete="off">
    <div id="city-suggestions" class="suggestions"></div>
  </div>
  <label>Min len <input id="min-len" type="number"></label>
  <label>Max len <input id="max-len" type="number"></label>
</div>
<div class="map-wrap">
  <canvas id="map-canvas"></canvas>
</div>
<div id="route-info" class="panel"></div>
<script>{js}</script>
</body></html>
"""


# ── backend file writers ─────────────────────────────────────────────────────

def write_kept_tickets(
    players: list[str],
    hands: dict[str, list[int]],
    backend_dir: Path,
) -> None:
    """Write kept_tickets.yaml -- each player maps to list of display numbers."""
    kt: dict[str, list[int]] = {}
    for p in players:
        kt[p] = list(range(1, len(hands[p]) + 1))
    (backend_dir / "kept_tickets.yaml").write_text(
        yaml.dump(kt, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )


def write_player_state(
    players: list[str],
    hands: dict[str, list[int]],
    tickets_min: int,
    backend_dir: Path,
) -> None:
    """Write initial player_state.json -- all tickets pending in draw 0."""
    state: dict = {}
    for p in players:
        nums = list(range(1, len(hands[p]) + 1))
        state[p] = {
            "0": {
                "locked": {"kept": [], "discarded": []},
                "pending": nums,
                "must_keep": tickets_min,
            }
        }
    (backend_dir / "player_state.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8",
    )


def write_deal_data(
    players: list[str],
    hands: dict[str, list[int]],
    remaining_deck: list[int],
    config: dict,
    board_tickets: list,
    backend_dir: Path,
) -> None:
    """Write deal.json -- ticket mapping, deck state, config."""
    ticket_details: dict[str, list[dict]] = {}
    for p in players:
        ticket_details[p] = []
        for i, tidx in enumerate(hands[p]):
            t = board_tickets[tidx]
            ticket_details[p].append({
                "display_num": i + 1,
                "board_index": tidx,
                "from": t[0],
                "to": t[1],
                "points": t[2],
            })

    deal = {
        "config": config,
        "players": players,
        "ticket_map": {p: list(hands[p]) for p in players},
        "deck": list(remaining_deck),
        "set_aside": [],
        "ticket_details": ticket_details,
    }
    (backend_dir / "deal.json").write_text(
        json.dumps(deal, indent=2), encoding="utf-8",
    )


# ── public entry point ───────────────────────────────────────────────────────

def generate_outputs(
    board_data: dict,
    players: list[str],
    hands: dict[str, list[int]],
    remaining_deck: list[int],
    tickets_min: int,
    draw_tickets: int,
    draw_tickets_min: int,
    outputs_root: Path | None = None,
) -> Path:
    """Generate all output artifacts and return the run folder path."""
    if outputs_root is None:
        outputs_root = Path("outputs")

    run_dir = prepare_output_dir(outputs_root)

    # Resolve board image path (board_image is relative to project root)
    raw_img = board_data.get("board_image", "")
    if raw_img:
        img_path = Path(raw_img).resolve()
    else:
        img_path = Path("data/images/switzerland.jpg").resolve()

    board_img_b64, img_w, img_h = load_board_image_b64(img_path)
    city_coords_scaled = scale_coords(board_data.get("city_coords", []))
    all_routes = board_data.get("routes", [])
    board_tickets = board_data.get("tickets", [])

    config = {
        "tickets_per_player": len(next(iter(hands.values()))),
        "tickets_min": tickets_min,
        "draw_tickets": draw_tickets,
        "draw_tickets_min": draw_tickets_min,
    }

    # Per-player HTML
    live_dir = run_dir / "live"
    for p in players:
        tickets_for_html = []
        for i, tidx in enumerate(hands[p]):
            t = board_tickets[tidx]
            tickets_for_html.append({
                "num": i + 1,
                "from": t[0],
                "to": t[1],
                "points": t[2],
            })
        html = _build_player_html(
            p, tickets_for_html, all_routes,
            city_coords_scaled, board_img_b64, img_w, img_h,
        )
        (live_dir / f"{p}.html").write_text(html, encoding="utf-8")

    # Backend files
    backend_dir = run_dir / "backend"
    write_kept_tickets(players, hands, backend_dir)
    write_player_state(players, hands, tickets_min, backend_dir)
    write_deal_data(players, hands, remaining_deck, config, board_tickets, backend_dir)

    return run_dir


def regenerate_player_html(
    player_name: str,
    ticket_details: list[dict],
    kept_nums: list[int],
    all_routes: list,
    city_coords_scaled: dict[str, list[int]],
    board_img_b64: str,
    img_w: int,
    img_h: int,
    live_dir: Path,
) -> None:
    """Regenerate a single player's HTML (after update/draw)."""
    kept_set = set(kept_nums)
    tickets_for_html = [
        {"num": td["display_num"], "from": td["from"],
         "to": td["to"], "points": td["points"]}
        for td in ticket_details
        if td["display_num"] in kept_set
    ]
    html = _build_player_html(
        player_name, tickets_for_html, all_routes,
        city_coords_scaled, board_img_b64, img_w, img_h,
    )
    (live_dir / f"{player_name}.html").write_text(html, encoding="utf-8")
