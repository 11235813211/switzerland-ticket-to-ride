"""Visualise destination tickets on the board.

Single figure combining:
  - Ticket routes coloured by shortest-path train cost (continuous colorbar, right)
  - City circles coloured by ticket count (discrete colorbar, left)
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# Allow imports from src/core
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

try:
    from models import Board  # noqa: E402
except ImportError:
    print("Error: Could not import 'Board'. Check your PYTHONPATH.")
    sys.exit(1)

# ── continuous colormap for ticket train cost ────────────────────────────────
TICKET_CMAP = plt.cm.plasma

# ── discrete colormap for city ticket count ──────────────────────────────────
_COUNT_COLORS_RGB = [
    (0.55, 0.55, 0.55),  # 0  — grey
    (0.15, 0.45, 1.00),  # 1  — vivid blue
    (0.00, 0.85, 0.85),  # 2  — cyan
    (0.00, 0.90, 0.30),  # 3  — vivid green
    (0.60, 1.00, 0.00),  # 4  — electric lime
    (1.00, 0.90, 0.00),  # 5  — bright yellow
    (1.00, 0.50, 0.00),  # 6  — vivid orange
    (1.00, 0.10, 0.10),  # 7  — bright red
    (0.90, 0.00, 0.60),  # 8+ — hot magenta
]


def _count_color_rgb(count: int) -> tuple[float, float, float]:
    idx = min(count, len(_COUNT_COLORS_RGB) - 1)
    return _COUNT_COLORS_RGB[idx]


def _count_color_bgr(count: int) -> tuple[int, int, int]:
    r, g, b = _count_color_rgb(count)
    return (int(b * 255), int(g * 255), int(r * 255))


def _ticket_color_bgr(cost: int, lo: int, hi: int) -> tuple[int, int, int]:
    """Map a train cost to a BGR colour via the continuous colormap."""
    t = (cost - lo) / max(hi - lo, 1)
    r, g, b, _ = TICKET_CMAP(t)
    return (int(b * 255), int(g * 255), int(r * 255))


# ── helpers ──────────────────────────────────────────────────────────────────

def _base_image(board: Board) -> np.ndarray:
    if board.board_image_path is None:
        raise FileNotFoundError("No board image found in board config.")
    img = cv2.imread(str(board.board_image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image at: {board.board_image_path}")
    return cv2.addWeighted(img, 0.85, np.zeros_like(img), 0.15, 0)


# ── combined visualisation ───────────────────────────────────────────────────

def draw_ticket_map(
    board: Board,
    *,
    save_path: str | Path | None = None,
    show: bool = True,
    figsize: tuple[float, float] = (18, 8),
) -> np.ndarray:
    """Draw ticket routes + city-count heatmap on one image.

    - Routes are coloured by train cost (continuous plasma colorbar, right).
    - City circles are coloured by ticket count (discrete colorbar, left).
    """
    img = _base_image(board)

    # ── ticket data ──────────────────────────────────────────────────
    ticket_data: list[tuple[tuple[int, int], tuple[int, int], int]] = []
    for ticket in board.tickets:
        a, b = ticket.city_a, ticket.city_b
        if a in board.city_coords and b in board.city_coords:
            pt1 = (int(board.city_coords[a][0]), int(board.city_coords[a][1]))
            pt2 = (int(board.city_coords[b][0]), int(board.city_coords[b][1]))
            ticket_data.append((pt1, pt2, ticket.points))

    if not ticket_data:
        print("No valid tickets to draw.")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    costs = [t[2] for t in ticket_data]
    cost_lo, cost_hi = min(costs), max(costs)

    # ── city ticket counts ───────────────────────────────────────────
    city_count: Counter[int] = Counter()
    for ticket in board.tickets:
        city_count[ticket.city_a] += 1
        city_count[ticket.city_b] += 1

    counts_present = [city_count.get(cidx, 0) for cidx in range(board.n)
                      if cidx in board.city_coords]
    cnt_lo = min(counts_present) if counts_present else 0
    cnt_hi = max(counts_present) if counts_present else 0

    # ── 1. Draw ticket route lines (1.75× thickness) ─────────────────
    for pt1, pt2, cost in ticket_data:
        color = _ticket_color_bgr(cost, cost_lo, cost_hi)
        cv2.line(img, pt1, pt2, (0, 0, 0), 12, cv2.LINE_AA)
        cv2.line(img, pt1, pt2, color, 7, cv2.LINE_AA)

    # ── 2. Draw city circles (bigger first for clean overlaps) ───────
    radius_map: dict[int, int] = {}
    color_map: dict[int, tuple[int, int, int]] = {}
    for cidx in range(board.n):
        if cidx not in board.city_coords:
            continue
        cnt = city_count.get(cidx, 0)
        color_map[cidx] = _count_color_bgr(cnt)
        radius_map[cidx] = 10 + cnt * 2

    for cidx in sorted(radius_map, key=lambda c: radius_map[c], reverse=True):
        x, y = int(board.city_coords[cidx][0]), int(board.city_coords[cidx][1])
        r = radius_map[cidx]
        cv2.circle(img, (x, y), r + 1, (30, 30, 30), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, color_map[cidx], -1, cv2.LINE_AA)

    # ── 3. City name labels on top (placed away from map centre) ─────
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 1.375
    thickness = 2
    h_img, w_img = img.shape[:2]
    cx, cy = w_img / 2, h_img / 2
    gap = 6
    pad = 4

    for cidx in range(board.n):
        if cidx not in board.city_coords:
            continue
        x, y = board.city_coords[cidx]
        x, y = int(x), int(y)
        r = radius_map.get(cidx, 10)

        name = board.city_name(cidx)
        (tw, th), baseline = cv2.getTextSize(name, font, scale, thickness)

        # Direction from image centre to this city
        dx = x - cx
        dy = y - cy

        # Horizontal: label on the side away from centre
        if dx >= 0:
            lx = x + r + gap
        else:
            lx = x - r - gap - tw

        # Vertical: nudge away from centre
        if abs(dy) > abs(dx) * 0.5:
            # City is noticeably above/below centre — shift label vertically
            if dy >= 0:
                ly = y + r + gap + th
            else:
                ly = y - r - gap
        else:
            # Mostly horizontal — centre label vertically on the city
            ly = y + th // 2

        cv2.rectangle(img,
                      (lx - pad, ly - th - pad),
                      (lx + tw + pad, ly + baseline + pad),
                      (20, 20, 20), -1, cv2.LINE_AA)
        cv2.putText(img, name, (lx, ly), font, scale,
                    (245, 245, 245), thickness, cv2.LINE_AA)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ── save raw image ───────────────────────────────────────────────
    if save_path:
        cv2.imwrite(str(save_path), img)
        print(f"Saved ticket visualization to {save_path}")

    # ── matplotlib figure with two colorbars ─────────────────────────
    if show:
        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(img_rgb)
        ax.set_axis_off()
        ax.set_title("Tickets by train cost  |  Cities by ticket count", fontsize=14)

        # RIGHT — continuous colorbar for train cost
        cost_norm = mcolors.Normalize(vmin=cost_lo, vmax=cost_hi)
        cost_sm = plt.cm.ScalarMappable(cmap=TICKET_CMAP, norm=cost_norm)
        cost_sm.set_array([])
        cost_cbar = fig.colorbar(cost_sm, ax=ax, fraction=0.025, pad=0.02,
                                 location="right", label="Train cost")
        cost_cbar.ax.tick_params(labelsize=9)

        # LEFT — discrete colorbar for city ticket count
        bounds = list(range(cnt_lo, cnt_hi + 2))
        colors_list = [_count_color_rgb(i) for i in range(cnt_lo, cnt_hi + 1)]
        cnt_cmap = mcolors.ListedColormap(colors_list)
        cnt_norm = mcolors.BoundaryNorm(bounds, cnt_cmap.N)
        cnt_sm = plt.cm.ScalarMappable(cmap=cnt_cmap, norm=cnt_norm)
        cnt_sm.set_array([])
        cnt_cbar = fig.colorbar(cnt_sm, ax=ax, fraction=0.025, pad=0.02,
                                location="left",
                                ticks=[b + 0.5 for b in bounds[:-1]],
                                label="Ticket count")
        cnt_cbar.ax.set_yticklabels([str(i) for i in range(cnt_lo, cnt_hi + 1)])
        cnt_cbar.ax.tick_params(labelsize=9)

        plt.tight_layout()
        plt.show()

    return img_rgb


# ── main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[2]
    board_path = repo_root / "data" / "boards" / "switzerland.yaml"

    if not board_path.exists():
        print(f"Error: Board file not found at {board_path}")
        sys.exit(1)

    board_obj = Board(board_path)
    out_file = sys.argv[1] if len(sys.argv) > 1 else None

    draw_ticket_map(board_obj, save_path=out_file, show=(out_file is None))
