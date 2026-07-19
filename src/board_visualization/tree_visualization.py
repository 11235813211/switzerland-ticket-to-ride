"""Draw an optimal tree / forest on the board image.

Usage:
    python tree_visualization.py          # runs the built-in demo
    python tree_visualization.py out.png  # saves to file instead of showing
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Allow imports from src/core
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from models import Board, GameConfig, TreeResult  # noqa: E402
from optimal_tree import find_optimal_tree  # noqa: E402


# ── colours (BGR for cv2) ─────────────────────────────────────────────

ROUTE_COLOR = (255, 255, 255)
ROUTE_OUTLINE = (0, 0, 0)

CITY_ACTIVE = (255, 255, 255)
CITY_INACTIVE = (160, 160, 160)

SCORE_COLOR = (255, 255, 255)

# Ticket endpoint colors
TICKET_COLORS = [
    (0, 0, 255),     # Red
    (0, 165, 255),   # Orange
    (0, 255, 255),   # Yellow
    (0, 255, 0),     # Green
    (255, 0, 0),     # Blue
    (211, 0, 148)    # Violet
]


def draw_tree(
    board: Board,
    result: TreeResult,
    *,
    save_path: str | Path | None = None,
    show: bool = True,
    figsize: tuple[float, float] = (16, 10),
) -> np.ndarray:

    if board.board_image_path is None:
        raise FileNotFoundError("No board image found for this board")

    img = cv2.imread(str(board.board_image_path))

    if img is None:
        raise FileNotFoundError(f"Cannot read image: {board.board_image_path}")

    img = cv2.addWeighted(img, 0.70, np.zeros_like(img), 0.35, 0)

    cities_in_tree: set[int] = set()

    for eidx in result.edges:
        e = board.edges[eidx]
        cities_in_tree.add(e.city_a)
        cities_in_tree.add(e.city_b)

    # ── draw routes ───────────────────────────────────────────────────

    for eidx in result.edges:

        e = board.edges[eidx]

        if e.city_a not in board.city_coords or e.city_b not in board.city_coords:
            continue

        pt1 = board.city_coords[e.city_a]
        pt2 = board.city_coords[e.city_b]

        cv2.line(img, pt1, pt2, ROUTE_OUTLINE, 12, cv2.LINE_AA)
        cv2.line(img, pt1, pt2, ROUTE_COLOR, 8, cv2.LINE_AA)

        mx, my = (pt1[0] + pt2[0]) // 2, (pt1[1] + pt2[1]) // 2

        # cv2.putText(img, str(e.length), (mx - 5, my - 8),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.45,
        #             (0, 0, 0), 2, cv2.LINE_AA)

        # cv2.putText(img, str(e.length), (mx - 5, my - 8),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.45,
        #             ROUTE_COLOR, 1, cv2.LINE_AA)

    # ── draw cities ───────────────────────────────────────────────────

    for cidx in range(board.n):

        if cidx not in board.city_coords:
            continue

        x, y = board.city_coords[cidx]

        if cidx in cities_in_tree:
            cv2.circle(img, (x, y), 8, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 6, CITY_ACTIVE, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (x, y), 4, CITY_INACTIVE, -1, cv2.LINE_AA)

    # ── draw ticket connection lines ───────────────────────────────────

    all_tickets = list(result.completed) + list(result.dropped)

    # for i, ticket in enumerate(all_tickets):

    #     color = TICKET_COLORS[i % len(TICKET_COLORS)]

    #     a = ticket.city_a
    #     b = ticket.city_b

    #     if a not in board.city_coords or b not in board.city_coords:
    #         continue

    #     pt1 = board.city_coords[a]
    #     pt2 = board.city_coords[b]

    #     # black border line
    #     cv2.line(img, pt1, pt2, (0, 0, 0), 9, cv2.LINE_AA)

    #     # colored interior line
    #     cv2.line(img, pt1, pt2, color, 6, cv2.LINE_AA)

    # ── highlight ticket endpoints ─────────────────────────────────────

    for i, ticket in enumerate(all_tickets):

        color = TICKET_COLORS[i % len(TICKET_COLORS)]

        a = ticket.city_a
        b = ticket.city_b

        if a in board.city_coords:
            x, y = board.city_coords[a]

            cv2.circle(img, (x, y), 17, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 14, color, -1, cv2.LINE_AA)

        if b in board.city_coords:
            x, y = board.city_coords[b]

            cv2.circle(img, (x, y), 17, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 14, color, -1, cv2.LINE_AA)

    # ── label cities in tree ───────────────────────────────────────────

    for cidx in cities_in_tree:

        if cidx not in board.city_coords:
            continue

        x, y = board.city_coords[cidx]
        name = board.city_name(cidx)

        # cv2.putText(img, name, (x + 10, y + 4),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.4,
        #             (0, 0, 0), 3, cv2.LINE_AA)

        # cv2.putText(img, name, (x + 10, y + 4),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.4,
        #             (255, 255, 255), 1, cv2.LINE_AA)

    # ── HUD ───────────────────────────────────────────────────────────

    lh = 22
    tx, ty = 15, 30

    def _put(text: str, color=SCORE_COLOR, bold=False):
        nonlocal ty

        thickness = 2 if bold else 1

        # cv2.putText(img, text, (tx, ty),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.5,
        #             (0, 0, 0), 3, cv2.LINE_AA)

        # cv2.putText(img, text, (tx, ty),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.5,
        #             color, thickness, cv2.LINE_AA)

        ty += lh

    _put(f"OPTIMAL TREE  --  Score: {result.total_score:.1f}", bold=True)

    ty += 4
    _put(f"Cars: {result.total_cars}/45   Longest path: {result.longest_path}")

    _put(
        f"Track pts: {result.track_points:.0f}   "
        f"Ticket pts: {result.ticket_points:.0f}   "
        f"Unused-train: +{result.unused_trains * 2.5:.1f}"
    )

    _put(f"Longest-train bonus: +{result.longest_train_bonus:.1f}")

    # ── convert for matplotlib ─────────────────────────────────────────

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if save_path:
        cv2.imwrite(str(save_path), img)
        print(f"Saved to {save_path}")

    if show:
        plt.figure(figsize=figsize)
        plt.imshow(img_rgb)
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    return img_rgb


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "base_config.yaml"
    cfg = GameConfig.load(config_path)
    board = Board(cfg.board_path)

    ticket_ids = [7, 8, 13, 29]

    sample = [board.tickets[ticket_id] for ticket_id in ticket_ids]

    print("Input tickets:")
    for t in sample:
        print(" ", board.ticket_str(t))

    result = find_optimal_tree(board, sample, cfg)

    from optimal_tree import print_result
    print_result(board, result, cfg)

    out = sys.argv[1] if len(sys.argv) > 1 else None

    draw_tree(board, result, save_path=out, show=(out is None))