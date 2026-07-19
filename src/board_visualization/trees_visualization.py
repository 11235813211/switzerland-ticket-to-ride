"""Draw all players' trees on a single board image.

Each player's routes are drawn in a distinct color. No ticket endpoint
highlights — just the claimed route lines and city dots.

Usage:
    Called from outputs.py; can also be run standalone for testing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))

from models import Board, TreeResult  # noqa: E402

# One color per player (BGR)
PLAYER_COLORS = [
    (0, 0, 255),      # Red
    (255, 180, 0),     # Cyan-ish blue
    (0, 200, 0),       # Green
    (0, 165, 255),     # Orange
    (211, 0, 148),     # Violet
    (0, 255, 255),     # Yellow
]

CITY_DOT = (200, 200, 200)


def draw_all_trees(
    board: Board,
    results: list[TreeResult],
    player_names: list[str] | None = None,
    *,
    save_path: str | Path | None = None,
) -> np.ndarray:
    """Render every player's tree on one board image (BGR).

    Returns the BGR numpy array.  Optionally writes to *save_path*.
    """
    if board.board_image_path is None:
        raise FileNotFoundError("No board image found")

    img = cv2.imread(str(board.board_image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {board.board_image_path}")

    img = cv2.addWeighted(img, 0.65, np.zeros_like(img), 0.35, 0)

    if player_names is None:
        player_names = [f"Player {i+1}" for i in range(len(results))]

    n = len(results)

    # Collect all cities used by any player
    all_cities: set[int] = set()
    for r in results:
        for eidx in r.edges:
            e = board.edges[eidx]
            all_cities.add(e.city_a)
            all_cities.add(e.city_b)

    # Draw each player's routes
    for p, r in enumerate(results):
        color = PLAYER_COLORS[p % len(PLAYER_COLORS)]
        for eidx in r.edges:
            e = board.edges[eidx]
            if e.city_a not in board.city_coords or e.city_b not in board.city_coords:
                continue
            pt1 = board.city_coords[e.city_a]
            pt2 = board.city_coords[e.city_b]

            # Offset lines slightly per player so overlaps are visible
            dx = pt2[0] - pt1[0]
            dy = pt2[1] - pt1[1]
            length = max((dx**2 + dy**2) ** 0.5, 1)
            px, py = -dy / length, dx / length
            offset = (p - (n - 1) / 2) * 4
            o1 = (int(pt1[0] + px * offset), int(pt1[1] + py * offset))
            o2 = (int(pt2[0] + px * offset), int(pt2[1] + py * offset))

            cv2.line(img, o1, o2, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.line(img, o1, o2, color, 5, cv2.LINE_AA)

    # Draw city dots
    for cidx in range(board.n):
        if cidx not in board.city_coords:
            continue
        x, y = board.city_coords[cidx]
        if cidx in all_cities:
            cv2.circle(img, (x, y), 6, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(img, (x, y), 3, CITY_DOT, -1, cv2.LINE_AA)

    # Legend
    lx, ly = 15, 30
    for p in range(n):
        color = PLAYER_COLORS[p % len(PLAYER_COLORS)]
        cv2.rectangle(img, (lx, ly - 12), (lx + 18, ly + 4), (0, 0, 0), -1)
        cv2.rectangle(img, (lx + 1, ly - 11), (lx + 17, ly + 3), color, -1)
        cv2.putText(
            img, player_names[p], (lx + 24, ly + 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA,
        )
        cv2.putText(
            img, player_names[p], (lx + 24, ly + 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
        ly += 26

    if save_path:
        cv2.imwrite(str(save_path), img)

    return img
