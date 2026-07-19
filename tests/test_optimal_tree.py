"""Tests for optimal_tree — verifies route decisions on known ticket hands.

Tests assert on which tickets are completed/dropped and which routes are
claimed.  Score thresholds are deliberately avoided since they depend on
config values (utv, longest_train_slope, etc.) that the user tunes.

Run:
    python -m pytest tests/test_optimal_tree.py -v
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "core"))

from models import Board, GameConfig  # noqa: E402
from optimal_tree import find_optimal_tree  # noqa: E402


# ── fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def board_and_cfg():
    project = Path(__file__).resolve().parent.parent
    cfg = GameConfig.load(project / "configs" / "base_config.yaml")
    board = Board(cfg.board_path)
    return board, cfg


def _find_tickets(board, city_pairs):
    hand = []
    for a_name, b_name in city_pairs:
        for t in board.tickets:
            if board.city_name(t.city_a) == a_name and board.city_name(t.city_b) == b_name:
                hand.append(t)
                break
        else:
            raise ValueError(f"Ticket not found: {a_name} → {b_name}")
    return hand


def _edge_set(board, result):
    """Set of (sorted city name pair) for all claimed edges."""
    edges = set()
    for eidx in result.edges:
        e = board.edges[eidx]
        a, b = board.city_name(e.city_a), board.city_name(e.city_b)
        edges.add((min(a, b), max(a, b)))
    return edges


def _dropped_set(board, result):
    return {
        (board.city_name(t.city_a), board.city_name(t.city_b))
        for t in result.dropped
    }


def _completed_set(board, result):
    return {
        (board.city_name(t.city_a), board.city_name(t.city_b))
        for t in result.completed
    }


def _run(board, cfg, ticket_pairs):
    hand = _find_tickets(board, ticket_pairs)
    return find_optimal_tree(board, hand, cfg)


# ── Case 1: Montreal→NO, Vancouver→SF, Portland→Phx, Denver→EP ──────────────
#
# Drops Montreal→NO (too far from the western cluster).
# Completes the other three via a connected western route.
# Augmentation must find Phoenix→El Paso (+4 ticket pts for 3 cars).

CASE1 = [
    ("Montreal", "New Orleans"),
    ("Vancouver", "Santa Fe"),
    ("Portland", "Phoenix"),
    ("Denver", "El Paso"),
]

CASE1_EXPECTED_EDGES = {
    ("Seattle", "Vancouver"),        # 1 car
    ("Portland", "Seattle"),         # 1 car
    ("Portland", "Salt Lake City"),  # 6 cars
    ("Denver", "Salt Lake City"),    # 3 cars
    ("Denver", "Phoenix"),           # 5 cars
    ("El Paso", "Phoenix"),          # 3 cars — augmentation
    ("El Paso", "Santa Fe"),         # 2 cars
}


def test_case1_drops_montreal(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE1)
    assert ("Montreal", "New Orleans") in _dropped_set(board, result)


def test_case1_completes_three(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE1)
    completed = _completed_set(board, result)
    assert ("Vancouver", "Santa Fe") in completed
    assert ("Portland", "Phoenix") in completed
    assert ("Denver", "El Paso") in completed


def test_case1_routes(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE1)
    edges = _edge_set(board, result)
    for expected in CASE1_EXPECTED_EDGES:
        assert expected in edges, f"Missing edge: {expected[0]}—{expected[1]}"


def test_case1_phoenix_el_paso(board_and_cfg):
    """Augmentation must find the Phoenix→El Paso extension."""
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE1)
    assert ("El Paso", "Phoenix") in _edge_set(board, result)


# ── Case 2: SF→ATL, LA→CHI, Winnipeg→HOU, NY→ATL ───────────────────────────
#
# All four tickets are completable — should drop none.
# Route spans coast to coast through the south + midwest.

CASE2 = [
    ("San Francisco", "Atlanta"),
    ("Los Angeles", "Chicago"),
    ("Winnipeg", "Houston"),
    ("New York", "Atlanta"),
]

CASE2_EXPECTED_EDGES = {
    ("Los Angeles", "San Francisco"),  # 3 cars
    ("El Paso", "Los Angeles"),        # 6 cars
    ("El Paso", "Houston"),            # 6 cars
    ("Houston", "New Orleans"),        # 2 cars
    ("Atlanta", "New Orleans"),        # 4 cars
    ("Atlanta", "Nashville"),          # 1 car
    ("Nashville", "Pittsburgh"),       # 4 cars
    ("New York", "Pittsburgh"),        # 2 cars
    ("Sault St Marie", "Winnipeg"),    # 6 cars
    ("Sault St Marie", "Toronto"),     # 2 cars
    ("Chicago", "Toronto"),            # 4 cars
}


def test_case2_completes_all(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE2)
    assert len(result.completed) == 4
    assert len(result.dropped) == 0


def test_case2_routes(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE2)
    edges = _edge_set(board, result)
    for expected in CASE2_EXPECTED_EDGES:
        assert expected in edges, f"Missing edge: {expected[0]}—{expected[1]}"


# ── Case 3: LA→Miami, Portland→Nashville, Calgary→Phx, Chicago→NO ───────────
#
# Drops Calgary→Phoenix (northern detour costs more than 13 ticket pts).
# Route is a long southern chain: Portland→SF→LA→EP→Houston→NO→Miami
# with a Chicago→StLouis→Nashville→Atlanta spur.

CASE3 = [
    ("Los Angeles", "Miami"),
    ("Portland", "Nashville"),
    ("Calgary", "Phoenix"),
    ("Chicago", "New Orleans"),
]

CASE3_EXPECTED_EDGES = {
    ("Portland", "San Francisco"),  # 5 cars
    ("Los Angeles", "San Francisco"),  # 3 cars
    ("El Paso", "Los Angeles"),     # 6 cars
    ("El Paso", "Houston"),         # 6 cars
    ("Houston", "New Orleans"),     # 2 cars
    ("Miami", "New Orleans"),       # 6 cars
    ("Atlanta", "Miami"),           # 5 cars
    ("Atlanta", "Nashville"),       # 1 car
    ("Nashville", "Saint Louis"),   # 2 cars
    ("Chicago", "Saint Louis"),     # 2 cars
}


def test_case3_drops_calgary(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE3)
    assert ("Calgary", "Phoenix") in _dropped_set(board, result)


def test_case3_completes_three(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE3)
    completed = _completed_set(board, result)
    assert ("Los Angeles", "Miami") in completed
    assert ("Portland", "Nashville") in completed
    assert ("Chicago", "New Orleans") in completed


def test_case3_routes(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE3)
    edges = _edge_set(board, result)
    for expected in CASE3_EXPECTED_EDGES:
        assert expected in edges, f"Missing edge: {expected[0]}—{expected[1]}"


# ── Case 4: Vancouver→Montreal, Boston→Miami, Toronto→Miami, Denver→EP ──────
#
# Drops Denver→El Paso (isolated, only 4 pts).
# Rerouting must linearise: Pittsburgh→NY→Boston instead of branching at
# Toronto via Pittsburgh→Toronto.  Result is a single unbroken chain:
# Vancouver→Seattle→Helena→Duluth→Toronto→Montreal→Boston→NY→Pittsburgh
# →Nashville→Atlanta→Miami

CASE4 = [
    ("Vancouver", "Montreal"),
    ("Boston", "Miami"),
    ("Toronto", "Miami"),
    ("Denver", "El Paso"),
]

CASE4_EXPECTED_EDGES = {
    ("Seattle", "Vancouver"),       # 1 car
    ("Helena", "Seattle"),          # 6 cars
    ("Duluth", "Helena"),           # 6 cars
    ("Duluth", "Toronto"),          # 6 cars
    ("Montreal", "Toronto"),        # 3 cars
    ("Boston", "Montreal"),         # 2 cars
    ("Boston", "New York"),         # 2 cars — reroute
    ("New York", "Pittsburgh"),     # 2 cars — reroute
    ("Nashville", "Pittsburgh"),    # 4 cars
    ("Atlanta", "Nashville"),       # 1 car
    ("Atlanta", "Miami"),           # 5 cars
}


def test_case4_drops_denver(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE4)
    assert ("Denver", "El Paso") in _dropped_set(board, result)


def test_case4_completes_three(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE4)
    completed = _completed_set(board, result)
    assert ("Vancouver", "Montreal") in completed
    assert ("Boston", "Miami") in completed
    assert ("Toronto", "Miami") in completed


def test_case4_routes(board_and_cfg):
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE4)
    edges = _edge_set(board, result)
    for expected in CASE4_EXPECTED_EDGES:
        assert expected in edges, f"Missing edge: {expected[0]}—{expected[1]}"


def test_case4_linearised_not_branched(board_and_cfg):
    """Rerouting picks Pittsburgh→NY→Boston, NOT Pittsburgh→Toronto."""
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE4)
    edges = _edge_set(board, result)
    assert ("New York", "Pittsburgh") in edges
    assert ("Boston", "New York") in edges
    assert ("Pittsburgh", "Toronto") not in edges


def test_case4_single_chain(board_and_cfg):
    """All cars on the longest path — no dead-end branches."""
    board, cfg = board_and_cfg
    result = _run(board, cfg, CASE4)
    assert result.longest_path == result.total_cars
