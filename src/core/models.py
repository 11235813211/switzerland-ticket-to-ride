"""Data types for Ticket to Ride board, routes, tickets, and trees."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import yaml

# Default track-length → point-value table (used when board YAML omits track_points)
_DEFAULT_TRACK_POINTS: dict[int, int] = {1: 1, 2: 2, 3: 4, 4: 7, 5: 10, 6: 15}


class Ticket(NamedTuple):
    city_a: int  # city index
    city_b: int  # city index
    points: int


class Edge(NamedTuple):
    city_a: int            # city index
    city_b: int            # city index
    length: int            # train cars required
    is_double: bool
    colors: list[str]      # e.g. ["gray"] or ["green", "pink"] for double
    terrain: str           # "flat" or "mountain"


class Board:
    """Graph representation of a Ticket to Ride board.

    Cities are mapped to consecutive ints 0..n-1 (sorted alphabetically).
    Double-track routes are collapsed to a single Edge with ``is_double=True``.
    """

    __slots__ = (
        "name", "cities", "city_idx", "n", "edges", "adj", "tickets",
        "track_points", "city_coords", "board_image_path",
    )

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f)

        self.name: str = data.get("name", path.stem)

        # Unique city list (sorted for deterministic indices)
        city_set: set[str] = set()
        if data["routes"] is not None:
            for r in data["routes"]:
                city_set.add(r[0])
                city_set.add(r[1])
        else:
            for r in data["tickets"]:
                city_set.add(r[0])
                city_set.add(r[1])
        self.cities: list[str] = sorted(city_set)
        self.city_idx: dict[str, int] = {c: i for i, c in enumerate(self.cities)}
        self.n: int = len(self.cities)

        # Build edge list
        self.edges: list[Edge] = []
        if data["routes"] is not None:
            for r in data["routes"]:
                a, b = self.city_idx[r[0]], self.city_idx[r[1]]
                length = int(r[2])
                is_double = bool(r[3]) if len(r) > 3 else False
                raw_color = str(r[4]) if len(r) > 4 else "gray"
                colors = [c.strip() for c in raw_color.split("/")]
                terrain = str(r[5]) if len(r) > 5 else "flat"
                self.edges.append(Edge(a, b, length, is_double, colors, terrain))

        # Adjacency list: adj[city] -> [(neighbour, edge_index), ...]
        self.adj: list[list[tuple[int, int]]] = [[] for _ in range(self.n)]
        for i, e in enumerate(self.edges):
            self.adj[e.city_a].append((e.city_b, i))
            self.adj[e.city_b].append((e.city_a, i))

        # Track points (from YAML or default)
        raw_tp = data.get("track_points")
        if raw_tp:
            self.track_points: dict[int, int] = {}
            for entry in raw_tp:
                for k, v in entry.items():
                    self.track_points[int(k)] = int(v)
        else:
            self.track_points = dict(_DEFAULT_TRACK_POINTS)

        # Tickets
        self.tickets: list[Ticket] = []
        for t in data.get("tickets", []):
            self.tickets.append(
                Ticket(self.city_idx[t[0]], self.city_idx[t[1]], int(t[2]))
            )

        # City pixel coordinates (for visualization)
        self.city_coords: dict[int, tuple[int, int]] = {}
        for entry in data.get("city_coords", []):
            idx = self.city_idx.get(entry["city"])
            if idx is not None:
                self.city_coords[idx] = (int(entry["x"]), int(entry["y"]))

        # Board image path (resolve relative to the yaml file)
        self.board_image_path: Path | None = None
        raw = data.get("board_image", "")
        if raw:
            candidate = (path.parent / raw).resolve()
            if candidate.exists():
                self.board_image_path = candidate
        # Fallback: look in data/images/ beside data/boards/
        if self.board_image_path is None:
            fallback = path.parent.parent / "images" / (path.stem + ".jpg")
            if fallback.exists():
                self.board_image_path = fallback.resolve()

    def city_name(self, idx: int) -> str:
        return self.cities[idx]

    def ticket_str(self, t: Ticket) -> str:
        return f"{self.city_name(t.city_a)} → {self.city_name(t.city_b)} ({t.points}pts)"

    def edge_str(self, eidx: int) -> str:
        e = self.edges[eidx]
        dbl = " [double]" if e.is_double else ""
        clr = "/".join(e.colors)
        return f"{self.city_name(e.city_a)}—{self.city_name(e.city_b)} ({e.length}) {clr} {e.terrain}{dbl}"


@dataclass(slots=True)
class GameConfig:
    """Parameters loaded from a config YAML (e.g. configs/base_config.yaml)."""

    # Board
    board_path: Path

    # Players
    players: list[str]
    num_players: int

    # Dealing
    tickets_per_player: int
    tickets_min: int             # minimum tickets that must be completed
    extra_draw_num: int
    extra_draw_min_select: int

    # Scoring / optimisation knobs
    unused_train_value: float
    total_trains: int
    longest_train_slope: float

    # Gradients (weights for future optimisation steps)
    contestation_gradient: float
    compatibility_gradient: float
    compatibility_skew_gradient: float
    ticket_points_gradient: float
    track_length_difficulty_baseline: float

    # Random deck generation
    random_tickets: bool
    random_tickets_count: int

    # Optimizer
    iterations: int
    seed: int | None

    @classmethod
    def load(cls, path: str | Path, *, data_root: Path | None = None) -> GameConfig:
        """Load from a config YAML.

        *data_root* is the project root used to resolve relative board
        paths.  Defaults to two levels above the config file
        (``configs/base_config.yaml`` → project root).
        """
        path = Path(path).resolve()
        with open(path) as f:
            raw = yaml.safe_load(f)

        if data_root is None:
            data_root = path.parent.parent

        board_rel = raw.get("board", "boards/usa.yaml")
        board_path = (data_root / "data" / board_rel).resolve()

        players = raw.get("players", [])

        return cls(
            board_path=board_path,
            players=players,
            num_players=len(players),
            tickets_per_player=int(raw.get("tickets", 4)),
            tickets_min=int(raw.get("tickets_min", 2)),
            extra_draw_num=int(raw.get("extra_draw_num", 3)),
            extra_draw_min_select=int(raw.get("extra_draw_min_select", 1)),
            unused_train_value=float(raw.get("unused_train_value", 2.5)),
            total_trains=int(raw.get("total_trains", 45)),
            longest_train_slope=float(raw.get("longest_train_slope", 1.0)),
            contestation_gradient=float(raw.get("contestation_gradient", 0.5)),
            compatibility_gradient=float(raw.get("compatibility_gradient", 0.5)),
            compatibility_skew_gradient=float(raw.get("compatibility_skew_gradient", 0.5)),
            ticket_points_gradient=float(raw.get("ticket_points_gradient", 0.5)),
            track_length_difficulty_baseline=float(raw.get("track_length_difficulty_baseline", 0.85)),
            random_tickets=bool(raw.get("random_tickets", False)),
            random_tickets_count=int(raw.get("random_tickets_count", 40)),
            iterations=int(raw.get("iterations", 3000)),
            seed=raw.get("seed"),
        )


@dataclass(slots=True)
class TreeResult:
    """Scored result of an optimal-tree search."""

    edges: list[int]             # edge indices used in the tree/forest
    completed: list[Ticket]      # tickets connected by the tree
    dropped: list[Ticket]        # tickets NOT connected
    total_cars: int
    unused_trains: int
    track_points: float
    ticket_points: float
    longest_path: int            # in train cars
    longest_train_bonus: float
    unused_ticket_bonus: float
    total_score: float
