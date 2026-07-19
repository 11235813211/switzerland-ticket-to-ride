"""Update ticket scores in switzerland.yaml to shortest-path train costs.

Reads the routes to build a weighted graph, computes shortest path (in
total trains) between every ticket's city pair using Dijkstra, then
rewrites ONLY the point values in the tickets section.  Never adds or
removes tickets.

Usage:
    python -m src.switzerland.ticket_score_update
"""

from __future__ import annotations

import heapq
import re
from collections import defaultdict
from pathlib import Path


BOARD_FILE = Path("data/boards/switzerland.yaml")


def main() -> None:
    text = BOARD_FILE.read_text(encoding="utf-8")

    # ── Build adjacency graph from routes ────────────────────────
    # Parse routes section to build graph: city -> [(neighbour, length)]
    graph: dict[str, list[tuple[str, int]]] = defaultdict(list)

    in_routes = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("routes:"):
            in_routes = True
            continue
        if in_routes:
            if stripped.startswith("- ["):
                # Parse: - [CityA, CityB, length, ...]
                inner = stripped[3:]  # after "- ["
                inner = inner.rstrip("]")
                parts = [p.strip() for p in inner.split(",")]
                city_a = parts[0]
                city_b = parts[1]
                length = int(parts[2])
                graph[city_a].append((city_b, length))
                graph[city_b].append((city_a, length))
            elif stripped and not stripped.startswith("#") and not stripped.startswith("-"):
                # Hit next top-level section
                in_routes = False

    all_cities = set(graph.keys())
    print(f"Graph: {len(all_cities)} cities, "
          f"{sum(len(v) for v in graph.values()) // 2} edges")

    # ── Dijkstra shortest path ───────────────────────────────────
    def shortest_path(src: str, dst: str) -> int | None:
        if src not in all_cities or dst not in all_cities:
            return None
        dist: dict[str, int] = {src: 0}
        pq = [(0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == dst:
                return d
            if d > dist.get(u, float("inf")):
                continue
            for v, w in graph[u]:
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        return None

    # ── Find and update ticket lines in-place ────────────────────
    lines = text.splitlines(keepends=True)
    in_tickets = False
    updated = 0
    unreachable = []

    # Pattern: "  - [CityA, CityB, 0]" — capture cities and the score
    ticket_re = re.compile(
        r"^(\s*- \[)(.+?),\s*(.+?),\s*(\d+)(\]\s*)$"
    )

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("tickets:"):
            in_tickets = True
            continue
        if in_tickets:
            m = ticket_re.match(line)
            if m:
                prefix = m.group(1)
                city_a = m.group(2).strip()
                city_b = m.group(3).strip()
                old_score = int(m.group(4))
                suffix = m.group(5)

                sp = shortest_path(city_a, city_b)
                if sp is None:
                    unreachable.append((city_a, city_b))
                    continue

                if sp != old_score:
                    lines[i] = f"{prefix}{city_a}, {city_b}, {sp}{suffix}"
                    if not lines[i].endswith("\n"):
                        lines[i] += "\n"
                    updated += 1
            elif stripped and not stripped.startswith("#") and not stripped.startswith("-"):
                in_tickets = False

    BOARD_FILE.write_text("".join(lines), encoding="utf-8")

    print(f"Updated {updated} ticket scores.")
    if unreachable:
        print(f"WARNING: {len(unreachable)} unreachable pairs:")
        for a, b in unreachable:
            print(f"  {a} -> {b}")


if __name__ == "__main__":
    main()
