"""Live host for Switzerland Ticket to Ride.

Serves per-player HTML pages from an output directory's live/ folder,
provides an SSE endpoint for auto-reload, and runs an interactive CLI
for managing draws, updates, and game state.

Usage:
    python -m src.switzerland.host
    python -m src.switzerland.host --dir outputs/20260322_153000
"""

from __future__ import annotations

import argparse
import json
import random
import socket
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler
from http.server import HTTPServer, SimpleHTTPRequestHandler
from socketserver import ThreadingMixIn
from pathlib import Path

import yaml

from src.switzerland.outputs import (
    load_board_image_b64,
    regenerate_player_html,
    scale_coords,
)

PORT = 8844


# ── SSE support ──────────────────────────────────────────────────────────────

_sse_clients: list = []
_sse_lock = threading.Lock()


def _notify_reload() -> None:
    """Send an SSE event to all connected browsers so they reload."""
    with _sse_lock:
        dead = []
        for wfile in _sse_clients:
            try:
                wfile.write(b"data: reload\n\n")
                wfile.flush()
            except Exception:
                dead.append(wfile)
        for d in dead:
            _sse_clients.remove(d)


class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle each request in a new thread so SSE doesn't block file serving."""
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Silently ignore all connection errors (BrokenPipe, Reset, etc.)
        pass


class _Handler(SimpleHTTPRequestHandler):
    """HTTP handler that serves files from live_dir and provides /events SSE."""

    def __init__(self, *args, live_dir: Path, **kwargs):
        self._live_dir = live_dir
        super().__init__(*args, directory=str(live_dir), **kwargs)

    def do_GET(self):
        if self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-ssam")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            with _sse_lock:
                _sse_clients.append(self.wfile)
            # Keep the connection open until client disconnects
            try:
                while True:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    import time
                    time.sleep(15)
            except Exception:
                pass
            finally:
                with _sse_lock:
                    if self.wfile in _sse_clients:
                        _sse_clients.remove(self.wfile)
            return
        return super().do_GET()

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def log_message(self, format, *args):
        pass  # Suppress HTTP access logs


# ── state management helpers ─────────────────────────────────────────────────

def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _save_yaml(path: Path, data: dict) -> None:
    path.write_text(
        yaml.dump(data, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )


def _get_local_ip() -> str:
    """Best-effort LAN IP."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _pending_players(state: dict) -> list[str]:
    """Return player names that have any pending tickets."""
    pending = []
    for player, draws in state.items():
        for _draw_id, info in draws.items():
            if info.get("pending"):
                pending.append(player)
                break
    return pending


# ── CLI commands ─────────────────────────────────────────────────────────────

def _print_help() -> None:
    print("  Commands:")
    print("    draw <name> [name2]   Draw extra tickets (confirms y/n)")
    print("    undraw <name>         Undo last draw, sets aside (confirms y/n)")
    print("    update .              Lock in all pending players")
    print("    update <n1> <n2>      Lock in specific player(s)")
    print("    update                Prompts to update all (y/n)")
    print("    deck                  Show cards remaining in deck")
    print("    status                Show all players' kept/discarded/pending")
    print("    help, h               Show this help")
    print("    quit, q               Quit")
    print("  Illegal updates offer an override prompt.")


def cmd_draw(
    names: list[str],
    deal: dict,
    state: dict,
    backend_dir: Path,
    board_tickets: list,
    rng: random.Random,
) -> None:
    """Draw extra tickets for named players."""
    draw_n = deal["config"]["draw_tickets"]
    draw_min = deal["config"]["draw_tickets_min"]

    for name in names:
        if name not in deal["players"]:
            print(f"  Unknown player: {name}")
            continue
        ans = input(f"  Draw for {name}? [y/n]: ").strip().lower()
        if ans != "y":
            continue

        deck = deal["deck"]
        if len(deck) < draw_n:
            print(f"  Not enough cards in deck ({len(deck)} left, need {draw_n}).")
            continue

        drawn_indices = deck[:draw_n]
        deal["deck"] = deck[draw_n:]

        # Shuffle for random display numbering
        rng.shuffle(drawn_indices)

        # Determine next display numbers
        existing = deal["ticket_map"][name]
        next_num = len(existing) + 1

        # Add to ticket_map and ticket_details
        deal["ticket_map"][name].extend(drawn_indices)
        for i, tidx in enumerate(drawn_indices):
            t = board_tickets[tidx]
            deal["ticket_details"][name].append({
                "display_num": next_num + i,
                "board_index": tidx,
                "from": t[0],
                "to": t[1],
                "points": t[2],
            })

        # Add new draw to player_state
        draw_id = str(len(state[name]))
        pending_nums = list(range(next_num, next_num + draw_n))
        state[name][draw_id] = {
            "locked": {"kept": [], "discarded": []},
            "pending": pending_nums,
            "must_keep": draw_min,
        }

        # Update kept_tickets.yaml — add new nums
        kt_path = backend_dir / "kept_tickets.yaml"
        kt = _load_yaml(kt_path)
        kt[name].extend(pending_nums)
        _save_yaml(kt_path, kt)

        # Save state + deal
        _save_json(backend_dir / "player_state.json", state)
        _save_json(backend_dir / "deal.json", deal)

        print(f"  {name}: drew {draw_n}, must keep >={draw_min}. "
              f"Deck: {len(deal['deck'])} left.")


def cmd_undraw(
    name: str,
    deal: dict,
    state: dict,
    backend_dir: Path,
) -> None:
    """Undo the last draw for a player, setting tickets aside."""
    if name not in deal["players"]:
        print(f"  Unknown player: {name}")
        return

    draws = state[name]
    last_id = str(max(int(k) for k in draws))
    last_draw = draws[last_id]

    if not last_draw["pending"] and not last_draw["locked"]["kept"] and not last_draw["locked"]["discarded"]:
        print(f"  {name}: nothing to undraw.")
        return

    if last_draw["locked"]["kept"] or last_draw["locked"]["discarded"]:
        print(f"  {name}: draw {last_id} is already locked. Cannot undraw.")
        return

    ans = input(f"  Undo draw {last_id} for {name} ({len(last_draw['pending'])} tickets)? [y/n]: ").strip().lower()
    if ans != "y":
        return

    pending_nums = last_draw["pending"]
    # Move tickets to set_aside
    board_indices = deal["ticket_map"][name][-len(pending_nums):]
    deal["ticket_map"][name] = deal["ticket_map"][name][:-len(pending_nums)]
    deal["ticket_details"][name] = deal["ticket_details"][name][:-len(pending_nums)]
    deal["set_aside"].extend(board_indices)

    # Remove draw from state
    del draws[last_id]

    # Update kept_tickets.yaml
    kt_path = backend_dir / "kept_tickets.yaml"
    kt = _load_yaml(kt_path)
    kept_set = set(kt.get(name, []))
    for n in pending_nums:
        kept_set.discard(n)
    kt[name] = sorted(kept_set)
    _save_yaml(kt_path, kt)

    _save_json(backend_dir / "player_state.json", state)
    _save_json(backend_dir / "deal.json", deal)

    print(f"  Undid draw {last_id} for {name}. {len(board_indices)} tickets set aside. "
          f"Deck: {len(deal['deck'])} drawable, {len(deal['set_aside'])} set aside.")


def cmd_update(
    names: list[str],
    deal: dict,
    state: dict,
    backend_dir: Path,
    regen_html_fn,
) -> None:
    """Lock in pending tickets based on kept_tickets.yaml."""
    kt_path = backend_dir / "kept_tickets.yaml"
    kt = _load_yaml(kt_path)

    for name in names:
        if name not in deal["players"]:
            print(f"  Unknown player: {name}")
            continue

        current_kept_yaml = set(kt.get(name, []))

        # Check for illegal removals of already-locked tickets
        locked_kept = set()
        for _did, info in state[name].items():
            locked_kept.update(info["locked"]["kept"])

        removed_locked = locked_kept - current_kept_yaml
        if removed_locked:
            nums = sorted(removed_locked)
            print(f"  Illegal update:")
            print(f"    {name}: cannot remove locked ticket(s) {nums}.")
            ans = input("  Override and force this update? [y/n]: ").strip().lower()
            if ans != "y":
                continue
            # Override: un-keep those tickets by moving them to discarded
            for did in sorted(state[name].keys(), key=int):
                info = state[name][did]
                still_locked = [n for n in info["locked"]["kept"] if n not in removed_locked]
                newly_disc = [n for n in info["locked"]["kept"] if n in removed_locked]
                info["locked"]["kept"] = still_locked
                info["locked"]["discarded"].extend(newly_disc)

        # Now process pending draws
        for did in sorted(state[name].keys(), key=int):
            info = state[name][did]
            if not info["pending"]:
                continue

            pending = info["pending"]
            kept = [n for n in pending if n in current_kept_yaml]
            discarded = [n for n in pending if n not in current_kept_yaml]

            if len(kept) < info["must_keep"]:
                print(f"  Illegal update:")
                print(f"    {name} draw {did}: keeping {len(kept)} but must keep >= {info['must_keep']}.")
                ans = input("  Override and force this update? [y/n]: ").strip().lower()
                if ans != "y":
                    continue

            info["locked"]["kept"].extend(kept)
            info["locked"]["discarded"].extend(discarded)
            info["pending"] = []

            status_parts = []
            if kept:
                status_parts.append(f"kept {kept}")
            if discarded:
                status_parts.append(f"disc {discarded}")
            draw_label = "initial" if did == "0" else f"draw {did}"
            status = ", ".join(status_parts) if status_parts else "no changes"
            print(f"  {name} {draw_label}: locked [{status}]")

    # Save updated state
    _save_json(backend_dir / "player_state.json", state)

    # Regenerate HTML for updated players
    for name in names:
        if name in deal["players"]:
            all_kept = set()
            for _did, info in state[name].items():
                all_kept.update(info["locked"]["kept"])
                all_kept.update(info["pending"])
            regen_html_fn(name, sorted(all_kept))

    _notify_reload()


def cmd_status(deal: dict, state: dict) -> None:
    """Print full game status."""
    deck_n = len(deal["deck"])
    aside_n = len(deal["set_aside"])
    print(f"  Deck: {deck_n} drawable, {aside_n} set aside.")

    for name in deal["players"]:
        print(f"  {name}:")
        for did in sorted(state[name].keys(), key=int):
            info = state[name][did]
            label = "initial" if did == "0" else f"draw {did}"
            parts = []
            if info["locked"]["kept"]:
                parts.append(f"kept {info['locked']['kept']}")
            if info["locked"]["discarded"]:
                parts.append(f"disc {info['locked']['discarded']}")
            if info["pending"]:
                parts.append(f"pending {info['pending']}")
            if parts:
                print(f"    {label}: {', '.join(parts)}")


def cmd_deck(deal: dict) -> None:
    """Print deck info."""
    print(f"  Deck: {len(deal['deck'])} drawable, {len(deal['set_aside'])} set aside.")


# ── main ─────────────────────────────────────────────────────────────────────

def _find_latest_run(outputs_root: Path) -> Path | None:
    """Find the most recent run directory."""
    candidates = [
        d for d in outputs_root.iterdir()
        if d.is_dir() and d.name != "archive" and (d / "live").is_dir()
    ]
    return max(candidates, key=lambda d: d.name) if candidates else None


def main(
    *,
    run_dir: Path | str | None = None,
    port: int | None = None,
) -> None:
    """Start the live host.  Accepts *run_dir* / *port* directly (from
    the pipeline) or falls back to argparse when called as a script."""
    if run_dir is None or port is None:
        parser = argparse.ArgumentParser(description="Host Switzerland TTR game")
        parser.add_argument("--dir", default=None, help="Output directory to serve")
        parser.add_argument("--port", type=int, default=PORT, help="HTTP port")
        args = parser.parse_args()
        if run_dir is None:
            run_dir = Path(args.dir) if args.dir else None
        if port is None:
            port = port

    if run_dir is not None:
        run_dir = Path(run_dir)
    else:
        outputs_root = Path("outputs")
        run_dir = _find_latest_run(outputs_root)
        if not run_dir:
            print("No output directory found. Run random_deal.py first.")
            return

    backend_dir = run_dir / "backend"
    live_dir = run_dir / "live"

    # Load state
    deal = _load_json(backend_dir / "deal.json")
    state = _load_json(backend_dir / "player_state.json")
    players = deal["players"]

    # Load board data for HTML regeneration
    board_path = Path("data/boards/switzerland.yaml")
    with open(board_path) as f:
        board_data = yaml.safe_load(f)

    raw_img = board_data.get("board_image", "")
    if raw_img:
        img_path = Path(raw_img).resolve()
    else:
        img_path = Path("data/images/switzerland.jpg").resolve()

    board_img_b64, img_w, img_h = load_board_image_b64(img_path)
    city_coords_scaled = scale_coords(board_data.get("city_coords", []))
    all_routes = board_data.get("routes", [])
    board_tickets = board_data.get("tickets", [])

    rng = random.Random()

    def regen_html(name: str, kept_nums: list[int]) -> None:
        regenerate_player_html(
            name, deal["ticket_details"][name], kept_nums,
            all_routes, city_coords_scaled,
            board_img_b64, img_w, img_h, live_dir,
        )

    # Start HTTP server
    ip = _get_local_ip()
    handler = partial(_Handler, live_dir=live_dir)
    server = _ThreadingHTTPServer(("0.0.0.0", port), handler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    # Print startup info
    print(f"  Players: {', '.join(players)}")
    print(f"  Live server started: http://{ip}:{port}/")
    print(f"  Serving: {live_dir.resolve()}")
    print(f"  (auto-reload enabled — browsers refresh on 'update')")
    for p in players:
        print(f"  {p}: http://{ip}:{port}/{p}.html")
    print()

    # CLI loop
    while True:
        pending = _pending_players(state)
        if pending:
            print(f"\n  Pending: {', '.join(pending)}")

        try:
            line = input("  > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye.")
            break

        if not line:
            continue

        parts = line.split()
        cmd = parts[0].lower()

        if cmd in ("quit", "q"):
            print("  Goodbye.")
            break

        elif cmd in ("help", "h"):
            _print_help()

        elif cmd == "draw":
            if len(parts) < 2:
                print("  Usage: draw <name> [name2 ...]")
                continue
            cmd_draw(parts[1:], deal, state, backend_dir, board_tickets, rng)
            # Regenerate HTML for drawn players
            for name in parts[1:]:
                if name in deal["players"]:
                    all_kept = set()
                    for _did, info in state[name].items():
                        all_kept.update(info["locked"]["kept"])
                        all_kept.update(info["pending"])
                    regen_html(name, sorted(all_kept))
            _notify_reload()

        elif cmd == "undraw":
            if len(parts) < 2:
                print("  Usage: undraw <name>")
                continue
            cmd_undraw(parts[1], deal, state, backend_dir)
            # Regenerate HTML
            name = parts[1]
            if name in deal["players"]:
                all_kept = set()
                for _did, info in state[name].items():
                    all_kept.update(info["locked"]["kept"])
                    all_kept.update(info["pending"])
                regen_html(name, sorted(all_kept))
            _notify_reload()

        elif cmd == "update":
            if len(parts) == 1:
                ans = input("  Update all players? [y/n]: ").strip().lower()
                if ans != "y":
                    continue
                names = pending if pending else players
            elif parts[1] == ".":
                names = pending if pending else players
            else:
                names = parts[1:]
            cmd_update(names, deal, state, backend_dir, regen_html)

        elif cmd == "deck":
            cmd_deck(deal)

        elif cmd == "status":
            cmd_status(deal, state)

        else:
            print(f"  Unknown command: {cmd}. Type 'help' for commands.")

    server.shutdown()


if __name__ == "__main__":
    main()
