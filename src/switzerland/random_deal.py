"""Purely random ticket deal for Switzerland Ticket to Ride.

Usage:
    python -m src.switzerland.random_deal
    python -m src.switzerland.random_deal --config path/to/config.yaml --seed 42
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import yaml


def main(
    *,
    config: str | None = None,
    seed: int | None = None,
) -> Path:
    """Run a random deal.  Returns the output run directory.

    Accepts keyword args directly (from the pipeline) or falls back
    to argparse when called as a standalone script.
    """
    if config is None:
        parser = argparse.ArgumentParser(description="Random deal for Switzerland TTR")
        parser.add_argument(
            "--config",
            default="configs/switzerland/swiss_config.yaml",
            help="Path to config YAML",
        )
        parser.add_argument("--seed", type=int, default=None, help="RNG seed")
        args = parser.parse_args()
        config = args.config
        if seed is None:
            seed = args.seed

    # Load config
    with open(config) as f:
        cfg = yaml.safe_load(f)

    players: list[str] = cfg["players"]
    tickets_per_player: int = int(cfg.get("tickets", 5))
    tickets_min: int = int(cfg.get("tickets_min", 2))
    draw_tickets: int = int(cfg.get("draw_tickets", 3))
    draw_tickets_min: int = int(cfg.get("draw_tickets_min", 1))

    # Load board
    board_rel = cfg.get("board", "boards/switzerland.yaml")
    board_path = Path("data") / board_rel
    if not board_path.exists():
        board_path = Path("data/boards/switzerland.yaml")

    with open(board_path) as f:
        board_data = yaml.safe_load(f)

    board_tickets = board_data.get("tickets", [])
    n_tickets = len(board_tickets)
    total_needed = tickets_per_player * len(players)

    if total_needed > n_tickets:
        raise ValueError(
            f"Not enough tickets: need {total_needed} for {len(players)} players "
            f"x {tickets_per_player}, but deck has {n_tickets}"
        )

    # Shuffle and deal
    rng = random.Random(seed)
    indices = list(range(n_tickets))
    rng.shuffle(indices)

    hands: dict[str, list[int]] = {}
    for i, player in enumerate(players):
        start = i * tickets_per_player
        hand = indices[start : start + tickets_per_player]
        # Randomize display numbering (shuffle within the hand)
        rng.shuffle(hand)
        hands[player] = hand

    remaining_deck = indices[total_needed:]
    rng.shuffle(remaining_deck)

    # Print deal summary
    print(f"Board: {board_path.name}  ({n_tickets} tickets)")
    print(f"Players: {', '.join(players)}")
    print(f"Deal: {tickets_per_player} tickets/player, must keep >= {tickets_min}")
    print(f"Draw: {draw_tickets} tickets, must keep >= {draw_tickets_min}")
    print(f"Deck remaining: {len(remaining_deck)}")
    print()

    for player in players:
        print(f"  {player}:")
        for j, tidx in enumerate(hands[player]):
            t = board_tickets[tidx]
            print(f"    #{j+1}: {t[0]} -> {t[1]} ({t[2]} pts)")
    print()

    # Generate outputs
    from src.switzerland.outputs import generate_outputs

    run_dir = generate_outputs(
        board_data=board_data,
        players=players,
        hands=hands,
        remaining_deck=remaining_deck,
        tickets_min=tickets_min,
        draw_tickets=draw_tickets,
        draw_tickets_min=draw_tickets_min,
    )
    print(f"Outputs: {run_dir}")
    print(f"  Live:    {run_dir / 'live'}")
    print(f"  Backend: {run_dir / 'backend'}")
    return run_dir


if __name__ == "__main__":
    main()
