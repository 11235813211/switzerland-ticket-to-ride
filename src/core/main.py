"""Ticket to Ride — Fair Deal Generator.

Runs the optimizer and generates all output artifacts.

Usage:
    python main.py
    python main.py -c ../../configs/custom.yaml
    python main.py --iterations 5000 --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src/core and src/board_visualization are importable
_CORE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_CORE_DIR))
sys.path.insert(0, str(_CORE_DIR.parent / "board_visualization"))

from models import Board, GameConfig  # noqa: E402
from optimizer import optimize, OptimizationContext, print_deal  # noqa: E402
from outputs import generate_outputs  # noqa: E402

PROJECT_ROOT = _CORE_DIR.parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ticket to Ride — Fair Deal Generator",
    )
    parser.add_argument(
        "-c", "--config",
        default=str(PROJECT_ROOT / "configs" / "base_config.yaml"),
        help="Path to config YAML (default: configs/base_config.yaml)",
    )
    parser.add_argument(
        "--iterations", type=int, default=None,
        help="Override number of SA iterations",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed (for reproducibility)",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output directory (default: <project>/outputs/)",
    )
    args = parser.parse_args()

    # Load config
    cfg = GameConfig.load(args.config)
    if args.iterations is not None:
        cfg.iterations = args.iterations
    if args.seed is not None:
        cfg.seed = args.seed

    board = Board(cfg.board_path)

    print(f"Board: {board.name}  ({board.n} cities, {len(board.edges)} edges)")
    print(f"Players: {', '.join(cfg.players)}")
    print(f"Tickets per player: {cfg.tickets_per_player}")
    print()

    # Run optimizer
    deal = optimize(board, cfg)
    print()
    print_deal(board, deal)

    # Reconstruct TreeResults (hits cache from optimizer)
    ctx = OptimizationContext(board, cfg)
    results = [ctx.get_tree(frozenset(h)) for h in deal.hands]

    # Generate all outputs
    outputs_root = Path(args.output) if args.output else PROJECT_ROOT / "outputs"
    generate_outputs(board, cfg, deal, results, outputs_root)


if __name__ == "__main__":
    main()
