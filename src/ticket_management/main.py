"""Run ticket-management pre-computations for a Ticket to Ride board.

By default runs all three modules (track weights, contestation, compatibility).
Use flags to run only specific modules.

Usage:
    python main.py                          # all modules, usa board
    python main.py --board europe           # all modules, europe board
    python main.py --weights                # track weights only
    python main.py --contestation           # contestation only
    python main.py --compatibility          # compatibility only
    python main.py --weights --contestation # weights + contestation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow imports from src/core and sibling modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import GameConfig  # noqa: E402

from contestation_score import compute_contestation  # noqa: E402
from line_compatibility import compute_line_compatibility  # noqa: E402
from track_weights import compute_track_weights  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ticket-management pre-computations.",
    )
    parser.add_argument(
        "--board",
        default="usa",
        help="Board name (must have a matching data/boards/<name>.yaml). Default: usa",
    )
    parser.add_argument(
        "--weights",
        action="store_true",
        help="Run track-weights computation only",
    )
    parser.add_argument(
        "--contestation",
        action="store_true",
        help="Run contestation-score computation only",
    )
    parser.add_argument(
        "--compatibility",
        action="store_true",
        help="Run line-compatibility computation only",
    )
    args = parser.parse_args()

    # If no specific flags, run all
    run_all = not (args.weights or args.contestation or args.compatibility)

    # Resolve board path via config
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "base_config.yaml"
    cfg = GameConfig.load(config_path)

    board_path = project_root / "data" / "boards" / f"{args.board}.yaml"
    if not board_path.exists():
        print(f"Error: board file not found: {board_path}")
        sys.exit(1)

    if run_all or args.weights:
        print("=" * 60)
        print("TRACK WEIGHTS")
        print("=" * 60)
        compute_track_weights(board_path, cfg=cfg)
        print()

    if run_all or args.contestation:
        print("=" * 60)
        print("CONTESTATION SCORES")
        print("=" * 60)
        compute_contestation(board_path)
        print()

    if run_all or args.compatibility:
        print("=" * 60)
        print("LINE COMPATIBILITY")
        print("=" * 60)
        compute_line_compatibility(board_path)
        print()

    print("Done.")


if __name__ == "__main__":
    main()
