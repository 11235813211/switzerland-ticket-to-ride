"""Switzerland Ticket to Ride — full pipeline.

Runs a random deal, generates outputs, then starts the live host.

Usage:
    python -m src.switzerland.main
    python -m src.switzerland.main --config configs/switzerland/swiss_config.yaml --seed 42 --port 8844
"""

from __future__ import annotations

import argparse

from src.switzerland.random_deal import main as deal
from src.switzerland.host import main as host, PORT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Switzerland TTR: deal + host pipeline",
    )
    parser.add_argument(
        "--config",
        default="configs/switzerland/swiss_config.yaml",
        help="Path to config YAML",
    )
    parser.add_argument("--seed", type=int, default=None, help="RNG seed")
    parser.add_argument("--port", type=int, default=PORT, help="HTTP port")
    args = parser.parse_args()

    # Step 1: random deal → outputs
    run_dir = deal(config=args.config, seed=args.seed)
    print()

    # Step 2: start live host
    host(run_dir=run_dir, port=args.port)


if __name__ == "__main__":
    main()
