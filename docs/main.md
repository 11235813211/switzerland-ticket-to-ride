# Running the Fair Deal Generator

**Source:** `src/core/main.py`

## Quick start

```bash
python src/core/main.py
```

This loads `configs/base_config.yaml`, runs the optimizer, and writes all outputs to `outputs/`.

## Command-line options

| Flag | Description | Default |
|------|-------------|---------|
| `-c`, `--config` | Path to config YAML | `configs/base_config.yaml` |
| `--iterations` | Override SA iteration count | from config (`3000`) |
| `--seed` | Override random seed for reproducibility | from config (`null` = random) |
| `-o`, `--output` | Output directory | `outputs/` |

### Examples

```bash
# Custom config
python src/core/main.py -c configs/tournament.yaml

# Quick test run (fewer iterations)
python src/core/main.py --iterations 100 --seed 42

# Full run with custom output location
python src/core/main.py --iterations 5000 -o /tmp/ttr_results
```

## What it does

1. Loads the board and config
2. Runs simulated annealing to find the fairest ticket assignment across players
3. Prints the optimized deal to the console
4. Generates all output files

## Output structure

Each run creates a timestamped folder in `outputs/`:

```
outputs/
  2026-03-16_211500/
    admin/
      master.html          # Full report: images, tables, all metrics
    live/
      Courtney.html        # Simple ticket card for Courtney
      Trent.html           # Simple ticket card for Trent
      ...
    backend/
      kept_tickets.yaml    # Machine-readable ticket assignments
      player_state.json    # Full state: tickets, tree results, metrics
  archive/
    2026-03-16_200000/     # Previous runs are auto-archived here
    ...
```

Only one active run exists outside `archive/`. When a new run starts, the previous one is moved into `archive/` automatically.

### admin/master.html

Self-contained HTML with:

- Per-player ticket visualization and optimal tree visualization (side by side)
- Combined all-players tree overlay
- Tree result stats table (cars, track points, longest path, etc.) with mean/std/range
- Fairness metrics table (all `PlayerMetrics` fields) with mean/std/range
- Dealt tickets table with numbered tickets (`#1`, `#2`, etc.)

### live/\<Name\>.html

Minimal per-player pages showing just their numbered ticket list. Suitable for sharing on a phone or tablet during a game.

### backend/kept_tickets.yaml

```yaml
Courtney:
- {num: 1, city_a: Seattle, city_b: New York, points: 22}
- {num: 2, city_a: Portland, city_b: Phoenix, points: 11}
...
```

### backend/player_state.json

Full JSON dump of each player's tickets, tree result, and all fairness metrics. Includes a timestamp and the optimizer's deviation score.

## Config reference

See `configs/base_config.yaml` for all available options:

| Key | Description | Default |
|-----|-------------|---------|
| `board` | Board YAML path (relative to `data/`) | `boards/usa.yaml` |
| `players` | List of player names | — |
| `tickets` | Tickets dealt per player | `4` |
| `unused_train_value` | Point value per unused train car | `3.05` |
| `contestation_gradient` | Weight for contestation in fairness score | `0.5` |
| `compatibility_gradient` | Weight for ticket compatibility | `0.5` |
| `compatibility_skew_gradient` | Weight for compatibility skew | `0.5` |
| `ticket_points_gradient` | Weight for avg dealt ticket value | `0.5` |
| `iterations` | SA iterations (more = better balance) | `3000` |
| `seed` | Random seed (`null` = random) | `null` |
| `extra_draw_num` | Tickets drawn in extra draw phase | `3` |
| `extra_draw_min_select` | Minimum tickets kept from extra draw | `1` |
