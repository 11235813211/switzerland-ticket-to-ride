# Switzerland Ticket to Ride — How to Run a Game

Deal tickets, serve a private hand page to each player's phone, and manage draws
from a terminal.

---

## 1. One-time setup

```bash
cd /Users/trentmosher/Software/00_TOOLS/07_Ticket_to_Ride2
source .venv/bin/activate
```

All commands below assume you are in the project root with the venv active.
Paths in the code are relative to the project root, so **don't run from a
subdirectory.**

---

## 2. Configure players and ticket counts

Edit [configs/switzerland/swiss_config.yaml](configs/switzerland/swiss_config.yaml):

```yaml
players:
  - Trent
  - Julie
  - Courtney

tickets: 5           # tickets dealt to each player at the start
tickets_min: 2       # minimum each player must keep from the initial deal

draw_tickets: 3      # tickets handed out on a mid-game draw
draw_tickets_min: 1  # minimum to keep from a draw
```

**Number of players** = the length of the `players` list. Add or remove names to
change the player count — there is no separate count setting.

**Player names** become the URL and filename for each hand page
(`Trent` → `Trent.html`), and they are what you type at the CLI. Use single
words with no spaces or accents.

**Limits.** The Switzerland board has **101 tickets**. `tickets × players` must
not exceed that, so the deal fails fast if you ask for too many. Everything left
over becomes the draw deck.

### Using a different config file

To keep separate setups (e.g. a 2-player and a 5-player game), copy the file and
pass it with `--config`:

```bash
cp configs/switzerland/swiss_config.yaml configs/switzerland/five_player.yaml
# edit the copy, then:
python -m src.switzerland.main --config configs/switzerland/five_player.yaml
```

The path is relative to the project root (or absolute). `--config` works on both
`src.switzerland.main` and `src.switzerland.random_deal`; if you omit it, both
default to `configs/switzerland/swiss_config.yaml`.

**`host` has no `--config` flag.** The config is snapshotted into
`deal.json` when the deal is made, so `host` reads its settings from the run
folder. To change a setting you re-deal — you can't swap configs mid-game.

**Configs are standalone — there is no inheritance.** The file you pass is read
on its own; it does *not* merge with `configs/base_config.yaml`. (That file
belongs to the separate USA optimizer under [src/core/](src/core/) and is
ignored by the Switzerland game.) Every key you want must be present in the file
you pass, though all of them except `players` fall back to a built-in default:

| Key | Default if omitted |
|-----|--------------------|
| `players` | **required** |
| `tickets` | `5` |
| `tickets_min` | `2` |
| `draw_tickets` | `3` |
| `draw_tickets_min` | `1` |
| `board` | `boards/switzerland.yaml` |

**Choosing a board.** An optional `board:` key selects the ticket deck, resolved
relative to `data/`:

```yaml
board: boards/switzerland.yaml   # 101 tickets (default)
```

Available boards are in [data/boards/](data/boards/). If the path doesn't exist
the code silently falls back to `data/boards/switzerland.yaml`, so a typo here
looks like the board setting was ignored rather than raising an error.

---

## 3. Run a game

```bash
python -m src.switzerland.main
```

This deals, writes an output folder, and starts the live server in one step.

| Flag | Meaning | Default |
|------|---------|---------|
| `--config` | Path to config YAML | `configs/switzerland/swiss_config.yaml` |
| `--seed` | RNG seed — same seed reproduces the same deal | random |
| `--port` | HTTP port | `8844` |

```bash
# 5-player game on a different port
python -m src.switzerland.main --config configs/switzerland/five_player.yaml --port 9000

# Reproducible deal for testing
python -m src.switzerland.main --seed 42
```

On startup it prints a URL per player:

```
Players: Trent, Julie, Courtney
Live server started: http://192.168.1.42:8844/
Trent:    http://192.168.1.42:8844/Trent.html
Julie:    http://192.168.1.42:8844/Julie.html
Courtney: http://192.168.1.42:8844/Courtney.html
```

Send each player their own link (same Wi-Fi required). Each page shows only that
player's tickets drawn on the board, and refreshes itself when you run `update`.

### Running the two halves separately

```bash
python -m src.switzerland.random_deal              # deal only
python -m src.switzerland.host                     # host the most recent run
python -m src.switzerland.host --dir outputs/20260718_152926
```

`host` with no `--dir` picks the newest folder in `outputs/` that has a `live/`
subfolder — useful for resuming after a crash or closing the terminal.

---

## 4. The game loop

Ticket keep/discard decisions are made by **editing a YAML file**, then telling
the host to lock them in.

1. Players look at their pages and tell you which tickets they're keeping (by
   the `#N` shown on their page).
2. You edit `outputs/<run>/backend/kept_tickets.yaml` — delete the numbers each
   player is **discarding**, leave the ones they keep.
3. Type `update .` at the host prompt.

Starting file (everything kept by default):

```yaml
Trent:
  - 1
  - 2
  - 3
  - 4
  - 5
```

After Trent discards #2 and #4:

```yaml
Trent:
  - 1
  - 3
  - 5
```

`update` checks the minimums (`tickets_min` / `draw_tickets_min`) and refuses
anything illegal — including removing a ticket that was already locked in on an
earlier round. Each refusal offers a `y/n` override if you need to fix a
mis-entry.

### Host commands

| Command | Effect |
|---------|--------|
| `draw <name> [name2 ...]` | Deal `draw_tickets` more tickets to those players (confirms each) |
| `undraw <name>` | Undo that player's most recent draw and set the tickets aside; only works while the draw is still pending |
| `update .` | Lock in every player with pending tickets |
| `update <name> [name2]` | Lock in specific players |
| `update` | Prompts before locking in everyone |
| `deck` | Cards left in the draw deck / set aside |
| `status` | Every player's kept, discarded, and pending tickets |
| `help`, `h` | Command list |
| `quit`, `q` | Stop the server and exit |

The prompt shows `Pending: <names>` whenever someone has unlocked tickets, so
you always know who you're waiting on.

### A typical game

```
> status                  # confirm the deal
                          # (edit kept_tickets.yaml with everyone's keeps)
> update .                # lock in the opening hands
...
> draw Julie              # Julie draws mid-game
                          # (edit kept_tickets.yaml — Julie's new #6/#7/#8)
> update Julie            # lock her draw in
> deck
> q
```

Newly drawn tickets are appended to `kept_tickets.yaml` as already-kept, so you
only ever delete numbers, never add them.

---

## 5. Where things live

```
outputs/20260718_152926/
  live/                    # served over HTTP — one page per player
    Trent.html
  backend/                 # game state — do not delete mid-game
    deal.json              # hands, deck order, set-aside pile
    player_state.json      # per-draw kept / discarded / pending
    kept_tickets.yaml      # ← the file you edit
```

Each run gets its own timestamped folder, so old games are never overwritten.
`deal.json` and `player_state.json` are written by the host — edit
`kept_tickets.yaml` only.

---

## 6. Troubleshooting

**Players can't load the page.** Everyone must be on the same Wi-Fi. If the
printed IP looks wrong (`127.0.0.1`), the LAN lookup failed — check the network.
macOS may also prompt to allow incoming connections the first time; accept it.

**Port already in use.** A previous host is still running. Quit it with `q`, or
start on another port with `--port 9000`.

**"Unknown player: x".** Names are case-sensitive and must match the config
exactly — `Trent`, not `trent`.

**Pages don't refresh after `update`.** Reload manually. Auto-reload is
currently broken: the SSE endpoint in
[src/switzerland/host.py:75](src/switzerland/host.py#L75) sends the content type
`text/event-ssam` instead of `text/event-stream`, so browsers never open the
event stream. One-character fix if you want it working.

**`--port` is ignored when running `host` standalone.**
[src/switzerland/host.py:428](src/switzerland/host.py#L428) is `port = port`, a
no-op, so `args.port` never reaches the server and it always binds `8844`.
Running through `src.switzerland.main` passes the port correctly.

**Wrong keeps locked in.** Fix `kept_tickets.yaml` and run `update` again —
answer `y` to the override prompt.
