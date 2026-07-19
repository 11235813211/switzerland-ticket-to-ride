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


| Key | Default if omitted |
|-----|--------------------|
| `players` | **required** |
| `tickets` | `5` |
| `tickets_min` | `2` |
| `draw_tickets` | `3` |
| `draw_tickets_min` | `1` |
| `board` | `boards/switzerland.yaml` |


## 3. Run a game
If you want to use the default game, ("configs/switzerland/swiss_config.yaml") then use the following. Otherwise, specify it in the second command.
```bash
# Base config
python -m src.switzerland.main
```

```bash
# Custom config
# Replace ENTER_FILE_NAME_HERE with your .yaml config!
python -m src.switzerland.main --config configs/switzerland/ENTER_FILE_NAME_HERE.yaml
```


This deals, writes an output folder, and starts the live server in one step.

| Flag | Meaning | Default |
|------|---------|---------|
| `--config` | Path to config YAML | `configs/switzerland/swiss_config.yaml` |
| `--seed` | RNG seed — same seed reproduces the same deal | random |
| `--port` | HTTP port | `8844` |


On startup it prints a URL per player.

Send each player their own link (same Wi-Fi required). Each page shows only that
player's tickets drawn on the board, and refreshes itself when you run `update`.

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
