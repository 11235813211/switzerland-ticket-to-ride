import yaml
import cv2
import numpy as np
from collections import defaultdict
import colorsys
import unicodedata

import os

BOARD_FILE = "data/boards/switzerland.yaml"
IMAGE_FILE = "data/images/switzerland.jpg"

with open(BOARD_FILE, "r") as f:
    board = yaml.safe_load(f)


routes = board["routes"]
city_coords = board["city_coords"]

# Load image
base_img = cv2.imread(IMAGE_FILE)

if base_img is None:
    raise RuntimeError(f"Failed to load board image at: {IMAGE_FILE}")

base_img = cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB)

# ============================================================
# Convert city coordinates into lookup dict
# ============================================================

city_pos = {}

for entry in city_coords:
    city = entry["city"]
    x = entry["x"]
    y = entry["y"]
    city_pos[city] = (x, y)

# ============================================================
# Count routes between city pairs (for double-track detection)
# ============================================================

pair_counts = defaultdict(int)

for r in routes:
    a, b = r[0], r[1]
    key = tuple(sorted((a, b)))
    pair_counts[key] += 1

# ============================================================
# Color map: continuous HSV rainbow based on route length
# ============================================================

all_lengths = sorted(set(r[2] for r in routes))
min_len = min(all_lengths)
max_len = max(all_lengths)

def color_for_length(length):
    """Map route length to an RGB color via a rainbow gradient.

    Short routes = cyan/green, long routes = red/magenta/violet.
    Uses HSV hue from 180° (cyan) down to 280° (violet).
    """
    if max_len == min_len:
        t = 0.0
    else:
        t = (length - min_len) / (max_len - min_len)

    # Hue: 0.5 (cyan) -> 0.0 (red) -> 0.8 (violet)
    # We go cyan -> green -> yellow -> orange -> red -> magenta -> violet
    hue = 0.5 - t * 0.8  # 0.5 to -0.3
    if hue < 0:
        hue += 1.0  # wrap to 0.7-1.0 range (violet/magenta)

    r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return (int(r * 255), int(g * 255), int(b * 255))

# ============================================================
# Collect city names for lookup (with diacritics normalization)
# ============================================================

def strip_accents(s):
    """Remove diacritics so 'u' matches 'ü', etc."""
    nfkd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")

all_cities_lower = {c.lower(): c for c in city_pos}
all_cities_norm = {strip_accents(c.lower()): c for c in city_pos}

# ============================================================
# Drawing function
# ============================================================

def draw_board(len_min, len_max, city_filter):
    """Redraw the board with the given filters."""
    img = base_img.copy()

    # Pre-compute pair index for double-track offsets
    route_draw_info = []
    pair_idx_counter = defaultdict(int)
    for r in routes:
        cityA, cityB = r[0], r[1]
        key = tuple(sorted((cityA, cityB)))
        idx = pair_idx_counter[key]
        pair_idx_counter[key] += 1
        route_draw_info.append((r, key, idx))

    for r, key, idx in route_draw_info:

        cityA, cityB = r[0], r[1]
        length = r[2]

        # --- Apply filters ---
        if length < len_min or length > len_max:
            continue

        if city_filter and city_filter not in (cityA, cityB):
            continue

        # --- Coordinates ---
        x1, y1 = city_pos[cityA]
        x2, y2 = city_pos[cityB]

        total = pair_counts[key]

        # Offset double tracks
        if total == 2:
            dx = x2 - x1
            dy = y2 - y1
            seg_len = np.hypot(dx, dy)
            if seg_len == 0:
                continue
            px = -dy / seg_len
            py = dx / seg_len
            offset = 6
            shift = (idx - 0.5) * 2 * offset
            x1 = int(x1 + px * shift)
            y1 = int(y1 + py * shift)
            x2 = int(x2 + px * shift)
            y2 = int(y2 + py * shift)

        # --- Draw route with length-based color ---
        color = color_for_length(length)
        cv2.line(
            img,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            color,
            3,
            cv2.LINE_AA
        )

    # --- Draw city nodes ---
    for city, (x, y) in city_pos.items():
        if city_filter and city == city_filter:
            cv2.circle(img, (x, y), 10, (255, 255, 0), -1)
            cv2.circle(img, (x, y), 10, (255, 255, 255), 2)
        else:
            cv2.circle(img, (x, y), 6, (255, 0, 0), -1)

        cv2.putText(
            img,
            city,
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return img

# ============================================================
# Interactive matplotlib display with controls
# ============================================================

import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, TextBox

fig, ax = plt.subplots(figsize=(15, 9))
plt.subplots_adjust(left=0.18, bottom=0.08)

img_display = ax.imshow(draw_board(min_len, max_len, ""))
ax.axis("off")
ax.set_title(f"Ticket to Ride — all tracks ({len(routes)} routes), color = length")

# --- Length options for dropdowns ---
len_strs = [str(l) for l in all_lengths]

# --- Min-length radio buttons ---
min_ax = fig.add_axes([0.01, 0.30, 0.07, 0.65])
min_ax.set_title("Min len", fontsize=10, fontweight="bold", pad=8)
min_radio = RadioButtons(min_ax, len_strs, active=0)
for label in min_radio.labels:
    label.set_fontsize(8)

# --- Max-length radio buttons ---
max_ax = fig.add_axes([0.09, 0.30, 0.07, 0.65])
max_ax.set_title("Max len", fontsize=10, fontweight="bold", pad=8)
max_radio = RadioButtons(max_ax, len_strs, active=len(len_strs) - 1)
for label in max_radio.labels:
    label.set_fontsize(8)

# --- Color legend (gradient bar) ---
legend_ax = fig.add_axes([0.01, 0.05, 0.15, 0.20])
legend_ax.set_xlim(min_len - 0.5, max_len + 0.5)
legend_ax.set_ylim(0, 1)
legend_ax.set_yticks([])
legend_ax.set_xlabel("Track length", fontsize=9)
legend_ax.set_title("Color key", fontsize=9, fontweight="bold")
for l in all_lengths:
    c = tuple(v / 255 for v in color_for_length(l))
    legend_ax.bar(l, 1.0, width=0.9, color=c)

# --- City filter text box ---
city_label_ax = fig.add_axes([0.20, 0.93, 0.08, 0.04])
city_label_ax.axis("off")
city_label_ax.text(0.5, 0.5, "City filter:", ha="center", va="center",
                   fontsize=10, fontweight="bold")

city_box_ax = fig.add_axes([0.28, 0.93, 0.15, 0.04])
city_textbox = TextBox(city_box_ax, "", initial="All")

# --- Autocomplete popup ---
autocomplete_texts = []  # list of matplotlib Text objects for suggestions

def clear_autocomplete():
    for t in autocomplete_texts:
        t.remove()
    autocomplete_texts.clear()

def show_autocomplete(text):
    clear_autocomplete()
    matches = find_matches(text)
    if not matches:
        fig.canvas.draw_idle()
        return
    for i, name in enumerate(matches):
        t = fig.text(
            0.28, 0.92 - i * 0.025, name,
            fontsize=9, fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.95),
            zorder=100,
        )
        autocomplete_texts.append(t)
    fig.canvas.draw_idle()

def on_text_change(text):
    show_autocomplete(text)

city_textbox.on_text_change(on_text_change)

# --- State ---
current_min = min_len
current_max = max_len
current_city = ""

def find_matches(text, limit=5):
    """Return up to `limit` city names matching text (accent-insensitive)."""
    text = text.strip()
    if not text or text.lower() == "all":
        return []
    norm = strip_accents(text.lower())
    # Prefix matches first, then substring matches
    prefix = [c for key, c in all_cities_norm.items() if key.startswith(norm)]
    substr = [c for key, c in all_cities_norm.items()
              if norm in key and not key.startswith(norm)]
    return (prefix + substr)[:limit]

def resolve_city(text):
    """Resolve typed text to a city name (case-insensitive, accent-insensitive)."""
    text = text.strip()
    if not text or text.lower() == "all":
        return ""
    norm = strip_accents(text.lower())
    # Exact match (normalized)
    if norm in all_cities_norm:
        return all_cities_norm[norm]
    matches = find_matches(text)
    if len(matches) == 1:
        return matches[0]
    return ""

def count_visible_routes():
    count = 0
    for r in routes:
        length = r[2]
        if length < current_min or length > current_max:
            continue
        if current_city and current_city not in (r[0], r[1]):
            continue
        count += 1
    return count

def update():
    img = draw_board(current_min, current_max, current_city)
    img_display.set_data(img)

    n = count_visible_routes()
    parts = []
    if current_min == current_max:
        parts.append(f"{current_min}-train tracks")
    elif current_min == min_len and current_max == max_len:
        parts.append("all tracks")
    else:
        parts.append(f"{current_min}–{current_max} train tracks")
    if current_city:
        parts.append(current_city)
    else:
        parts.append("all cities")
    ax.set_title(
        f"Ticket to Ride — {parts[0]}, {parts[1]}  ({n} routes)",
        fontsize=12
    )
    fig.canvas.draw_idle()

def on_min_change(label):
    global current_min, current_max
    current_min = int(label)
    # Clamp: if min > max, bump max up
    if current_min > current_max:
        current_max = current_min
        max_idx = len_strs.index(str(current_max))
        max_radio.set_active(max_idx)
    update()

def on_max_change(label):
    global current_min, current_max
    current_max = int(label)
    # Clamp: if max < min, bump min down
    if current_max < current_min:
        current_min = current_max
        min_idx = len_strs.index(str(current_min))
        min_radio.set_active(min_idx)
    update()

def on_city_submit(text):
    global current_city
    clear_autocomplete()
    current_city = resolve_city(text)
    if current_city:
        city_textbox.set_val(current_city)
    else:
        city_textbox.set_val("All")
    update()

min_radio.on_clicked(on_min_change)
max_radio.on_clicked(on_max_change)
city_textbox.on_submit(on_city_submit)

plt.show()
