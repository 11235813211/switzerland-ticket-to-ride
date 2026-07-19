#!/usr/bin/env python3
"""Generate routes for the Switzerland Ticket to Ride board.

Uses image-based border detection: Switzerland is colored (green/orange)
while outside areas are gray. We build a binary mask from the image and
check that route lines stay within the colored area.
"""

import math
import os
from itertools import combinations

import numpy as np
from PIL import Image, ImageFilter

# Image is 3456x2304 pixels, board is 36" x 24" → 96 px/inch
PX_PER_INCH = 96.0
COLINEAR_RADIUS_INCHES = 0.25
COLINEAR_RADIUS_PX = COLINEAR_RADIUS_INCHES * PX_PER_INCH  # 24 px

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_PATH = os.path.join(SCRIPT_DIR, '..', 'data', 'images', 'switzerland.jpg')

# City coordinates (from switzerland.yaml city_coords)
CITIES = {
    "Schaffhausen": (2015, 212),
    "Kreuzlingen": (2293, 220),
    "Basel": (1270, 370),
    "Winterthur": (2070, 388),
    "Baden": (1780, 431),
    "St. Gallen": (2561, 459),
    "Aarau": (1615, 494),
    "Porrentruy": (901, 503),
    "Zurich": (1944, 521),
    "Olten": (1467, 552),
    "Appenzell": (2614, 569),
    "Rapperswil-Jona": (2162, 675),
    "Zug": (1943, 743),
    "Biel": (1003, 797),
    "Luzern": (1799, 887),
    "Glarus": (2329, 887),
    "Neuenburg": (793, 950),
    "Bern": (1168, 1021),
    "Altdorf": (2023, 1074),
    "Chur": (2668, 1082),
    "Valsot": (3303, 1091),
    "Freiburg": (952, 1160),
    "Yverdon-les-Bains": (592, 1177),
    "Breil-Brigels": (2370, 1190),
    "Thun": (1288, 1225),
    "Zernez": (3093, 1225),
    "Meiringen": (1705, 1242),
    "Andermatt": (1999, 1336),
    "Val Müstair": (3321, 1336),
    "Lauterbrunnen": (1486, 1397),
    "Rheinwald": (2511, 1420),
    "St. Moritz": (2940, 1438),
    "Lausanne": (575, 1455),
    "Saanen": (997, 1490),
    "Vevey": (712, 1503),
    "Fiesch": (1648, 1601),
    "Biasca": (2267, 1611),
    "Bregaglia": (2759, 1611),
    "Poschiavo": (3084, 1635),
    "Visp": (1485, 1697),
    "Sion": (1117, 1763),
    "Bellinzona": (2328, 1781),
    "Geneva": (182, 1791),
    "Locarno": (2127, 1816),
    "Martigny": (883, 1897),
    "Zermatt": (1386, 1992),
    "Arolla": (1192, 1998),
    "Lugano": (2267, 1998),
}

# Known flat routes: [city_a, city_b, length]
# Using YAML city names (Freiburg, Fiesch, Breil-Brigels)
KNOWN_FLAT = [
    ("Lugano", "Bellinzona", 2),
    ("Lugano", "Locarno", 2),
    ("Locarno", "Bellinzona", 1),
    ("Locarno", "Biasca", 2),
    ("Biasca", "Bellinzona", 1),
    ("Bregaglia", "St. Moritz", 2),
    ("Breil-Brigels", "Chur", 2),
    ("Glarus", "Chur", 6),
    ("Lauterbrunnen", "Meiringen", 3),
    ("Lauterbrunnen", "Thun", 3),
    ("Martigny", "Sion", 2),
    ("Sion", "Visp", 3),
    ("Visp", "Fiesch", 1),
    ("Chur", "Appenzell", 5),
    ("Glarus", "Rapperswil-Jona", 3),
    ("Glarus", "Appenzell", 5),
    ("Zug", "Glarus", 5),
    ("Glarus", "Kreuzlingen", 6),
    ("Glarus", "St. Gallen", 5),
    ("Glarus", "Winterthur", 5),
    ("Freiburg", "Lauterbrunnen", None),  # no length given, calculate
    ("Rapperswil-Jona", "Chur", 7),
    ("Meiringen", "Luzern", 4),
    ("Altdorf", "Luzern", 2),
    ("Altdorf", "Zug", 2),
    ("Geneva", "Lausanne", 5),
    ("Meiringen", "Altdorf", 6),
    ("Meiringen", "Thun", 5),
    ("Meiringen", "Freiburg", 8),
    ("Neuenburg", "Porrentruy", 4),
    ("Geneva", "Yverdon-les-Bains", 8),
    ("Porrentruy", "Basel", 4),
    ("Basel", "Schaffhausen", 8),
    ("Schaffhausen", "Kreuzlingen", 3),
    ("Baden", "Schaffhausen", None),  # no length given, calculate
]

# Cities with restricted connectivity due to geography.
# These cities can ONLY connect to the listed neighbors via computed
# (non-prescribed) routes.  Prescribed routes in KNOWN_FLAT /
# KNOWN_MOUNTAIN always bypass this check, so mountain-pass connections
# (e.g. Locarno–Meiringen, Bellinzona–Rheinwald) are still included.
#
# Geneva: peninsula surrounded by Lake Geneva and France.
# Lugano/Locarno/Bellinzona: deep in the Ticino pocket; straight
#   lines going north through the Gotthard stay within the map's
#   colored area but represent unrealistic 15+ train routes.
RESTRICTED_CITIES = {
    "Geneva":     {"Lausanne", "Yverdon-les-Bains"},
    "Lugano":     {"Bellinzona", "Locarno", "Biasca"},
    "Locarno":    {"Bellinzona", "Lugano", "Biasca"},
    "Bellinzona": {"Lugano", "Locarno", "Biasca"},
}

# Known mountain routes: [city_a, city_b, length]
KNOWN_MOUNTAIN = [
    ("Locarno", "Bellinzona", 2),
    ("Biasca", "Andermatt", 3),
    ("Locarno", "Andermatt", 4),
    ("Bellinzona", "Rheinwald", 4),
    ("Biasca", "Rheinwald", 3),
    ("Rheinwald", "Bregaglia", 3),
    ("Rheinwald", "St. Moritz", 3),
    ("St. Moritz", "Poschiavo", 2),
    ("Bregaglia", "Poschiavo", 3),
    ("St. Moritz", "Val Müstair", 4),
    ("Zernez", "Poschiavo", 4),
    ("Poschiavo", "Valsot", 6),
    ("Chur", "Valsot", 6),
    ("Fiesch", "Locarno", 6),
    ("Locarno", "Lauterbrunnen", 7),
    ("Locarno", "Meiringen", 6),
    ("Valsot", "Val Müstair", 2),
    ("Poschiavo", "Val Müstair", 5),
    ("Fiesch", "Biasca", 6),
    ("Appenzell", "Valsot", 10),
    ("Glarus", "Valsot", 10),
    ("Rheinwald", "Val Müstair", 8),
    ("Breil-Brigels", "Bregaglia", 6),
    ("Appenzell", "Zernez", 8),
]


def build_switzerland_mask(image_path):
    """Build a binary mask of Switzerland from the map image.

    Strategy:
    1. Threshold on color saturation (Switzerland = colored, outside = gray)
    2. Dilate to bridge small gaps (city dots, rivers, thin text)
    3. Flood-fill from image edges to mark "definitely outside"
    4. Everything NOT reachable from edges = inside Switzerland
       (this correctly includes lakes like Lake Geneva as "inside")
    5. Final dilation for safety margin
    """
    from collections import deque

    img = Image.open(image_path).convert('RGB')
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]

    # Compute saturation: (max - min) / max
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / mx, 0)

    # Threshold: saturation > 0.06 means colored (Switzerland)
    colored = sat > 0.06

    # Dilate the colored mask to bridge small gaps (rivers, dots, text)
    colored_img = Image.fromarray((colored * 255).astype(np.uint8), mode='L')
    for _ in range(4):
        colored_img = colored_img.filter(ImageFilter.MaxFilter(7))
    barrier = np.array(colored_img) > 127

    # Flood-fill from all edge pixels that are NOT colored
    # Anything reachable from the edge through non-colored pixels = outside
    outside = np.zeros((h, w), dtype=bool)
    queue = deque()

    # Seed from all 4 edges
    for x in range(w):
        if not barrier[0, x]:
            outside[0, x] = True
            queue.append((0, x))
        if not barrier[h-1, x]:
            outside[h-1, x] = True
            queue.append((h-1, x))
    for y in range(h):
        if not barrier[y, 0]:
            outside[y, 0] = True
            queue.append((y, 0))
        if not barrier[y, w-1]:
            outside[y, w-1] = True
            queue.append((y, w-1))

    # BFS flood fill
    while queue:
        cy, cx = queue.popleft()
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not outside[ny, nx] and not barrier[ny, nx]:
                outside[ny, nx] = True
                queue.append((ny, nx))

    # Inside = everything NOT outside
    mask = ~outside

    # Minimal dilation — just enough to bridge rivers, city dots,
    # and text labels, but NOT enough to bridge Italy protrusions
    # or Lake Geneva.  Prescribed routes bypass the border check
    # anyway, and RESTRICTED_CITIES handles Geneva.
    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode='L')
    for _ in range(2):
        mask_img = mask_img.filter(ImageFilter.MaxFilter(5))

    mask_arr = np.array(mask_img) > 127

    return mask_arr


def line_stays_inside(ax, ay, bx, by, mask, num_samples=150):
    """Check if a line from (ax,ay) to (bx,by) stays within the mask.

    Samples points along the line and checks each against the mask.
    Returns True if the line stays inside, False if it goes outside.
    """
    h, w = mask.shape
    for i in range(num_samples + 1):
        t = i / num_samples
        px = int(ax + t * (bx - ax))
        py = int(ay + t * (by - ay))
        # Clamp to image bounds
        px = max(0, min(w - 1, px))
        py = max(0, min(h - 1, py))
        if not mask[py, px]:
            return False
    return True


def point_to_segment_distance(px, py, ax, ay, bx, by):
    """Distance from point (px,py) to line segment (ax,ay)-(bx,by)."""
    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    if len_sq == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def is_colinear(city_a, city_b, all_cities, radius_px):
    """Check if line from city_a to city_b passes within radius of any other city."""
    ax, ay = all_cities[city_a]
    bx, by = all_cities[city_b]
    for name, (cx, cy) in all_cities.items():
        if name == city_a or name == city_b:
            continue
        dist = point_to_segment_distance(cx, cy, ax, ay, bx, by)
        if dist <= radius_px:
            return True, name
    return False, None


def euclidean_distance_inches(city_a, city_b):
    """Euclidean distance in inches between two cities."""
    ax, ay = CITIES[city_a]
    bx, by = CITIES[city_b]
    dist_px = math.hypot(bx - ax, by - ay)
    return dist_px / PX_PER_INCH


def calc_trains(length_inches):
    """Calculate number of trains: n = floor((length - 0.3) / 1.0)"""
    n = math.floor((length_inches - 0.3) / 1.0)
    return max(1, n)  # minimum 1 train


def make_route_key(a, b):
    """Canonical key for a city pair."""
    return tuple(sorted([a, b]))


def main():
    print("# Building Switzerland mask from image...", flush=True)
    mask = build_switzerland_mask(IMAGE_PATH)
    print(f"# Mask shape: {mask.shape}, "
          f"coverage: {mask.sum()}/{mask.size} "
          f"({100*mask.sum()/mask.size:.1f}%)", flush=True)

    # Verify all cities are inside the mask
    for name, (x, y) in CITIES.items():
        if not mask[y, x]:
            # City dot itself might be black — check a small neighborhood
            found = False
            for dy in range(-20, 21):
                for dx in range(-20, 21):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1]:
                        if mask[ny, nx]:
                            found = True
                            break
                if found:
                    break
            if not found:
                print(f"# WARNING: City {name} at ({x}, {y}) is outside the mask!")

    # Build sets of known routes
    known_routes = {}  # key -> (length, terrain)

    for city_a, city_b, length in KNOWN_FLAT:
        key = make_route_key(city_a, city_b)
        if key in known_routes:
            existing_len, existing_terrain = known_routes[key]
            if existing_terrain == "mountain":
                known_routes[key] = (length, "both")
            else:
                known_routes[key] = (length, "flat")
        else:
            known_routes[key] = (length, "flat")

    for city_a, city_b, length in KNOWN_MOUNTAIN:
        key = make_route_key(city_a, city_b)
        if key in known_routes:
            existing_len, existing_terrain = known_routes[key]
            if existing_terrain == "flat":
                known_routes[key] = (existing_len, "both")
            else:
                known_routes[key] = (length, "mountain")
        else:
            known_routes[key] = (length, "mountain")

    city_names = sorted(CITIES.keys())
    routes = []
    skipped_colinear = []
    skipped_outside = []

    for city_a, city_b in combinations(city_names, 2):
        key = make_route_key(city_a, city_b)

        if key in known_routes:
            length, terrain = known_routes[key]
            if length is None:
                dist = euclidean_distance_inches(city_a, city_b)
                length = calc_trains(dist)

            if terrain == "both":
                flat_len = None
                mtn_len = None
                for ca, cb, ln in KNOWN_FLAT:
                    if make_route_key(ca, cb) == key:
                        flat_len = ln
                        break
                for ca, cb, ln in KNOWN_MOUNTAIN:
                    if make_route_key(ca, cb) == key:
                        mtn_len = ln
                        break
                if flat_len is None:
                    dist = euclidean_distance_inches(city_a, city_b)
                    flat_len = calc_trains(dist)
                if mtn_len is None:
                    dist = euclidean_distance_inches(city_a, city_b)
                    mtn_len = calc_trains(dist)
                routes.append((city_a, city_b, flat_len, False, "gray", "flat"))
                routes.append((city_a, city_b, mtn_len, False, "gray", "mountain"))
            else:
                routes.append((city_a, city_b, length, False, "gray", terrain))
            continue

        # Not a known route — compute it

        # Check restricted-city connectivity
        restricted = False
        for rc, allowed in RESTRICTED_CITIES.items():
            if rc in (city_a, city_b):
                other = city_b if rc == city_a else city_a
                if other not in allowed:
                    skipped_outside.append((city_a, city_b))
                    restricted = True
                    break
        if restricted:
            continue

        ax, ay = CITIES[city_a]
        bx, by = CITIES[city_b]

        # Check if route goes outside Switzerland using image mask
        if not line_stays_inside(ax, ay, bx, by, mask):
            skipped_outside.append((city_a, city_b))
            continue

        # Check colinearity
        colinear, blocking_city = is_colinear(city_a, city_b, CITIES, COLINEAR_RADIUS_PX)
        if colinear:
            skipped_colinear.append((city_a, city_b, blocking_city))
            continue

        # Calculate length
        dist = euclidean_distance_inches(city_a, city_b)
        n = calc_trains(dist)

        routes.append((city_a, city_b, n, False, "gray", "flat"))

    # Sort routes by region/geography (roughly by average y coordinate, then x)
    def route_sort_key(r):
        city_a, city_b = r[0], r[1]
        ax, ay = CITIES[city_a]
        bx, by = CITIES[city_b]
        avg_y = (ay + by) / 2
        avg_x = (ax + bx) / 2
        return (avg_y, avg_x)

    routes.sort(key=route_sort_key)

    # Print YAML output
    print("routes:")
    for city_a, city_b, length, is_double, color, terrain in routes:
        double_str = "true" if is_double else "false"
        print(f'  - [{city_a}, {city_b}, {length}, {double_str}, {color}, {terrain}]')

    print(f"\n# Total routes: {len(routes)}")
    print(f"# Skipped (colinear): {len(skipped_colinear)}")
    print(f"# Skipped (outside border): {len(skipped_outside)}")

    # Print details for debugging
    print("\n# --- Outside border skips ---")
    for a, b in sorted(skipped_outside):
        print(f"#   {a} - {b}")


if __name__ == "__main__":
    main()
