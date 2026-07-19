"""
High Fidelity Ticket to Ride City Detector
------------------------------------------

Detects city nodes on Ticket to Ride boards by color.
"""

import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ── color presets ─────────────────────────────────────────────────────────────
# Each preset: list of (lower_hsv, upper_hsv) ranges
COLOR_PRESETS: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
    "orange": [
        (np.array([0, 120, 120]),  np.array([10, 255, 255])),
        (np.array([10, 120, 120]), np.array([25, 255, 255])),
    ],
    "black": [
        (np.array([0, 0, 0]),   np.array([180, 255, 50])),
    ],
}

# Black dots sit on dark terrain, so the raw mask includes a halo of
# surrounding terrain pixels.  Erode strips the halo, dilate restores
# the dot to its original size.
BLACK_ERODE_KERNEL = 5
BLACK_ERODE_ITERS = 3


def detect_cities(
    image_path: str,
    color: str = "orange",
    border_pct: float = 0.05,
    area_min: int = 200,
    area_max: int = 250,
    circularity_min: float = 0.80,
) -> list[tuple[int, int]]:
    """Detect city dots of a given color and return their (x, y) centroids."""

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]

    # ── border mask ───────────────────────────────────────────────────────
    mask_border = np.zeros((h, w), dtype=np.uint8)
    x0, x1 = int(w * border_pct), int(w * (1 - border_pct))
    y0, y1 = int(h * border_pct), int(h * (1 - border_pct))
    mask_border[y0:y1, x0:x1] = 255

    # ── color isolation ───────────────────────────────────────────────────
    ranges = COLOR_PRESETS[color]
    mask = cv2.inRange(hsv, ranges[0][0], ranges[0][1])
    for lo, hi in ranges[1:]:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo, hi))
    mask = cv2.bitwise_and(mask, mask_border)

    # ── clean ─────────────────────────────────────────────────────────────
    k3 = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)

    if color == "black":
        # Erode to strip dark-terrain halo, then dilate back
        ke = np.ones((BLACK_ERODE_KERNEL, BLACK_ERODE_KERNEL), np.uint8)
        mask = cv2.erode(mask, ke, iterations=BLACK_ERODE_ITERS)
        mask = cv2.dilate(mask, ke, iterations=BLACK_ERODE_ITERS)
    else:
        k5 = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)

    # ── connected components ──────────────────────────────────────────────
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    cities: list[tuple[int, int]] = []
    output = img.copy()

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if not (area_min < area < area_max):
            continue

        component = (labels == i).astype("uint8") * 255
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        perimeter = cv2.arcLength(contours[0], True)
        if perimeter == 0:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < circularity_min:
            continue

        x = int(centroids[i][0])
        y = int(centroids[i][1])
        cities.append((x, y))
        cv2.circle(output, (x, y), 16, (0, 255, 0), 3)
        cv2.circle(output, (x, y), 3, (0, 255, 0), -1)

    # ── display ───────────────────────────────────────────────────────────
    print(f"\nDetected Cities ({color}): {len(cities)}\n")
    for idx, c in enumerate(cities):
        print(f"{idx + 1}: (x={c[0]}, y={c[1]})")

    plt.figure(figsize=(16, 10))
    plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected Cities ({color}): {len(cities)}")
    plt.axis("off")
    plt.show()

    return cities


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Detect city nodes on a Ticket to Ride board image.")
    parser.add_argument("image", nargs="?", default="data/images/switzerland.jpg",
                        help="Path to board image (default: data/images/switzerland.jpg)")
    parser.add_argument("--color", choices=list(COLOR_PRESETS.keys()), default="orange",
                        help="Color preset to detect (default: orange)")
    parser.add_argument("--border-pct", type=float, default=0.03,
                        help="Fraction of border to exclude (default: 0.03)")
    parser.add_argument("--area-min", type=int, default=50,
                        help="Min component area in pixels (default: 50)")
    parser.add_argument("--area-max", type=int, default=1500,
                        help="Max component area in pixels (default: 1500)")
    parser.add_argument("--circularity-min", type=float, default=0.60,
                        help="Min circularity to accept (default: 0.60)")
    args = parser.parse_args()

    detect_cities(
        args.image,
        color=args.color,
        border_pct=args.border_pct,
        area_min=args.area_min,
        area_max=args.area_max,
        circularity_min=args.circularity_min,
    )


if __name__ == "__main__":
    main()
