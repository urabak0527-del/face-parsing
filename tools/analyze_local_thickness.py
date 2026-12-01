from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import (
    median_filter,
    gaussian_filter1d,
    distance_transform_edt,
)

ROOT = Path.home() / "hair-extraction"
BASE = ROOT / "outputs"
SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)
OUT = BASE / "local_thickness_001"

CORE_THRESHOLD = 192
CANDIDATE_THRESHOLD = 64
CENTER_WIDTH_RATIO = 0.50

OUT.mkdir(parents=True, exist_ok=False)

source = np.asarray(
    Image.open(SOURCE).convert("RGB")
)

height, width = source.shape[:2]

for method in ["direct_resize", "mean_letterbox"]:
    alpha = np.asarray(
        Image.open(
            BASE / "alpha_conversion_001"
            / method / "smoothstep" / "alpha_map.png"
        ).convert("L")
    )

    core = alpha >= CORE_THRESHOLD

    ys, xs = np.where(core)

    center = (xs.min() + xs.max()) / 2
    half_width = (
        (xs.max() - xs.min())
        * CENTER_WIDTH_RATIO / 2
    )

    x_start = max(0, int(center - half_width))
    x_end = min(width, int(center + half_width))

    boundary = np.full(width, np.nan)

    for x in range(x_start, x_end):
        col = np.where(core[:, x])[0]
        if len(col):
            boundary[x] = col.max()

    valid = np.isfinite(boundary)
    indices = np.arange(width)

    boundary[~valid] = np.interp(
        indices[~valid],
        indices[valid],
        boundary[valid],
    )

    boundary = median_filter(boundary, size=21)
    boundary = gaussian_filter1d(boundary, sigma=8)

    yy, xx = np.indices(alpha.shape)
    depth = yy - boundary[None, :]

    candidate = (
        (xx >= x_start)
        & (xx < x_end)
        & (depth > 3)
        & (alpha >= CANDIDATE_THRESHOLD)
        & ~core
    )

    # Local radius inside candidate region.
    radius = distance_transform_edt(candidate)

    stats = {}

    for threshold in [2, 4]:
        thin = candidate & (radius <= threshold)
        thick = candidate & (radius >= threshold + 1)

        middle = candidate & ~thin & ~thick

        visual = source.astype(np.float32).copy()

        # Thin: possible hair strands
        visual[thin] = (
            visual[thin] * 0.30
            + np.array([30, 220, 80]) * 0.70
        )

        # Thick: possible broad false positives
        visual[thick] = (
            visual[thick] * 0.30
            + np.array([255, 50, 50]) * 0.70
        )

        # Middle: uncertain
        visual[middle] = (
            visual[middle] * 0.30
            + np.array([255, 210, 0]) * 0.70
        )

        path = (
            OUT / f"{method}_thickness_{threshold}.png"
        )

        Image.fromarray(
            np.clip(visual, 0, 255).astype(np.uint8)
        ).save(path)

        stats[str(threshold)] = {
            "thin_pixels": int(thin.sum()),
            "middle_pixels": int(middle.sum()),
            "thick_pixels": int(thick.sum()),
        }

    # Save numerical radius map.
    radius_visual = np.clip(
        radius * 20, 0, 255
    ).astype(np.uint8)

    Image.fromarray(radius_visual).save(
        OUT / f"{method}_radius_map.png"
    )

    print(method, stats)

print("COMPLETE:", OUT)
