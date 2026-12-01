from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import median_filter, gaussian_filter1d

ROOT = Path.home() / "hair-extraction"
SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)

BASE = ROOT / "outputs"
OUT = BASE / "local_hairline_001"

CORE_THRESHOLD = 192
CANDIDATE_THRESHOLD = 128

# Central forehead region only.
CENTER_WIDTH_RATIO = 0.50

OUT.mkdir(parents=True, exist_ok=False)

source = np.asarray(Image.open(SOURCE).convert("RGB"))

for method in ["direct_resize", "mean_letterbox"]:
    alpha = np.asarray(
        Image.open(
            BASE / "alpha_conversion_001"
            / method / "smoothstep" / "alpha_map.png"
        ).convert("L")
    )

    core = alpha >= CORE_THRESHOLD

    ys, xs = np.where(core)
    x_min, x_max = xs.min(), xs.max()

    center = (x_min + x_max) / 2
    half_width = (x_max - x_min) * CENTER_WIDTH_RATIO / 2

    x_start = int(center - half_width)
    x_end = int(center + half_width)

    boundary = np.full(alpha.shape[1], np.nan)

    for x in range(x_start, x_end):
        column = np.where(core[:, x])[0]

        if len(column):
            boundary[x] = column.max()

    valid = np.isfinite(boundary)

    indices = np.arange(len(boundary))
    boundary[~valid] = np.interp(
        indices[~valid],
        indices[valid],
        boundary[valid],
    )

    # Smooth local lower envelope.
    boundary = median_filter(boundary, size=21)
    boundary = gaussian_filter1d(boundary, sigma=8)

    yy, xx = np.indices(alpha.shape)

    # Diagnostic only: candidate region below hairline.
    face_side = (
        (xx >= x_start)
        & (xx < x_end)
        & (yy > boundary[None, :] + 3)
        & (alpha >= CANDIDATE_THRESHOLD)
        & ~core
    )

    # Visualization.
    visual = source.copy()

    # Candidate face-side pixels: cyan.
    visual[face_side] = (
        visual[face_side] * 0.35
        + np.array([0, 220, 230]) * 0.65
    ).astype(np.uint8)

    # Core: red outline.
    core_img = Image.fromarray(
        (core * 255).astype(np.uint8)
    )

    from scipy.ndimage import binary_erosion

    edge = core & ~binary_erosion(core)

    visual[edge] = [255, 40, 40]

    result = Image.fromarray(visual)
    draw = ImageDraw.Draw(result)

    line_points = [
        (x, int(boundary[x]))
        for x in range(x_start, x_end)
    ]

    draw.line(
        line_points,
        fill=(255, 255, 0),
        width=3,
    )

    result.save(
        OUT / f"{method}_hairline_diagnostic.png"
    )

    print(
        method,
        "candidate_pixels:", int(face_side.sum()),
        "core_pixels:", int(core.sum()),
    )

print("COMPLETE:", OUT)
