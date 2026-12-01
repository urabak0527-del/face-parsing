from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (
    median_filter,
    gaussian_filter1d,
    label,
    binary_erosion,
)

ROOT = Path.home() / "hair-extraction"
BASE = ROOT / "outputs"
SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)
OUT = BASE / "hairline_classification_001"

CORE_THRESHOLD = 192
CANDIDATE_THRESHOLD = 64
CENTER_WIDTH_RATIO = 0.50

# Conservative diagnostic thresholds.
PROTECT_ASPECT = 2.2
PROTECT_MAX_AREA = 1200
REMOVE_MIN_AREA = 40
REMOVE_MAX_ASPECT = 1.8
REMOVE_MIN_DEPTH = 8
REMOVE_MAX_MEAN_ALPHA = 180
BOUNDARY_MARGIN = 3


def get_boundary(core, x_start, x_end):
    boundary = np.full(core.shape[1], np.nan)

    for x in range(x_start, x_end):
        ys = np.where(core[:, x])[0]
        if len(ys):
            boundary[x] = ys.max()

    valid = np.isfinite(boundary)
    indices = np.arange(len(boundary))

    if not valid.any():
        raise RuntimeError("No valid hairline points")

    boundary[~valid] = np.interp(
        indices[~valid],
        indices[valid],
        boundary[valid],
    )

    boundary = median_filter(boundary, size=21)
    boundary = gaussian_filter1d(boundary, sigma=8)

    return boundary


def main():
    if OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUT}"
        )

    source = np.asarray(
        Image.open(SOURCE).convert("RGB")
    )

    height, width = source.shape[:2]

    OUT.mkdir(parents=True)

    report = {
        "purpose": "Hairline candidate classification",
        "diagnostic_only": True,
        "core_threshold": CORE_THRESHOLD,
        "candidate_threshold": CANDIDATE_THRESHOLD,
        "methods": {},
    }

    for method in ["direct_resize", "mean_letterbox"]:
        alpha = np.asarray(
            Image.open(
                BASE / "alpha_conversion_001"
                / method / "smoothstep" / "alpha_map.png"
            ).convert("L")
        )

        if alpha.shape != (height, width):
            raise ValueError(f"Size mismatch: {method}")

        core = alpha >= CORE_THRESHOLD

        ys, xs = np.where(core)
        center = (xs.min() + xs.max()) / 2
        half_width = (
            (xs.max() - xs.min())
            * CENTER_WIDTH_RATIO / 2
        )

        x_start = max(0, int(center - half_width))
        x_end = min(width, int(center + half_width))

        boundary = get_boundary(core, x_start, x_end)

        yy, xx = np.indices(alpha.shape)

        depth = yy - boundary[None, :]

        candidate = (
            (xx >= x_start)
            & (xx < x_end)
            & (depth > BOUNDARY_MARGIN)
            & (alpha >= CANDIDATE_THRESHOLD)
            & ~core
        )

        components, count = label(candidate)

        protected = np.zeros_like(candidate)
        removal = np.zeros_like(candidate)
        uncertain = np.zeros_like(candidate)

        component_stats = []

        for component_id in range(1, count + 1):
            mask = components == component_id
            cy, cx = np.where(mask)

            area = len(cx)
            bbox_width = int(cx.max() - cx.min() + 1)
            bbox_height = int(cy.max() - cy.min() + 1)

            aspect = (
                max(bbox_width, bbox_height)
                / max(1, min(bbox_width, bbox_height))
            )

            mean_alpha = float(alpha[mask].mean())
            mean_depth = float(depth[mask].mean())
            min_depth = float(depth[mask].min())

            # Thin components close to the hairline:
            # protect as possible hair strands.
            is_protected = (
                aspect >= PROTECT_ASPECT
                and area <= PROTECT_MAX_AREA
                and min_depth <= 12
            )

            # Compact, low-confidence regions farther
            # into the forehead: removal candidates only.
            is_removal = (
                not is_protected
                and area >= REMOVE_MIN_AREA
                and aspect <= REMOVE_MAX_ASPECT
                and mean_depth >= REMOVE_MIN_DEPTH
                and mean_alpha < REMOVE_MAX_MEAN_ALPHA
            )

            if is_protected:
                protected[mask] = True
                category = "protect"
            elif is_removal:
                removal[mask] = True
                category = "remove_candidate"
            else:
                uncertain[mask] = True
                category = "uncertain"

            component_stats.append({
                "id": component_id,
                "area": area,
                "bbox_width": bbox_width,
                "bbox_height": bbox_height,
                "aspect_ratio": round(float(aspect), 3),
                "mean_alpha": round(mean_alpha, 2),
                "mean_depth": round(mean_depth, 2),
                "min_depth": round(min_depth, 2),
                "classification": category,
            })

        # Visualization:
        # Green = protect, Red = removal candidate,
        # Yellow = uncertain.
        visual = source.astype(np.float32).copy()

        colors = {
            "protect": np.array([30, 220, 80]),
            "remove": np.array([255, 45, 45]),
            "uncertain": np.array([255, 210, 0]),
        }

        for mask, color in [
            (protected, colors["protect"]),
            (removal, colors["remove"]),
            (uncertain, colors["uncertain"]),
        ]:
            visual[mask] = (
                visual[mask] * 0.30 + color * 0.70
            )

        visual = np.clip(visual, 0, 255).astype(np.uint8)

        edge = core & ~binary_erosion(core)
        visual[edge] = [255, 40, 40]

        result = Image.fromarray(visual)
        draw = ImageDraw.Draw(result)

        points = [
            (x, int(boundary[x]))
            for x in range(x_start, x_end)
        ]

        draw.line(
            points,
            fill=(255, 255, 0),
            width=3,
        )

        result.save(
            OUT / f"{method}_classification.png"
        )

        stats = {
            "core_pixels": int(core.sum()),
            "candidate_pixels": int(candidate.sum()),
            "protected_pixels": int(protected.sum()),
            "removal_candidate_pixels": int(removal.sum()),
            "uncertain_pixels": int(uncertain.sum()),
            "component_count": int(count),
            "components": component_stats,
        }

        report["methods"][method] = stats

        print(f"\n===== {method} =====")
        print(json.dumps(stats, indent=2))

    with open(
        OUT / "classification_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n===== COMPLETE =====")
    print("Output:", OUT)


if __name__ == "__main__":
    main()
