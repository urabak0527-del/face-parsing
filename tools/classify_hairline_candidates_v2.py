from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter1d,
    label,
    median_filter,
)

ROOT = Path.home() / "hair-extraction"
BASE = ROOT / "outputs"

SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)

OUT = BASE / "hairline_classification_v2_001"

METHODS = ["direct_resize", "mean_letterbox"]

CORE_THRESHOLD = 192
CANDIDATE_THRESHOLD = 64

# Conservative diagnostic parameters.
CONNECTED_DISTANCE = 2.0
FLYAWAY_MAX_THICKNESS = 2.0
FLYAWAY_MIN_ELONGATION = 3.0

FOREHEAD_WIDTH_RATIO = 0.50
FOREHEAD_MIN_DEPTH = 8.0
FOREHEAD_MIN_FRACTION = 0.60
FOREHEAD_MIN_THICKNESS = 1.5
FOREHEAD_MAX_ASPECT = 2.2

COLORS = {
    "core": [255, 40, 40],
    "connected_flyaway": [30, 220, 80],
    "detached_flyaway": [40, 150, 255],
    "forehead_fp_candidate": [190, 60, 220],
    "ambiguous": [255, 210, 0],
}


def get_forehead_boundary(core, width):
    ys, xs = np.where(core)

    if len(xs) == 0:
        raise RuntimeError("Core is empty")

    center = (xs.min() + xs.max()) / 2
    half = (xs.max() - xs.min()) * FOREHEAD_WIDTH_RATIO / 2

    x0 = max(0, int(center - half))
    x1 = min(width, int(center + half))

    boundary = np.full(width, np.nan)

    for x in range(x0, x1):
        col = np.where(core[:, x])[0]
        if len(col):
            boundary[x] = col.max()

    valid = np.isfinite(boundary)

    if not valid.any():
        raise RuntimeError("No valid forehead boundary")

    indices = np.arange(width)

    boundary[~valid] = np.interp(
        indices[~valid],
        indices[valid],
        boundary[valid],
    )

    boundary = median_filter(boundary, size=21)
    boundary = gaussian_filter1d(boundary, sigma=8)

    return boundary, x0, x1


def component_geometry(mask):
    ys, xs = np.where(mask)

    area = len(xs)

    if area < 2:
        return {
            "area": area,
            "aspect_ratio": 1.0,
            "elongation": 1.0,
            "bbox_width": 1,
            "bbox_height": 1,
        }

    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)

    coords = np.column_stack((xs, ys)).astype(np.float64)
    covariance = np.cov(coords, rowvar=False)

    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0)

    elongation = float(
        np.sqrt(
            (eigenvalues[-1] + 1e-8)
            / (eigenvalues[0] + 1e-8)
        )
    )

    return {
        "area": int(area),
        "bbox_width": width,
        "bbox_height": height,
        "aspect_ratio": round(
            max(width, height) / max(1, min(width, height)), 3
        ),
        "elongation": round(elongation, 3),
    }


def classify_method(method, source):
    alpha_path = (
        BASE / "alpha_conversion_001"
        / method / "smoothstep" / "alpha_map.png"
    )

    alpha = np.asarray(
        Image.open(alpha_path).convert("L"),
        dtype=np.uint8,
    )

    height, width = alpha.shape

    if source.shape[:2] != alpha.shape:
        raise ValueError(f"Image size mismatch: {method}")

    core = alpha >= CORE_THRESHOLD
    candidate = (alpha >= CANDIDATE_THRESHOLD) & ~core

    if not core.any():
        raise RuntimeError(f"Empty core: {method}")

    distance = distance_transform_edt(~core)

    # Conservative near-core protection.
    connected = (
        candidate
        & (distance <= CONNECTED_DISTANCE)
    )

    # Analyze remaining candidates independently.
    far_candidates = candidate & ~connected

    components, count = label(far_candidates)

    boundary, x0, x1 = get_forehead_boundary(core, width)

    yy, xx = np.indices(alpha.shape)
    depth = yy - boundary[None, :]

    # Local radius within candidate regions.
    local_radius = distance_transform_edt(far_candidates)

    detached = np.zeros_like(candidate)
    forehead_fp = np.zeros_like(candidate)
    ambiguous = np.zeros_like(candidate)

    component_stats = []

    for component_id in range(1, count + 1):
        mask = components == component_id

        geometry = component_geometry(mask)

        values_alpha = alpha[mask]
        values_radius = local_radius[mask]
        values_distance = distance[mask]

        central = (xx >= x0) & (xx < x1)
        forehead_region = mask & central

        forehead_fraction = (
            float(forehead_region.sum() / mask.sum())
        )

        if forehead_region.any():
            mean_depth = float(depth[forehead_region].mean())
        else:
            mean_depth = None

        mean_alpha = float(values_alpha.mean())
        median_thickness = float(
            np.median(values_radius) * 2
        )

        mean_distance = float(values_distance.mean())

        # Protect thin, elongated detached structures.
        is_flyaway = (
            geometry["elongation"] >= FLYAWAY_MIN_ELONGATION
            and median_thickness <= FLYAWAY_MAX_THICKNESS
        )

        # Diagnostic only: never delete automatically.
        is_forehead_fp = (
            not is_flyaway
            and forehead_fraction >= FOREHEAD_MIN_FRACTION
            and mean_depth is not None
            and mean_depth >= FOREHEAD_MIN_DEPTH
            and geometry["aspect_ratio"] <= FOREHEAD_MAX_ASPECT
            and median_thickness >= FOREHEAD_MIN_THICKNESS
        )

        if is_flyaway:
            detached[mask] = True
            classification = "detached_flyaway"

        elif is_forehead_fp:
            forehead_fp[mask] = True
            classification = "forehead_fp_candidate"

        else:
            ambiguous[mask] = True
            classification = "ambiguous"

        component_stats.append({
            "id": int(component_id),
            **geometry,
            "mean_alpha": round(mean_alpha, 2),
            "median_local_thickness": round(
                median_thickness, 2
            ),
            "mean_distance_from_core": round(
                mean_distance, 2
            ),
            "forehead_fraction": round(
                forehead_fraction, 3
            ),
            "mean_forehead_depth": (
                round(mean_depth, 2)
                if mean_depth is not None else None
            ),
            "classification": classification,
        })

    # Build diagnostic overlay.
    visual = source.astype(np.float32).copy()

    masks = {
        "connected_flyaway": connected,
        "detached_flyaway": detached,
        "forehead_fp_candidate": forehead_fp,
        "ambiguous": ambiguous,
    }

    for name, mask in masks.items():
        color = np.array(COLORS[name], dtype=np.float32)
        visual[mask] = visual[mask] * 0.30 + color * 0.70

    visual[core] = (
        visual[core] * 0.30
        + np.array(COLORS["core"]) * 0.70
    )

    method_dir = OUT / method
    method_dir.mkdir(parents=True)

    Image.fromarray(
        np.clip(visual, 0, 255).astype(np.uint8)
    ).save(method_dir / "classification_overlay.png")

    all_masks = {
        "core": core,
        "connected_flyaway": connected,
        "detached_flyaway": detached,
        "forehead_fp_candidate": forehead_fp,
        "ambiguous": ambiguous,
    }

    for name, mask in all_masks.items():
        Image.fromarray(
            mask.astype(np.uint8) * 255
        ).save(method_dir / f"{name}.png")

    stats = {
        "image_size": [width, height],
        "core_pixels": int(core.sum()),
        "candidate_pixels": int(candidate.sum()),
        "connected_flyaway_pixels": int(connected.sum()),
        "detached_flyaway_pixels": int(detached.sum()),
        "forehead_fp_candidate_pixels": int(forehead_fp.sum()),
        "ambiguous_pixels": int(ambiguous.sum()),
        "far_component_count": int(count),
        "components": component_stats,
        "diagnostic_only": True,
        "automatic_removal": False,
    }

    return stats


def main():
    if OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite: {OUT}"
        )

    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    source = np.asarray(
        Image.open(SOURCE).convert("RGB"),
        dtype=np.uint8,
    )

    OUT.mkdir(parents=True)

    report = {
        "version": "Spatial Classification V2",
        "purpose": "Full-width spatial hair candidate classification",
        "diagnostic_only": True,
        "automatic_removal": False,
        "thresholds": {
            "core": CORE_THRESHOLD,
            "candidate": CANDIDATE_THRESHOLD,
            "connected_distance": CONNECTED_DISTANCE,
            "flyaway_min_elongation": FLYAWAY_MIN_ELONGATION,
            "flyaway_max_thickness": FLYAWAY_MAX_THICKNESS,
            "forehead_min_depth": FOREHEAD_MIN_DEPTH,
        },
        "methods": {},
    }

    for method in METHODS:
        print(f"\n===== {method} =====")

        stats = classify_method(method, source)
        report["methods"][method] = stats

        print(json.dumps(stats, indent=2))

    with open(
        OUT / "classification_v2_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n===== COMPLETE =====")
    print("Output:", OUT)


if __name__ == "__main__":
    main()
