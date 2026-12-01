from pathlib import Path
import csv
import json

import numpy as np
from PIL import Image
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter1d,
    label,
    median_filter,
)
from skimage.morphology import skeletonize, medial_axis

ROOT = Path.home() / "hair-extraction"
BASE = ROOT / "outputs"
SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)
ALPHA_BASE = BASE / "alpha_conversion_001"
OUT = BASE / "local_thickness_benchmark_001"

CORE_THRESHOLD = 192
CANDIDATE_THRESHOLD = 64
CENTER_WIDTH_RATIO = 0.50
BOUNDARY_OFFSET = 3
CONNECTIVITY = np.ones((3, 3), dtype=np.uint8)


def percentile(values, q):
    if len(values) == 0:
        return None
    return float(np.percentile(values, q))


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "sample_count": 0,
            "radius_median": None,
            "diameter_median": None,
            "diameter_p10": None,
            "diameter_p90": None,
        }

    diameter = values * 2.0

    return {
        "sample_count": int(len(values)),
        "radius_median": float(np.median(values)),
        "diameter_median": float(np.median(diameter)),
        "diameter_p10": percentile(diameter, 10),
        "diameter_p90": percentile(diameter, 90),
    }


def save_radius_map(path, radius_map, mask):
    visual = np.zeros(mask.shape, dtype=np.uint8)
    visual[mask] = np.clip(
        radius_map[mask] * 32.0, 0, 255
    ).astype(np.uint8)
    Image.fromarray(visual).save(path)


def build_candidate(alpha):
    core = alpha >= CORE_THRESHOLD
    ys, xs = np.where(core)

    if len(xs) == 0:
        raise RuntimeError("Core mask is empty")

    height, width = alpha.shape

    center = (xs.min() + xs.max()) / 2.0
    half_width = (xs.max() - xs.min()) * CENTER_WIDTH_RATIO / 2.0

    x_start = max(0, int(center - half_width))
    x_end = min(width, int(center + half_width))

    boundary = np.full(width, np.nan, dtype=np.float64)

    for x in range(x_start, x_end):
        col = np.where(core[:, x])[0]
        if len(col):
            boundary[x] = col.max()

    valid = np.isfinite(boundary)
    indices = np.arange(width)

    if not np.any(valid):
        raise RuntimeError("No valid forehead boundary")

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
        & (depth > BOUNDARY_OFFSET)
        & (alpha >= CANDIDATE_THRESHOLD)
        & ~core
    )

    return candidate, core, boundary, (x_start, x_end)


def main():
    if OUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {OUT}"
        )

    source = np.asarray(Image.open(SOURCE).convert("RGB"))
    height, width = source.shape[:2]

    OUT.mkdir(parents=True, exist_ok=False)

    all_rows = []
    run_summary = {
        "version": "Local Thickness Benchmark 001",
        "diagnostic_only": True,
        "automatic_removal": False,
        "input": str(ALPHA_BASE),
        "source": str(SOURCE),
        "thresholds": {
            "core": CORE_THRESHOLD,
            "candidate": CANDIDATE_THRESHOLD,
            "center_width_ratio": CENTER_WIDTH_RATIO,
            "boundary_offset": BOUNDARY_OFFSET,
        },
        "methods": {},
    }

    for preprocessing in ["direct_resize", "mean_letterbox"]:
        alpha_path = (
            ALPHA_BASE / preprocessing / "smoothstep" / "alpha_map.png"
        )
        alpha = np.asarray(Image.open(alpha_path).convert("L"))

        if alpha.shape != (height, width):
            raise ValueError(
                f"Shape mismatch: source={source.shape}, alpha={alpha.shape}"
            )

        candidate, core, boundary, x_range = build_candidate(alpha)

        labels, component_count = label(
            candidate,
            structure=CONNECTIVITY,
        )

        # Baseline: EDT across the complete candidate mask.
        global_radius = distance_transform_edt(candidate)

        # Skeleton EDT: sample the baseline EDT only at skeleton pixels.
        skeleton = skeletonize(candidate)
        skeleton_radius = np.zeros(candidate.shape, dtype=np.float64)
        skeleton_radius[skeleton] = global_radius[skeleton]

        # Medial axis returns its own distance map.
        medial, medial_distance = medial_axis(
            candidate,
            return_distance=True,
            rng=0,
        )

        # Store maps for visual inspection.
        method_maps = {
            "global_edt": global_radius,
            "skeleton_edt": skeleton_radius,
            "medial_axis": medial_distance,
        }

        method_masks = {
            "global_edt": candidate,
            "skeleton_edt": skeleton,
            "medial_axis": medial,
        }

        # Component EDT is computed independently for each component.
        component_radius_map = np.zeros(
            candidate.shape, dtype=np.float64
        )

        component_records = []

        for component_id in range(1, component_count + 1):
            component = labels == component_id
            cy, cx = np.where(component)

            if len(cx) == 0:
                continue

            y0 = max(0, int(cy.min()) - 1)
            y1 = min(height, int(cy.max()) + 2)
            x0 = max(0, int(cx.min()) - 1)
            x1 = min(width, int(cx.max()) + 2)

            crop = component[y0:y1, x0:x1]
            local_radius = distance_transform_edt(crop)

            component_radius_map[y0:y1, x0:x1][crop] = (
                local_radius[crop]
            )

            component_records.append({
                "component_id": component_id,
                "area": int(component.sum()),
                "bbox_width": int(cx.max() - cx.min() + 1),
                "bbox_height": int(cy.max() - cy.min() + 1),
                "component_mask": component,
                "global_edt": summarize(global_radius[component]),
                "component_edt": summarize(local_radius[crop]),
                "skeleton_edt": summarize(
                    global_radius[component & skeleton]
                ),
                "medial_axis": summarize(
                    medial_distance[component & medial]
                ),
            })

        method_maps["component_edt"] = component_radius_map
        method_masks["component_edt"] = candidate

        method_names = [
            "global_edt",
            "component_edt",
            "skeleton_edt",
            "medial_axis",
        ]

        run_summary["methods"][preprocessing] = {
            "image_size": [width, height],
            "candidate_pixels": int(candidate.sum()),
            "component_count": int(component_count),
            "skeleton_pixels": int(skeleton.sum()),
            "medial_axis_pixels": int(medial.sum()),
            "x_range": [int(x_range[0]), int(x_range[1])],
            "measurements": {},
        }

        method_dir = OUT / preprocessing
        method_dir.mkdir()

        Image.fromarray(candidate.astype(np.uint8) * 255).save(
            method_dir / "candidate_mask.png"
        )
        Image.fromarray(core.astype(np.uint8) * 255).save(
            method_dir / "core_mask.png"
        )
        Image.fromarray(skeleton.astype(np.uint8) * 255).save(
            method_dir / "skeleton_mask.png"
        )
        Image.fromarray(medial.astype(np.uint8) * 255).save(
            method_dir / "medial_axis_mask.png"
        )

        for method_name in method_names:
            values = (
                method_maps[method_name][method_masks[method_name]]
            )
            summary = summarize(values)

            run_summary["methods"][preprocessing]["measurements"][
                method_name
            ] = summary

            save_radius_map(
                method_dir / f"{method_name}_radius_map.png",
                method_maps[method_name],
                method_masks[method_name],
            )

            for record in component_records:
                component_id = record["component_id"]
                stats = record[method_name]

                all_rows.append({
                    "preprocessing": preprocessing,
                    "component_id": component_id,
                    "area": record["area"],
                    "bbox_width": record["bbox_width"],
                    "bbox_height": record["bbox_height"],
                    "method": method_name,
                    **stats,
                })

        # Component-level metadata, excluding internal masks.
        component_json = []

        for record in component_records:
            component_json.append({
                key: value
                for key, value in record.items()
                if key != "component_mask"
            })

        with open(
            method_dir / "component_metrics.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(component_json, f, indent=2, ensure_ascii=False)

        print(
            preprocessing,
            "candidate_pixels=", int(candidate.sum()),
            "components=", component_count,
            "skeleton_pixels=", int(skeleton.sum()),
            "medial_axis_pixels=", int(medial.sum()),
        )

        for method_name in method_names:
            print(
                " ",
                method_name,
                run_summary["methods"][preprocessing][
                    "measurements"
                ][method_name],
            )

    csv_path = OUT / "component_thickness_comparison.csv"

    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(all_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(all_rows)

    with open(
        OUT / "benchmark_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)

    print()
    print("COMPLETE:", OUT)
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
