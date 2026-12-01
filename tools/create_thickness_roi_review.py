from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

ROOT = Path.home() / "hair-extraction"
OUT = ROOT / "outputs/local_thickness_benchmark_001"

SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)

SCALE = 3
PADDING = 24

source = np.asarray(Image.open(SOURCE).convert("RGB"))

def overlay(base, mask, color, alpha=0.9):
    result = base.astype(np.float32).copy()
    result[mask] = (
        result[mask] * (1.0 - alpha)
        + np.array(color, dtype=np.float32) * alpha
    )
    return np.clip(result, 0, 255).astype(np.uint8)


def radius_color(radius, mask):
    result = source.copy()
    values = radius[mask]

    if len(values):
        scale = max(float(np.percentile(values, 95)), 1.0)
    else:
        scale = 1.0

    normalized = np.clip(radius / scale, 0, 1)

    color = np.zeros((*radius.shape, 3), dtype=np.uint8)
    color[..., 0] = (255 * normalized).astype(np.uint8)
    color[..., 1] = (220 * (1 - normalized)).astype(np.uint8)
    color[..., 2] = 255

    return overlay(result, mask, (255, 255, 255), 0.0) * (
        ~mask[..., None]
    ) + color * mask[..., None]


def make_panel(image, box):
    x0, y0, x1, y1 = box
    crop = image[y0:y1, x0:x1]
    crop = Image.fromarray(crop)

    return crop.resize(
        (crop.width * SCALE, crop.height * SCALE),
        Image.Resampling.NEAREST,
    )


for method in ["direct_resize", "mean_letterbox"]:
    folder = OUT / method

    candidate = np.asarray(
        Image.open(folder / "candidate_mask.png").convert("L")
    ) > 0

    yy, xx = np.where(candidate)

    if len(xx) == 0:
        raise RuntimeError(f"Empty candidate: {method}")

    x0 = max(0, int(xx.min()) - PADDING)
    x1 = min(source.shape[1], int(xx.max()) + PADDING + 1)
    y0 = max(0, int(yy.min()) - PADDING)
    y1 = min(source.shape[0], int(yy.max()) + PADDING + 1)

    box = (x0, y0, x1, y1)

    skeleton = np.asarray(
        Image.open(folder / "skeleton_mask.png").convert("L")
    ) > 0

    medial = np.asarray(
        Image.open(folder / "medial_axis_mask.png").convert("L")
    ) > 0

    global_radius = np.asarray(
        Image.open(folder / "global_edt_radius_map.png").convert("L")
    )

    # Candidate overlay
    candidate_view = overlay(source, candidate, (255, 210, 0), 0.65)

    # Global EDT: color-coded radius values
    global_view = source.copy()
    valid = candidate
    values = global_radius[valid].astype(np.float32)
    vmax = max(float(np.percentile(values, 95)), 1.0)
    v = np.clip(global_radius.astype(np.float32) / vmax, 0, 1)

    colors = np.zeros((*candidate.shape, 3), dtype=np.uint8)
    colors[..., 0] = (255 * v).astype(np.uint8)
    colors[..., 1] = (220 * (1 - v)).astype(np.uint8)
    colors[..., 2] = 255
    global_view[valid] = colors[valid]

    # Skeleton and medial axis are dilated only for visibility.
    skeleton_visible = binary_dilation(
        skeleton, iterations=1
    )
    medial_visible = binary_dilation(
        medial, iterations=1
    )

    skeleton_view = overlay(
        source, candidate, (255, 220, 0), 0.15
    )
    skeleton_view = overlay(
        skeleton_view, skeleton_visible, (0, 255, 255), 1.0
    )

    medial_view = overlay(
        source, candidate, (255, 220, 0), 0.15
    )
    medial_view = overlay(
        medial_view, medial_visible, (255, 50, 220), 1.0
    )

    panels = [
        ("Candidate", candidate_view),
        ("Global EDT radius", global_view),
        ("Skeleton EDT (cyan)", skeleton_view),
        ("Medial Axis (magenta)", medial_view),
    ]

    rendered = [
        (label, make_panel(image, box))
        for label, image in panels
    ]

    panel_w = rendered[0][1].width
    panel_h = rendered[0][1].height
    label_h = 34

    sheet = Image.new(
        "RGB",
        (panel_w * 4, panel_h + label_h),
        (30, 30, 30),
    )

    draw = ImageDraw.Draw(sheet)

    for i, (label, image) in enumerate(rendered):
        x = i * panel_w
        draw.text((x + 8, 10), label, fill=(255, 255, 255))
        sheet.paste(image, (x, label_h))

    path = OUT / f"{method}_thickness_roi_review.png"
    sheet.save(path)

    print("SAVED:", path)
    print("ROI:", box)
    print("Skeleton pixels:", int(skeleton.sum()))
    print("Medial axis pixels:", int(medial.sum()))

print("COMPLETE")
