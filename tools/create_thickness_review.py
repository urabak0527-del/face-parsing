from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path.home() / "hair-extraction"
OUT = ROOT / "outputs/local_thickness_benchmark_001"
SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)

source = Image.open(SOURCE).convert("RGB")
W, H = source.size

TILE_W = 392
TILE_H = 520
LABEL_H = 30

def resize(img):
    return img.resize((TILE_W, TILE_H), Image.Resampling.LANCZOS)

def heatmap(gray):
    v = np.asarray(gray, dtype=np.float32) / 255.0
    rgb = np.stack([
        np.clip(2 * v, 0, 1),
        np.clip(2 * v - 0.5, 0, 1),
        np.clip(1.5 - 2 * v, 0, 1),
    ], axis=2)
    return Image.fromarray((rgb * 255).astype(np.uint8))

def overlay_radius(radius_path, mask_path):
    radius = Image.open(radius_path).convert("L")
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0

    colored = np.asarray(heatmap(radius)).copy()
    base = np.asarray(source).copy()

    # Radius heatmap is shown only where the relevant mask exists.
    base[mask] = (
        base[mask] * 0.30 + colored[mask] * 0.70
    ).astype(np.uint8)

    return Image.fromarray(base)

def overlay_mask(mask_path, color):
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
    base = np.asarray(source).copy()
    c = np.array(color, dtype=np.float32)
    base[mask] = (
        base[mask] * 0.25 + c * 0.75
    ).astype(np.uint8)
    return Image.fromarray(base)

for method in ["direct_resize", "mean_letterbox"]:
    folder = OUT / method

    panels = [
        ("Candidate", overlay_mask(
            folder / "candidate_mask.png", (255, 220, 0)
        )),
        ("Global EDT", overlay_radius(
            folder / "global_edt_radius_map.png",
            folder / "candidate_mask.png",
        )),
        ("Skeleton EDT", overlay_radius(
            folder / "skeleton_edt_radius_map.png",
            folder / "skeleton_mask.png",
        )),
        ("Medial Axis", overlay_radius(
            folder / "medial_axis_radius_map.png",
            folder / "medial_axis_mask.png",
        )),
    ]

    sheet = Image.new(
        "RGB",
        (TILE_W * 4, TILE_H + LABEL_H),
        (35, 35, 35),
    )
    draw = ImageDraw.Draw(sheet)

    for i, (label, image) in enumerate(panels):
        x = i * TILE_W
        draw.text((x + 8, 7), label, fill=(255, 255, 255))
        sheet.paste(resize(image), (x, LABEL_H))

    path = OUT / f"{method}_thickness_review.png"
    sheet.save(path)
    print("SAVED:", path)

print("COMPLETE")
