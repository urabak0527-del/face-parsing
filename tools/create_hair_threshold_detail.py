from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

BASE = Path.home() / "hair-extraction/outputs"
COMPARISON = BASE / "comparison_same_input_001"
INPUT = Path.home() / "frontier-chronicles-comfyui/assets/hairstyles/candidates/FC_Hair_Klein_Reference_001.png"
OUT = BASE / "threshold_detail_001"

if OUT.exists():
    raise FileExistsError(f"Output already exists: {OUT}")

OUT.mkdir(parents=True)

# 髪の生え際・頭頂部・左右の外周を含む範囲
CROP = (100, 0, 684, 560)
SCALE = 2
THRESHOLDS = [0.3, 0.5, 0.8]

original = Image.open(INPUT).convert("RGB").crop(CROP)
original = original.resize(
    (original.width * SCALE, original.height * SCALE),
    Image.Resampling.NEAREST
)

for method in ["direct_resize", "mean_letterbox"]:
    prob_path = COMPARISON / method / "03_hair_probability.png"
    prob = np.asarray(Image.open(prob_path).convert("L"), dtype=np.float32) / 255.0

    panels = [("Original", original)]

    for threshold in THRESHOLDS:
        mask = (prob >= threshold).astype(np.uint8) * 255
        mask_img = Image.fromarray(mask).crop(CROP)
        mask_img = mask_img.resize(
            (mask_img.width * SCALE, mask_img.height * SCALE),
            Image.Resampling.NEAREST
        ).convert("RGB")

        panels.append((f"Threshold {threshold}", mask_img))

    w, h = original.size
    label_h = 42
    sheet = Image.new("RGB", (w * 2, (h + label_h) * 2), "gray")
    draw = ImageDraw.Draw(sheet)

    for i, (label, panel) in enumerate(panels):
        x = (i % 2) * w
        y = (i // 2) * (h + label_h)
        draw.text((x + 8, y + 8), label, fill="white")
        sheet.paste(panel, (x, y + label_h))

    sheet.save(OUT / f"{method}_detail.png")

print(f"Created: {OUT}")
for p in sorted(OUT.glob("*.png")):
    print(p)
