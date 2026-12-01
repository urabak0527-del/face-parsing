from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path.home() / "hair-extraction"
BASE = ROOT / "outputs"
SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)
OUT = BASE / "spatial_cleanup_001"

original = np.asarray(
    Image.open(SOURCE).convert("RGB")
)

for method in ["direct_resize", "mean_letterbox"]:
    alpha = np.asarray(
        Image.open(
            BASE / "alpha_conversion_001"
            / method / "smoothstep" / "alpha_map.png"
        ).convert("L")
    )

    for variant in ["A_conservative", "B_aggressive"]:
        variant_dir = OUT / method / variant

        cleaned = np.asarray(
            Image.open(
                variant_dir / "alpha_map.png"
            ).convert("L")
        )

        changed = alpha != cleaned

        visual = original.copy()
        visual[changed] = (
            visual[changed].astype(np.float32) * 0.25
            + np.array([0, 255, 255]) * 0.75
        ).astype(np.uint8)

        Image.fromarray(visual).save(
            variant_dir / "actual_changed_region.png"
        )

        print(
            method,
            variant,
            "changed:", int(changed.sum()),
            "core preserved:",
            bool(np.all(cleaned[alpha >= 192] >= 192)),
        )

print("COMPLETE")
