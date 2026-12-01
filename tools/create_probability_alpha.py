from PIL import Image
from pathlib import Path
import json

ROOT = Path.home() / "hair-extraction"
SOURCE = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)

INPUT = ROOT / "outputs/comparison_same_input_001"
OUTPUT = ROOT / "outputs/alpha_conversion_001"

METHODS = [
    "direct_resize",
    "mean_letterbox",
]

# 入力確率値をアルファ値へ変換するカーブ
CURVES = {
    "linear": {
        "description": "alpha = probability",
        "low": 0.0,
        "high": 1.0,
    },
    "smoothstep": {
        "description": "Smooth transition from 0.15 to 0.85",
        "low": 0.15,
        "high": 0.85,
    },
    "threshold_feather": {
        "description": "Smooth transition from 0.25 to 0.55",
        "low": 0.25,
        "high": 0.55,
    },
}

BACKGROUNDS = {
    "black": (0, 0, 0),
    "gray": (128, 128, 128),
    "white": (255, 255, 255),
}


def smoothstep(value, low, high):
    t = max(0.0, min(1.0, (value - low) / (high - low)))
    return t * t * (3.0 - 2.0 * t)


def create_alpha(probability, curve):
    config = CURVES[curve]
    low = config["low"]
    high = config["high"]

    if curve == "linear":
        return probability

    return smoothstep(probability, low, high)


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Output directory already exists. Refusing to overwrite: {OUTPUT}"
        )

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    with Image.open(SOURCE) as image:
        source = image.convert("RGB")

    print("Source:", SOURCE)
    print("Source size:", source.size)
    print("Output:", OUTPUT)

    metadata = {
        "source": str(SOURCE),
        "source_size": source.size,
        "probability_encoding": "8-bit grayscale PNG, normalized by 255",
        "interpretation": (
            "Experimental probability-to-alpha mapping. "
            "Not physical hair transmittance."
        ),
        "curves": CURVES,
        "backgrounds": BACKGROUNDS,
        "methods": {},
    }

    OUTPUT.mkdir(parents=True)

    for method in METHODS:
        probability_path = (
            INPUT / method / "03_hair_probability.png"
        )

        if not probability_path.exists():
            raise FileNotFoundError(probability_path)

        with Image.open(probability_path) as image:
            if image.mode != "L":
                raise ValueError(
                    f"Expected grayscale L mode: {probability_path}"
                )

            if image.size != source.size:
                raise ValueError(
                    f"Size mismatch: {probability_path}"
                )

            probability_image = image.copy()

        probability_values = probability_image.load()

        method_dir = OUTPUT / method
        method_dir.mkdir()

        metadata["methods"][method] = {
            "input": str(probability_path),
            "input_extrema": probability_image.getextrema(),
        }

        print(f"\n===== {method} =====")

        for curve_name in CURVES:
            alpha_image = Image.new("L", source.size)
            alpha_pixels = alpha_image.load()

            for y in range(source.height):
                for x in range(source.width):
                    p = probability_values[x, y] / 255.0
                    alpha = create_alpha(p, curve_name)
                    alpha_pixels[x, y] = round(alpha * 255)

            rgba = source.copy()
            rgba.putalpha(alpha_image)

            curve_dir = method_dir / curve_name
            curve_dir.mkdir()

            rgba_path = curve_dir / "hair_rgba.png"
            alpha_path = curve_dir / "alpha_map.png"

            rgba.save(rgba_path)
            alpha_image.save(alpha_path)

            alpha_stats = {
                "min": alpha_image.getextrema()[0],
                "max": alpha_image.getextrema()[1],
                "mean": round(
                    sum(alpha_image.getdata())
                    / (source.width * source.height),
                    3,
                ),
                "opaque_pixels": sum(
                    1 for value in alpha_image.getdata()
                    if value == 255
                ),
                "transparent_pixels": sum(
                    1 for value in alpha_image.getdata()
                    if value == 0
                ),
            }

            for background_name, color in BACKGROUNDS.items():
                background = Image.new(
                    "RGBA", source.size, (*color, 255)
                )
                preview = Image.alpha_composite(background, rgba)

                preview.save(
                    curve_dir / f"preview_{background_name}.png"
                )

            metadata["methods"][method][curve_name] = {
                "alpha_statistics": alpha_stats,
                "rgba": str(rgba_path),
            }

            print(
                f"{curve_name}: "
                f"alpha mean={alpha_stats['mean']}, "
                f"opaque={alpha_stats['opaque_pixels']}, "
                f"transparent={alpha_stats['transparent_pixels']}"
            )

    with open(
        OUTPUT / "conversion_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n===== COMPLETE =====")
    print("Output:", OUTPUT)
    print("Methods:", len(METHODS))
    print("Curves:", len(CURVES))
    print("RGBA images:", len(METHODS) * len(CURVES))
    print("Preview images:", len(METHODS) * len(CURVES) * 3)


if __name__ == "__main__":
    main()
