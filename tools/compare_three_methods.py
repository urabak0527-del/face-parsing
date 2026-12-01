import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms

from models.bisenet import BiSeNet


ROOT = Path.home() / "hair-extraction"
IMAGE_PATH = (
    Path.home()
    / "frontier-chronicles-comfyui/assets/hairstyles/candidates/"
    / "FC_Hair_Klein_Reference_001.png"
)
WEIGHT_PATH = Path("weights/resnet34.pt")
OUTPUT_DIR = ROOT / "outputs/comparison_same_input_001"

SIZE = 512
NUM_CLASSES = 19
HAIR_CLASS = 17
PAD_COLOR = (124, 116, 104)

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

METHODS = {
    "direct_resize": None,
    "black_letterbox": (0, 0, 0),
    "mean_letterbox": PAD_COLOR,
}

PALETTE = np.array([
    (0, 0, 0),
    (255, 224, 189),
    (120, 80, 60),
    (120, 80, 60),
    (40, 120, 220),
    (40, 120, 220),
    (80, 80, 80),
    (180, 120, 80),
    (180, 120, 80),
    (255, 0, 255),
    (180, 100, 80),
    (220, 80, 100),
    (200, 60, 80),
    (200, 60, 80),
    (255, 190, 150),
    (100, 100, 100),
    (80, 120, 200),
    (40, 220, 80),
    (255, 220, 0),
], dtype=np.uint8)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_tensor(image):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return transform(image).unsqueeze(0)


def prepare(image, pad_color):
    original_w, original_h = image.size

    if pad_color is None:
        canvas = image.resize(
            (SIZE, SIZE),
            Image.Resampling.BILINEAR,
        )
        metadata = {
            "mode": "direct_resize",
            "resized_width": SIZE,
            "resized_height": SIZE,
            "pad_left": 0,
            "pad_top": 0,
        }
    else:
        scale = min(SIZE / original_w, SIZE / original_h)
        new_w = round(original_w * scale)
        new_h = round(original_h * scale)

        resized = image.resize(
            (new_w, new_h),
            Image.Resampling.BILINEAR,
        )

        canvas = Image.new(
            "RGB",
            (SIZE, SIZE),
            pad_color,
        )

        left = (SIZE - new_w) // 2
        top = (SIZE - new_h) // 2
        canvas.paste(resized, (left, top))

        metadata = {
            "mode": "letterbox",
            "resized_width": new_w,
            "resized_height": new_h,
            "pad_left": left,
            "pad_top": top,
            "pad_right": SIZE - new_w - left,
            "pad_bottom": SIZE - new_h - top,
            "padding_color": list(pad_color),
        }

    return make_tensor(canvas), metadata


def restore(class_map, hair_probability, metadata, original_size):
    left = metadata["pad_left"]
    top = metadata["pad_top"]
    width = metadata["resized_width"]
    height = metadata["resized_height"]

    class_crop = class_map[top:top + height, left:left + width]
    probability_crop = hair_probability[
        top:top + height, left:left + width
    ]

    class_image = Image.fromarray(class_crop.astype(np.uint8))
    probability_image = Image.fromarray(
        probability_crop.astype(np.float32),
        mode="F",
    )

    class_image = class_image.resize(
        original_size,
        Image.Resampling.NEAREST,
    )
    probability_image = probability_image.resize(
        original_size,
        Image.Resampling.BILINEAR,
    )

    return (
        np.array(class_image),
        np.array(probability_image, dtype=np.float32),
    )


def save_outputs(image, class_map, probability, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)

    Image.fromarray(class_map).save(
        output_dir / "01_class_map.png"
    )

    mask = (class_map == HAIR_CLASS).astype(np.uint8) * 255
    Image.fromarray(mask).save(
        output_dir / "02_hair_mask.png"
    )

    probability_u8 = np.clip(
        probability * 255, 0, 255
    ).astype(np.uint8)

    Image.fromarray(probability_u8).save(
        output_dir / "03_hair_probability.png"
    )

    original = np.asarray(image, dtype=np.float32)
    colors = PALETTE[class_map].astype(np.float32)

    overlay = original * 0.55 + colors * 0.45

    Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8)
    ).save(output_dir / "04_class_overlay.png")


def calculate_metrics(results):
    names = list(results)
    metrics = {}

    for name, result in results.items():
        mask = result["mask"]
        probability = result["probability"]

        metrics[name] = {
            "hair_pixels": int(mask.sum()),
            "hair_ratio_percent": float(mask.mean() * 100),
            "probability_mean": float(probability.mean()),
            "probability_max": float(probability.max()),
            "class_counts": {
                str(int(k)): int(v)
                for k, v in zip(*np.unique(
                    result["class_map"],
                    return_counts=True,
                ))
            },
        }

    pairwise = {}

    for i, name_a in enumerate(names):
        for name_b in names[i + 1:]:
            a = results[name_a]["mask"]
            b = results[name_b]["mask"]

            intersection = int(np.logical_and(a, b).sum())
            union = int(np.logical_or(a, b).sum())
            only_a = int(np.logical_and(a, ~b).sum())
            only_b = int(np.logical_and(b, ~a).sum())

            pairwise[f"{name_a}_vs_{name_b}"] = {
                "intersection": intersection,
                "union": union,
                "iou": intersection / union if union else 1.0,
                "precision_a_vs_b": (
                    intersection / int(a.sum()) if a.sum() else 1.0
                ),
                "recall_a_vs_b": (
                    intersection / int(b.sum()) if b.sum() else 1.0
                ),
                "only_a_pixels": only_a,
                "only_b_pixels": only_b,
            }

    return metrics, pairwise


@torch.no_grad()
def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output already exists; refusing to overwrite: {OUTPUT_DIR}"
        )

    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(IMAGE_PATH)

    if not WEIGHT_PATH.is_file():
        raise FileNotFoundError(WEIGHT_PATH)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    image = Image.open(IMAGE_PATH).convert("RGB")

    print("Input:", IMAGE_PATH)
    print("Input size:", image.size)
    print("Input SHA256:", sha256(IMAGE_PATH))
    print("Checkpoint SHA256:", sha256(WEIGHT_PATH))
    print("Device:", device)

    model = BiSeNet(
        NUM_CLASSES,
        backbone_name="resnet34",
    )

    state = torch.load(
        WEIGHT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    load_result = model.load_state_dict(state, strict=True)

    print("Missing keys:", len(load_result.missing_keys))
    print("Unexpected keys:", len(load_result.unexpected_keys))

    model.to(device)
    model.eval()

    results = {}
    preprocessing = {}

    for method, pad_color in METHODS.items():
        print(f"\n===== {method} =====")

        tensor, metadata = prepare(image, pad_color)
        logits = model(tensor.to(device))[0]

        class_map = logits.argmax(dim=1)[0].cpu().numpy()
        probabilities = torch.softmax(logits, dim=1)[0]
        hair_probability = probabilities[HAIR_CLASS].cpu().numpy()

        restored_class, restored_probability = restore(
            class_map,
            hair_probability,
            metadata,
            image.size,
        )

        mask = restored_class == HAIR_CLASS

        results[method] = {
            "class_map": restored_class,
            "probability": restored_probability,
            "mask": mask,
        }

        method_dir = OUTPUT_DIR / method
        save_outputs(
            image,
            restored_class,
            restored_probability,
            method_dir,
        )

        preprocessing[method] = metadata

        print("Hair pixels:", int(mask.sum()))
        print("Hair ratio:", float(mask.mean() * 100))

    metrics, pairwise = calculate_metrics(results)

    report = {
        "input": {
            "path": str(IMAGE_PATH),
            "width": image.width,
            "height": image.height,
            "mode": "RGB",
            "sha256": sha256(IMAGE_PATH),
        },
        "checkpoint": {
            "path": str(WEIGHT_PATH.resolve()),
            "sha256": sha256(WEIGHT_PATH),
            "backbone": "resnet34",
            "strict_loading": True,
        },
        "inference": {
            "device": str(device),
            "input_size": SIZE,
            "num_classes": NUM_CLASSES,
            "hair_class": HAIR_CLASS,
            "class_dimension": 1,
            "softmax_dimension": 1,
            "methods": preprocessing,
        },
        "metrics": metrics,
        "pairwise_comparison": pairwise,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_DIR / "comparison_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n===== COMPARISON =====")
    print(json.dumps(
        {"metrics": metrics, "pairwise": pairwise},
        ensure_ascii=False,
        indent=2,
    ))
    print("\nSaved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
