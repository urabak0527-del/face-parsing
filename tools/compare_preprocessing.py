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

OUTPUT_DIR = ROOT / "outputs/klein_reference_001_mean_letterbox"

INPUT_SIZE = 512
NUM_CLASSES = 19
HAIR_CLASS = 17
PAD_COLOR = (124, 116, 104)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess(image):
    width, height = image.size

    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)

    new_width = round(width * scale)
    new_height = round(height * scale)

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR,
    )

    canvas = Image.new(
        "RGB",
        (INPUT_SIZE, INPUT_SIZE),
        PAD_COLOR,
    )

    left = (INPUT_SIZE - new_width) // 2
    top = (INPUT_SIZE - new_height) // 2

    canvas.paste(resized, (left, top))

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    tensor = transform(canvas).unsqueeze(0)

    metadata = {
        "original_width": width,
        "original_height": height,
        "resized_width": new_width,
        "resized_height": new_height,
        "pad_left": left,
        "pad_top": top,
        "pad_right": INPUT_SIZE - new_width - left,
        "pad_bottom": INPUT_SIZE - new_height - top,
        "padding_color": list(PAD_COLOR),
    }

    return tensor, metadata


@torch.no_grad()
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Image:", IMAGE_PATH)
    print("Checkpoint:", WEIGHT_PATH)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(IMAGE_PATH)

    if not WEIGHT_PATH.exists():
        raise FileNotFoundError(WEIGHT_PATH)

    image = Image.open(IMAGE_PATH).convert("RGB")

    model = BiSeNet(
        NUM_CLASSES,
        backbone_name="resnet34",
    )

    state = torch.load(
        WEIGHT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    result = model.load_state_dict(state, strict=True)

    print("Missing keys:", len(result.missing_keys))
    print("Unexpected keys:", len(result.unexpected_keys))

    model.to(device)
    model.eval()

    image_tensor, metadata = preprocess(image)
    image_tensor = image_tensor.to(device)

    logits = model(image_tensor)[0]

    probabilities = torch.softmax(logits, dim=1)[0]
    class_map = logits.argmax(dim=1)[0]

    # Remove letterbox padding before restoring original coordinates.
    left = metadata["pad_left"]
    top = metadata["pad_top"]

    width = metadata["resized_width"]
    height = metadata["resized_height"]

    class_crop = class_map[
        top:top + height,
        left:left + width,
    ]

    probability_crop = probabilities[
        HAIR_CLASS,
        top:top + height,
        left:left + width,
    ]

    restored_class = Image.fromarray(
        class_crop.cpu().numpy().astype(np.uint8)
    ).resize(
        image.size,
        Image.Resampling.NEAREST,
    )

    restored_probability = Image.fromarray(
        probability_crop.cpu().numpy().astype(np.float32),
        mode="F",
    ).resize(
        image.size,
        Image.Resampling.BILINEAR,
    )

    class_array = np.array(restored_class)
    probability_array = np.array(restored_probability)

    hair_mask = (class_array == HAIR_CLASS).astype(np.uint8) * 255

    # Save class map.
    restored_class.save(
        OUTPUT_DIR / "01_class_map.png"
    )

    # Save binary hair mask.
    Image.fromarray(hair_mask).save(
        OUTPUT_DIR / "02_hair_mask.png"
    )

    # Save hair probability.
    probability_visual = np.clip(
        probability_array * 255,
        0,
        255,
    ).astype(np.uint8)

    Image.fromarray(probability_visual).save(
        OUTPUT_DIR / "03_hair_probability.png"
    )

    # Save class overlay.
    palette = [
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
    ]

    overlay = np.array(image).astype(np.float32)
    color_map = np.array(palette, dtype=np.uint8)

    class_colors = color_map[class_array]

    overlay = (
        overlay * 0.55
        + class_colors.astype(np.float32) * 0.45
    )

    Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8)
    ).save(
        OUTPUT_DIR / "04_class_overlay.png"
    )

    unique, counts = np.unique(
        class_array,
        return_counts=True,
    )

    class_counts = {
        str(int(k)): int(v)
        for k, v in zip(unique, counts)
    }

    total_pixels = class_array.size
    hair_pixels = int(np.count_nonzero(hair_mask))

    metadata.update({
        "device": str(device),
        "hair_class": HAIR_CLASS,
        "total_pixels": total_pixels,
        "hair_pixels": hair_pixels,
        "hair_ratio_percent": (
            hair_pixels / total_pixels * 100
        ),
        "class_counts": class_counts,
        "probability_mean": float(probability_array.mean()),
        "probability_max": float(probability_array.max()),
    })

    with open(
        OUTPUT_DIR / "metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n===== RESULTS =====")
    print(json.dumps(
        metadata,
        ensure_ascii=False,
        indent=2,
    ))

    print("\nSaved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
