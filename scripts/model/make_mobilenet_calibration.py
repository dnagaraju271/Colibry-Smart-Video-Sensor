from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASETS = [
    ROOT / "dataset/coco_person_fresh/processed",
    ROOT / "dataset/coco_person_hardneg/processed",
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
rng = np.random.default_rng(42)

positive, negative = [], []

for dataset in DATASETS:
    image_root = dataset / "images" / "train"
    label_root = dataset / "labels" / "train"

    if not image_root.exists() or not label_root.exists():
        raise SystemExit(
            f"Expected training image/label folders not found:\n"
            f"{image_root}\n{label_root}"
        )

    for image_path in image_root.rglob("*"):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue

        label_path = label_root / (image_path.stem + ".txt")
        if not label_path.exists():
            continue

        lines = [
            line.strip()
            for line in label_path.read_text().splitlines()
            if line.strip()
        ]

        if lines:
            positive.append(image_path)
        else:
            negative.append(image_path)

print(f"Available positive images: {len(positive)}")
print(f"Available negative images: {len(negative)}")

n = min(300, len(positive), len(negative))
if n < 50:
    raise SystemExit(
        "Not enough labeled positive/negative images for balanced calibration. "
        "Check the dataset folders and label files."
    )

selected = (
    list(rng.choice(positive, size=n, replace=False))
    + list(rng.choice(negative, size=n, replace=False))
)
rng.shuffle(selected)

images = []
for path in selected:
    with Image.open(path) as im:
        im = im.convert("L").resize((160, 128), Image.Resampling.BILINEAR)
        images.append(np.asarray(im, dtype=np.float32)[..., None] / 255.0)

x_test = np.stack(images).astype(np.float32)

out = ROOT / "runs/mobilenet_npu_deeper_training_v2/calibration_balanced.npz"
out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, x_test=x_test)

print(f"Calibration shape: {x_test.shape}")
print(f"Value range: {x_test.min():.4f} to {x_test.max():.4f}")
print(f"Saved: {out}")
