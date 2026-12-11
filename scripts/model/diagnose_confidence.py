from pathlib import Path

import numpy as np
import tf_keras as keras
from PIL import Image

from grid_target_utils import encode_yolo_label

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dataset/coco_person_1000/processed"
MODEL_PATH = (
    ROOT / "runs/dense_detector_training"
    / "dense_person_grid_detector_trained.h5"
)

model = keras.models.load_model(str(MODEL_PATH), compile=False)

label_dir = DATA / "labels/val"
image_dir = DATA / "images/val"

images = []
targets = []

for label_path in sorted(label_dir.glob("*.txt")):
    image_path = image_dir / f"{label_path.stem}.png"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as im:
        image = np.asarray(im.convert("L"), dtype=np.uint8)

    if image.shape != (128, 160):
        raise ValueError(f"Unexpected image shape: {image_path}")

    images.append(image[..., None].astype(np.float32) / 255.0)

    target, _ = encode_yolo_label(label_path)
    targets.append(target.reshape(32, 40, 4, 5)[..., 0])

x = np.stack(images)
y_obj = np.stack(targets)

print("Validation images:", len(x))
print("Model output:", model.output_shape)
print("Predicting...")

raw = model.predict(x, batch_size=8, verbose=1)
raw = raw.reshape(-1, 32, 40, 4, 5)

logits = np.clip(raw[..., 0], -50, 50)
scores = 1.0 / (1.0 + np.exp(-logits))

positive = scores[y_obj == 1]
negative = scores[y_obj == 0]

def report(name, values):
    print(f"\n{name} slots: {len(values)}")
    if not len(values):
        print("No slots")
        return

    print("Mean confidence:", round(float(values.mean()), 6))
    print("Median confidence:", round(float(np.median(values)), 6))

    for q in (50, 75, 90, 95, 99, 99.9):
        print(f"{q:g}th percentile:", round(float(np.percentile(values, q)), 6))

    for threshold in (0.25, 0.50, 0.75, 0.90):
        count = int(np.sum(values >= threshold))
        print(
            f"At or above {threshold:.2f}: "
            f"{count} ({100 * count / len(values):.3f}%)"
        )

report("Positive target", positive)
report("Background target", negative)

for threshold in (0.25, 0.50, 0.75, 0.90):
    print(
        f"\nAll slots >= {threshold:.2f}: "
        f"{int(np.sum(scores >= threshold))} / {scores.size}"
    )

print("\nDiagnostic complete. No files were modified.")
