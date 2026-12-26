from pathlib import Path
import numpy as np
import tf_keras as keras

import evaluate_fresh_coco_24px as evaluator

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "runs/mobilenet_npu_deeper_training/mobilenet_v1_person_detector.h5"

if not MODEL_PATH.is_file():
    raise SystemExit(f"Model not found: {MODEL_PATH}")

model = keras.models.load_model(str(MODEL_PATH), compile=False)
images, ground_truth = evaluator.load_validation_data()
ids = sorted(images)
x = np.stack([images[i] for i in ids]).astype(np.float32)

print("Model input:", model.input_shape)
print("Model output:", model.output_shape)
print("Validation images:", len(ids))
print("Ground-truth boxes:", sum(len(v) for v in ground_truth.values()))

raw = model.predict(x, batch_size=8, verbose=1)
logits = raw[..., 0]
scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))

print("\n=== OBJECTNESS CONFIDENCE ===")
print("Logit range:", float(logits.min()), "to", float(logits.max()))
print("Score quantiles [50%, 90%, 95%, 99%, max]:",
      np.quantile(scores, [0.5, 0.9, 0.95, 0.99, 1.0]).tolist())

for threshold in (0.005, 0.05, 0.10, 0.25):
    print(f"Cells with score >= {threshold}:",
          int(np.sum(scores >= threshold)))

# Decode predicted heights using this model's actual 8x10 grid.
rows, cols = raw.shape[1:3]
box_values = 1.0 / (1.0 + np.exp(-np.clip(raw[..., 1:5], -50, 50)))
heights_px = box_values[..., 3] * 128.0

print("\n=== PREDICTED BOX HEIGHTS ===")
print("Height quantiles in pixels [10%, 50%, 90%, 99%]:",
      np.quantile(heights_px, [0.1, 0.5, 0.9, 0.99]).tolist())
print("Cells with predicted height >= 24px:",
      int(np.sum(heights_px >= 24)))

valid_count = (
    (scores >= 0.005)
    & (heights_px >= 24)
    & (box_values[..., 2] > 0)
)
print("Cells passing confidence and height filters:",
      int(valid_count.sum()))

print("\n=== PER-IMAGE MAXIMUM CONFIDENCE ===")
max_per_image = scores.reshape(len(ids), -1).max(axis=1)
print("Quantiles [min, median, 90%, max]:",
      np.quantile(max_per_image, [0, 0.5, 0.9, 1]).tolist())
print("Images with max score >= 0.25:",
      int(np.sum(max_per_image >= 0.25)))
print("Images with max score >= 0.05:",
      int(np.sum(max_per_image >= 0.05)))

print("\n=== TOP 10 PREDICTIONS ===")
flat = np.argsort(scores.reshape(-1))[-10:][::-1]
for index in flat:
    image_i, cell_i = divmod(int(index), rows * cols)
    row, col = divmod(cell_i, cols)
    print({
        "image": ids[image_i],
        "row": row,
        "col": col,
        "score": float(scores[image_i, row, col]),
        "box_height_px": float(heights_px[image_i, row, col]),
    })
