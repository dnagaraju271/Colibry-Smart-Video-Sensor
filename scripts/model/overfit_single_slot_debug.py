import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_dense_detector import load_split
from grid_target_utils import (
    GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
)
from train_single_slot_detector import (
    build_model, single_slot_loss, to_single_slot
)

np.random.seed(42)
tf.random.set_seed(42)

x, y_original = load_split("train")
box_counts = y_original[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))

positive_ids = np.where(box_counts > 0)[0].copy()
empty_ids = np.where(box_counts == 0)[0].copy()

rng = np.random.default_rng(42)
rng.shuffle(positive_ids)
rng.shuffle(empty_ids)

if len(positive_ids) < 12 or len(empty_ids) < 4:
    raise RuntimeError("Not enough positive or empty images.")

indices = np.concatenate([positive_ids[:12], empty_ids[:4]])
x_small = x[indices]
y_small = to_single_slot(y_original[indices])

print("\nSelected images:", len(indices))
print("Positive images:", 12)
print("Empty images:", 4)
print("Person target cells:", int(y_small[..., 0].sum()))

model = build_model()
model.compile(
    optimizer=keras.optimizers.legacy.Adam(learning_rate=1e-3),
    loss=single_slot_loss,
)

history = model.fit(
    x_small,
    y_small,
    epochs=200,
    batch_size=4,
    shuffle=True,
    verbose=0,
)

raw = model.predict(x_small, batch_size=4, verbose=0)
p = raw.reshape(-1, GRID_ROWS, GRID_COLS, 5)
t = y_small

scores = 1.0 / (1.0 + np.exp(-np.clip(p[..., 0], -50, 50)))
positive = t[..., 0] > 0.5
negative = ~positive

print("\n=== SINGLE-SLOT OVERFIT TEST ===")
print("Initial loss:", float(history.history["loss"][0]))
print("Final loss:", float(history.history["loss"][-1]))
print("Best loss:", float(min(history.history["loss"])))

for name, values in [
    ("Person cells", scores[positive]),
    ("Background cells", scores[negative]),
]:
    print(f"\n{name}:")
    print("Mean confidence:", float(values.mean()))
    print("Median confidence:", float(np.median(values)))
    print("Maximum confidence:", float(values.max()))
    for threshold in [0.10, 0.25, 0.50, 0.75]:
        print(
            f"Count >= {threshold:.2f}:",
            int(np.sum(values >= threshold)),
        )

# Check localization at the assigned person cells.
_, row_idx, col_idx = np.where(positive)
true_values = t[positive][:, 1:5]
pred_values = 1.0 / (
    1.0 + np.exp(-np.clip(p[positive][:, 1:5], -50, 50))
)

def xyxy(values, rows, cols):
    cx = (cols + values[:, 0]) / GRID_COLS
    cy = (rows + values[:, 1]) / GRID_ROWS
    w, h = values[:, 2], values[:, 3]
    return np.stack([
        np.clip(cx - w / 2, 0, 1),
        np.clip(cy - h / 2, 0, 1),
        np.clip(cx + w / 2, 0, 1),
        np.clip(cy + h / 2, 0, 1),
    ], axis=1)

gt = xyxy(true_values, row_idx, col_idx)
pred = xyxy(pred_values, row_idx, col_idx)

overlap = np.maximum(
    np.minimum(gt[:, 2:], pred[:, 2:])
    - np.maximum(gt[:, :2], pred[:, :2]),
    0,
)
intersection = overlap[:, 0] * overlap[:, 1]
area_gt = np.prod(np.maximum(gt[:, 2:] - gt[:, :2], 0), axis=1)
area_pred = np.prod(np.maximum(pred[:, 2:] - pred[:, :2], 0), axis=1)
iou = intersection / np.maximum(
    area_gt + area_pred - intersection, 1e-9
)

print("\nLocalization:")
print("Coordinate MAE [x, y, width, height]:",
      np.mean(np.abs(pred_values - true_values), axis=0).tolist())
print("Mean IoU:", float(iou.mean()))
print("Median IoU:", float(np.median(iou)))
print("IoU >= 0.50:", int(np.sum(iou >= 0.50)), "/", len(iou))

print("\nIn-memory diagnostic only; no model was saved.")
