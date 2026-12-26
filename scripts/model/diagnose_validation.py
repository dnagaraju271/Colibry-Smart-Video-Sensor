from pathlib import Path

import numpy as np
import tf_keras as keras

from train_dense_detector import load_split
from grid_target_utils import GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    ROOT / "runs/deeper_detector_training"
    / "dense_person_grid_detector_trained.h5"
)

def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -50, 50)))

model = keras.models.load_model(str(MODEL_PATH), compile=False)
x, y = load_split("val")

raw = model.predict(x, batch_size=8, verbose=0)
shape = (-1, GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT)
p = raw.reshape(shape)
t = y.reshape(shape)

scores = sigmoid(p[..., 0])
positive = t[..., 0] > 0.5
negative = ~positive

def report(name, values):
    print(f"\n{name}: {len(values)} slots")
    print("Mean confidence:", float(values.mean()))
    print("Median confidence:", float(np.median(values)))
    print("Percentiles [50, 90, 95, 99, 100]:",
          np.percentile(values, [50, 90, 95, 99, 100]).tolist())
    for threshold in [0.01, 0.05, 0.10, 0.25, 0.50]:
        print(f"Scores >= {threshold:.2f}:",
              int(np.sum(values >= threshold)))

print("\n=== VALIDATION CONFIDENCE DIAGNOSTIC ===")
print("Validation images:", len(x))
print("Assigned person slots:", int(positive.sum()))
report("Person slots", scores[positive])
report("Background slots", scores[negative])

# Compare predicted boxes with ground truth at assigned person slots.
batch_i, row_i, col_i, slot_i = np.where(positive)
true_v = t[positive][:, 1:5]
pred_v = sigmoid(p[positive][:, 1:5])

def to_xyxy(v, rows, cols):
    cx = (cols + v[:, 0]) / GRID_COLS
    cy = (rows + v[:, 1]) / GRID_ROWS
    w = v[:, 2]
    h = v[:, 3]
    return np.stack([
        np.clip(cx - w / 2, 0, 1),
        np.clip(cy - h / 2, 0, 1),
        np.clip(cx + w / 2, 0, 1),
        np.clip(cy + h / 2, 0, 1),
    ], axis=1)

gt = to_xyxy(true_v, row_i, col_i)
pred = to_xyxy(pred_v, row_i, col_i)

inter_wh = np.maximum(
    np.minimum(gt[:, 2:], pred[:, 2:])
    - np.maximum(gt[:, :2], pred[:, :2]),
    0,
)
intersection = inter_wh[:, 0] * inter_wh[:, 1]
area_gt = np.prod(np.maximum(gt[:, 2:] - gt[:, :2], 0), axis=1)
area_pred = np.prod(np.maximum(pred[:, 2:] - pred[:, :2], 0), axis=1)
iou = intersection / np.maximum(
    area_gt + area_pred - intersection, 1e-9
)

print("\n=== ASSIGNED-BOX LOCALIZATION ===")
print("Coordinate MAE [x, y, width, height]:",
      np.mean(np.abs(pred_v - true_v), axis=0).tolist())
print("Mean IoU:", float(iou.mean()))
print("Median IoU:", float(np.median(iou)))
print("Boxes with IoU >= 0.50:",
      int(np.sum(iou >= 0.50)), "/", len(iou))
print("\nDiagnostic complete. No models were modified.")
