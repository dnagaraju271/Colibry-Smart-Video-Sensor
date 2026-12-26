from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_dense_detector import dense_detector_loss, load_split
from grid_target_utils import (
    GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    ROOT / "tests/compiler_smoke/deeper_detector_baseline"
    / "deeper_person_detector.h5"
)

np.random.seed(42)
tf.random.set_seed(42)

x, y = load_split("train")
box_counts = y[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))

positive_ids = np.where(box_counts > 0)[0]
empty_ids = np.where(box_counts == 0)[0]

if len(positive_ids) < 8 or len(empty_ids) < 2:
    raise RuntimeError("Not enough positive and empty images.")

indices = np.concatenate([positive_ids[:8], empty_ids[:2]])
x_small = x[indices]
y_small = y[indices]

print("\nSelected images:", len(indices))
print("Positive images:", int(np.sum(box_counts[indices] > 0)))
print("Empty images:", int(np.sum(box_counts[indices] == 0)))
print("Person boxes:", int(box_counts[indices].sum()))

model = keras.models.load_model(str(MODEL_PATH), compile=False)

# Match the confidence-bias initialization used in previous tests.
head = model.layers[-1]
kernel, bias = head.get_weights()
bias[0::VALUES_PER_SLOT] = -4.0
head.set_weights([kernel, bias])

model.compile(
    optimizer=keras.optimizers.legacy.Adam(learning_rate=1e-3),
    loss=dense_detector_loss,
)

history = model.fit(
    x_small,
    y_small,
    epochs=150,
    batch_size=2,
    shuffle=True,
    verbose=0,
)

raw = model.predict(x_small, batch_size=2, verbose=0)
p = raw.reshape(
    -1, GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
)
t = y_small.reshape(
    -1, GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
)

scores = 1.0 / (1.0 + np.exp(-np.clip(p[..., 0], -50, 50)))
positive = t[..., 0] == 1
negative = ~positive

def report_scores(name, values):
    print(f"\n{name}: {len(values)} slots")
    print("Mean confidence:", float(values.mean()))
    print("Median confidence:", float(np.median(values)))
    print("Fraction >= 0.25:", float(np.mean(values >= 0.25)))
    print("Fraction >= 0.50:", float(np.mean(values >= 0.50)))

# Evaluate predicted boxes in their assigned target slots.
pos_indices = np.where(positive)
batch_idx, row_idx, col_idx, slot_idx = pos_indices

true_values = t[positive, 1:5] if False else t[..., 1:5][positive]
pred_values = 1.0 / (
    1.0 + np.exp(-np.clip(p[..., 1:5][positive], -50, 50))
)

def xyxy(values, rows, cols):
    cx = (cols + values[:, 0]) / GRID_COLS
    cy = (rows + values[:, 1]) / GRID_ROWS
    w = values[:, 2]
    h = values[:, 3]
    return np.stack([
        np.clip(cx - w / 2, 0, 1),
        np.clip(cy - h / 2, 0, 1),
        np.clip(cx + w / 2, 0, 1),
        np.clip(cy + h / 2, 0, 1),
    ], axis=1)

true_boxes = xyxy(true_values, row_idx, col_idx)
pred_boxes = xyxy(pred_values, row_idx, col_idx)

top_left = np.maximum(true_boxes[:, :2], pred_boxes[:, :2])
bottom_right = np.minimum(true_boxes[:, 2:], pred_boxes[:, 2:])
wh = np.maximum(bottom_right - top_left, 0)
intersection = wh[:, 0] * wh[:, 1]

area_true = (
    (true_boxes[:, 2] - true_boxes[:, 0])
    * (true_boxes[:, 3] - true_boxes[:, 1])
)
area_pred = (
    (pred_boxes[:, 2] - pred_boxes[:, 0])
    * (pred_boxes[:, 3] - pred_boxes[:, 1])
)
ious = intersection / np.maximum(area_true + area_pred - intersection, 1e-9)

print("\n=== DEEPER MODEL SMALL-SET TEST ===")
print("Parameters:", model.count_params())
print("Initial training loss:", float(history.history["loss"][0]))
print("Final training loss:", float(history.history["loss"][-1]))
print("Best training loss:", float(min(history.history["loss"])))
print("Person boxes evaluated:", len(ious))
print("Mean assigned-box IoU:", float(ious.mean()))
print("Median assigned-box IoU:", float(np.median(ious)))
print("Fraction of boxes with IoU >= 0.50:", float(np.mean(ious >= 0.50)))


# Measure box localization at the ground-truth assigned slots.
# This isolates coordinate quality from confidence thresholding.
batch_idx, row_idx, col_idx, slot_idx = np.where(positive)

true_values = t[..., 1:5][positive]
pred_values = 1.0 / (
    1.0 + np.exp(-np.clip(p[..., 1:5][positive], -50, 50))
)

def to_xyxy(values, rows, cols):
    cx = (cols + values[:, 0]) / GRID_COLS
    cy = (rows + values[:, 1]) / GRID_ROWS
    w = values[:, 2]
    h = values[:, 3]
    return np.stack([
        np.clip(cx - w / 2, 0, 1),
        np.clip(cy - h / 2, 0, 1),
        np.clip(cx + w / 2, 0, 1),
        np.clip(cy + h / 2, 0, 1),
    ], axis=1)

true_boxes = to_xyxy(true_values, row_idx, col_idx)
pred_boxes = to_xyxy(pred_values, row_idx, col_idx)

top_left = np.maximum(true_boxes[:, :2], pred_boxes[:, :2])
bottom_right = np.minimum(true_boxes[:, 2:], pred_boxes[:, 2:])
wh = np.maximum(bottom_right - top_left, 0)
intersection = wh[:, 0] * wh[:, 1]

area_true = (
    (true_boxes[:, 2] - true_boxes[:, 0])
    * (true_boxes[:, 3] - true_boxes[:, 1])
)
area_pred = (
    (pred_boxes[:, 2] - pred_boxes[:, 0])
    * (pred_boxes[:, 3] - pred_boxes[:, 1])
)
ious = intersection / np.maximum(area_true + area_pred - intersection, 1e-9)

print("\\n=== DEEPER MODEL LOCALIZATION ===")
print("Coordinate MAE [x, y, w, h]:",
      np.mean(np.abs(pred_values - true_values), axis=0).tolist())
print("Mean assigned-box IoU:", float(ious.mean()))
print("Median assigned-box IoU:", float(np.median(ious)))
print("Boxes with IoU >= 0.50:", int(np.sum(ious >= 0.50)), "/", len(ious))

report_scores("Person slots", scores[positive])
report_scores("Empty slots", scores[negative])

print("\nDiagnostic complete. No model files were saved or overwritten.")
