import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_dense_detector import (
    INITIAL_MODEL,
    VALUES_PER_SLOT,
    dense_detector_loss,
    load_split,
)

ROWS, COLS, SLOTS, VALUES = 32, 40, 4, 5

x, y = load_split("train")
box_counts = y[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))

positive_ids = np.where(box_counts > 0)[0]
empty_ids = np.where(box_counts == 0)[0]

indices = np.concatenate([positive_ids[:8], empty_ids[:2]])
xb = x[indices]
yb = y[indices]

model = keras.models.load_model(str(INITIAL_MODEL), compile=False)

head = model.layers[-1]
kernel, bias = head.get_weights()
bias[0::VALUES_PER_SLOT] = -4.0
head.set_weights([kernel, bias])

model.compile(
    optimizer=keras.optimizers.legacy.Adam(learning_rate=1e-3),
    loss=dense_detector_loss,
)

history = model.fit(
    xb, yb,
    epochs=100,
    batch_size=2,
    shuffle=True,
    verbose=0,
)

pred = model.predict(xb, batch_size=2, verbose=0)

t = yb.reshape(-1, ROWS, COLS, SLOTS, VALUES)
p = pred.reshape(-1, ROWS, COLS, SLOTS, VALUES)

positive = t[..., 0] == 1
batch_i, row_i, col_i, slot_i = np.where(positive)

if len(batch_i) == 0:
    raise RuntimeError("No positive slots selected.")

true = t[positive]
predicted = 1.0 / (
    1.0 + np.exp(-np.clip(p[positive], -50, 50))
)

# Convert target and predicted values to image-normalized xyxy boxes.
def boxes_from_values(values, rows, cols):
    cx = (cols + values[:, 1]) / COLS
    cy = (rows + values[:, 2]) / ROWS
    w = values[:, 3]
    h = values[:, 4]

    return np.stack([
        np.clip(cx - w / 2, 0, 1),
        np.clip(cy - h / 2, 0, 1),
        np.clip(cx + w / 2, 0, 1),
        np.clip(cy + h / 2, 0, 1),
    ], axis=1)

true_boxes = boxes_from_values(true, row_i, col_i)
pred_boxes = boxes_from_values(predicted, row_i, col_i)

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
iou = intersection / np.maximum(area_true + area_pred - intersection, 1e-9)

target_coords = true[:, 1:5]
pred_coords = predicted[:, 1:5]

scores = 1.0 / (
    1.0 + np.exp(-np.clip(p[..., 0], -50, 50))
)
positive_scores = scores[positive]
empty_scores = scores[~positive]

print("\n=== SMALL-SET LOCALIZATION DIAGNOSTIC ===")
print("Training loss initially:", float(history.history["loss"][0]))
print("Training loss finally:", float(history.history["loss"][-1]))
print("Person boxes evaluated:", len(iou))
print("Coordinate MAE [x, y, w, h]:",
      np.mean(np.abs(pred_coords - target_coords), axis=0).tolist())
print("Mean box IoU:", float(iou.mean()))
print("Median box IoU:", float(np.median(iou)))
print("Fraction of boxes with IoU >= 0.50:",
      float(np.mean(iou >= 0.50)))
print("Person-slot mean confidence:", float(positive_scores.mean()))
print("Empty-slot mean confidence:", float(empty_scores.mean()))
print("Person slots >= 0.25:", int(np.sum(positive_scores >= 0.25)))
print("Empty slots >= 0.25:", int(np.sum(empty_scores >= 0.25)))
print("\nDiagnostic only. No trained model was saved.")
