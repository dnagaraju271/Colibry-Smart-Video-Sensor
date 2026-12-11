from pathlib import Path

import numpy as np
import tf_keras as keras

from train_dense_detector import load_split
from grid_target_utils import (
    GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = (
    ROOT / "runs/deeper_detector_training"
    / "dense_person_grid_detector_trained.h5"
)

def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -50, 50)))

def boxes_xyxy(values, rows, cols):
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

def evaluate_split(model, split):
    x, y = load_split(split)

    raw = model.predict(x, batch_size=8, verbose=0)
    shape = (
        -1, GRID_ROWS, GRID_COLS,
        SLOTS_PER_CELL, VALUES_PER_SLOT
    )
    p = raw.reshape(shape)
    t = y.reshape(shape)

    scores = sigmoid(p[..., 0])
    positive = t[..., 0] > 0.5
    negative = ~positive

    print(f"\n=== {split.upper()} RESULTS ===")
    print("Images:", len(x))
    print("Person boxes/slots:", int(positive.sum()))
    print("Background slots:", int(negative.sum()))

    for name, values in [
        ("Person confidence", scores[positive]),
        ("Background confidence", scores[negative]),
    ]:
        print(f"\n{name}:")
        print("  Mean:", float(values.mean()))
        print("  Median:", float(np.median(values)))
        print("  95th percentile:", float(np.percentile(values, 95)))
        print("  Maximum:", float(values.max()))
        print("  Count >= 0.10:", int(np.sum(values >= 0.10)))
        print("  Count >= 0.25:", int(np.sum(values >= 0.25)))

    batch_i, row_i, col_i, slot_i = np.where(positive)
    true_v = t[positive][:, 1:5]
    pred_v = sigmoid(p[positive][:, 1:5])

    gt = boxes_xyxy(true_v, row_i, col_i)
    pred = boxes_xyxy(pred_v, row_i, col_i)

    overlap_wh = np.maximum(
        np.minimum(gt[:, 2:], pred[:, 2:])
        - np.maximum(gt[:, :2], pred[:, :2]),
        0,
    )
    intersection = overlap_wh[:, 0] * overlap_wh[:, 1]

    area_gt = np.prod(np.maximum(gt[:, 2:] - gt[:, :2], 0), axis=1)
    area_pred = np.prod(np.maximum(pred[:, 2:] - pred[:, :2], 0), axis=1)
    iou = intersection / np.maximum(
        area_gt + area_pred - intersection, 1e-9
    )

    print("\nAssigned-box localization:")
    print("  Coordinate MAE [x, y, width, height]:",
          np.mean(np.abs(pred_v - true_v), axis=0).tolist())
    print("  Mean IoU:", float(iou.mean()))
    print("  Median IoU:", float(np.median(iou)))
    print("  IoU >= 0.50:", int(np.sum(iou >= 0.50)), "/", len(iou))

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    print("Loaded model:", MODEL_PATH)
    print("Parameters:", model.count_params())

    evaluate_split(model, "train")
    evaluate_split(model, "val")

    print("\nComparison complete. No models were modified.")

if __name__ == "__main__":
    main()
