from pathlib import Path
import csv

import numpy as np
import tf_keras as keras

from train_dense_detector import load_split
from grid_target_utils import GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "runs/single_slot_detector_training"
MODEL_PATH = RUN_DIR / "single_slot_person_detector_trained.h5"
HISTORY_PATH = RUN_DIR / "history.csv"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def report_scores(name, values):
    print(f"\n{name}: {len(values)} predictions")
    print("Mean:", float(values.mean()))
    print("Median:", float(np.median(values)))
    print("95th percentile:", float(np.percentile(values, 95)))
    print("Maximum:", float(values.max()))

    for threshold in [0.01, 0.05, 0.10, 0.25, 0.50]:
        print(
            f"Scores >= {threshold:.2f}:",
            int(np.sum(values >= threshold)),
        )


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


def inspect_split(model, split):
    x, y_original = load_split(split)

    # Keep the same slot-0 target used by the single-slot trainer.
    y = y_original.reshape(
        -1, GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
    )[..., 0, :]

    raw = model.predict(x, batch_size=8, verbose=0)
    p = raw.reshape(-1, GRID_ROWS, GRID_COLS, VALUES_PER_SLOT)

    positive = y[..., 0] > 0.5
    negative = ~positive
    scores = sigmoid(p[..., 0])

    print(f"\n=== {split.upper()} ===")
    print("Images:", len(x))
    print("Person target cells:", int(positive.sum()))

    report_scores("Person-cell confidence", scores[positive])
    report_scores("Background-cell confidence", scores[negative])

    print(
        "\nPer-image maximum confidence:",
        np.round(scores.max(axis=(1, 2)), 4).tolist(),
    )

    # Evaluate localization only at cells assigned a person target.
    _, rows, cols = np.where(positive)
    true_values = y[positive][:, 1:5]
    pred_values = sigmoid(p[positive][:, 1:5])

    gt = boxes_xyxy(true_values, rows, cols)
    pred = boxes_xyxy(pred_values, rows, cols)

    intersection_wh = np.maximum(
        np.minimum(gt[:, 2:], pred[:, 2:])
        - np.maximum(gt[:, :2], pred[:, :2]),
        0,
    )
    intersection = intersection_wh[:, 0] * intersection_wh[:, 1]

    area_gt = np.prod(np.maximum(gt[:, 2:] - gt[:, :2], 0), axis=1)
    area_pred = np.prod(np.maximum(pred[:, 2:] - pred[:, :2], 0), axis=1)

    iou = intersection / np.maximum(
        area_gt + area_pred - intersection, 1e-9
    )

    print("\nAssigned-box localization:")
    print(
        "Coordinate MAE [x, y, width, height]:",
        np.mean(np.abs(pred_values - true_values), axis=0).tolist(),
    )
    print("Mean IoU:", float(iou.mean()))
    print("Median IoU:", float(np.median(iou)))
    print("IoU >= 0.50:", int(np.sum(iou >= 0.50)), "/", len(iou))


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = keras.models.load_model(str(MODEL_PATH), compile=False)
    print("Model:", MODEL_PATH)
    print("Parameters:", model.count_params())

    for split in ("train", "val"):
        inspect_split(model, split)

    print("\n=== LAST FIVE TRAINING HISTORY ROWS ===")
    if HISTORY_PATH.exists():
        with HISTORY_PATH.open(newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows[-5:]:
            print(row)
    else:
        print("Training history not found:", HISTORY_PATH)

    print("\nDiagnostic complete. No models were changed.")


if __name__ == "__main__":
    main()
