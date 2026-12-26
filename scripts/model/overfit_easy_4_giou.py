from pathlib import Path
import csv

import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_diverse_160_giou import (
    load_manifest_data,
    giou_detection_loss,
)
from train_single_slot_detector import build_model
from grid_target_utils import GRID_ROWS, GRID_COLS

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = (
    ROOT / "runs/dataset_analysis"
    / "train_diverse_160_manifest_v2.csv"
)

np.random.seed(45)
tf.random.set_seed(45)


def box_iou(true_v, pred_v, rows, cols):
    def convert(v):
        cx = (cols + v[:, 0]) / GRID_COLS
        cy = (rows + v[:, 1]) / GRID_ROWS
        w, h = v[:, 2], v[:, 3]
        return np.stack([
            np.clip(cx - w / 2, 0, 1),
            np.clip(cy - h / 2, 0, 1),
            np.clip(cx + w / 2, 0, 1),
            np.clip(cy + h / 2, 0, 1),
        ], axis=1)

    gt, pred = convert(true_v), convert(pred_v)
    overlap = np.maximum(
        np.minimum(gt[:, 2:], pred[:, 2:])
        - np.maximum(gt[:, :2], pred[:, :2]),
        0,
    )
    intersection = overlap[:, 0] * overlap[:, 1]
    area_gt = np.prod(gt[:, 2:] - gt[:, :2], axis=1)
    area_pred = np.prod(pred[:, 2:] - pred[:, :2], axis=1)
    return intersection / np.maximum(
        area_gt + area_pred - intersection, 1e-9
    )


def main():
    with MANIFEST.open(newline="") as f:
        rows = list(csv.DictReader(f))

    # Choose one small and one large single-person image, if available.
    singles = [r for r in rows if r["count_group"] == "one_person"]
    empties = [r for r in rows if r["count_group"] == "empty"]

    small = [r for r in singles if r["median_size_group"] == "small"]
    large = [r for r in singles if r["median_size_group"] == "large"]

    if not small or not large or len(empties) < 2:
        raise RuntimeError(
            "Could not find small-person, large-person, and empty images."
        )

    # Prefer distinct brightness bins for the two empty images.
    small_pick = sorted(small, key=lambda r: r["image_id"])[0]
    large_pick = sorted(large, key=lambda r: r["image_id"])[-1]
    empty_sorted = sorted(empties, key=lambda r: int(r["brightness_bin"]))
    empty_low = empty_sorted[0]
    empty_high = empty_sorted[-1]

    selected = [small_pick, large_pick, empty_low, empty_high]
    if len({r["image_id"] for r in selected}) != 4:
        raise RuntimeError("Selection contains duplicate images.")

    # load_manifest_data follows the manifest's row order, which is sorted
    # by image_id. Map those IDs to their corresponding array indices.
    x, y = load_manifest_data()
    id_to_index = {r["image_id"]: i for i, r in enumerate(rows)}
    indices = [id_to_index[r["image_id"]] for r in selected]
    xb, yb = x[indices], y[indices]

    print("\n=== CONTROLLED FOUR-IMAGE TEST ===")
    for r in selected:
        print(
            r["image_id"],
            "| type:", r["count_group"],
            "| size:", r["median_size_group"],
            "| position:", r["positions"],
            "| brightness bin:", r["brightness_bin"],
        )

    print("Images:", len(xb))
    print("Target person cells:", int(yb[..., 0].sum()))

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=5e-4),
        loss=giou_detection_loss,
    )

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor="loss",
            factor=0.5,
            patience=10,
            min_lr=1e-5,
            verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor="loss",
            patience=30,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        xb, yb,
        epochs=500,
        batch_size=2,
        shuffle=True,
        callbacks=callbacks,
        verbose=0,
    )

    print("\nBest training loss:", float(min(history.history["loss"])))
    print("Final recorded loss:", float(history.history["loss"][-1]))
    print("Best weights restored:", True)

    p = model.predict(xb, batch_size=2, verbose=0)
    p = p.reshape(-1, GRID_ROWS, GRID_COLS, 5)

    scores = 1 / (1 + np.exp(-np.clip(p[..., 0], -50, 50)))
    positive = yb[..., 0] > 0.5
    negative = ~positive

    for name, values in [
        ("Person cells", scores[positive]),
        ("Background cells", scores[negative]),
    ]:
        print(f"\n{name}:")
        print("Mean confidence:", float(values.mean()))
        print("Median confidence:", float(np.median(values)))
        print("Maximum confidence:", float(values.max()))
        print("Count >= 0.25:", int(np.sum(values >= 0.25)))
        print("Count >= 0.50:", int(np.sum(values >= 0.50)))

    _, rr, cc = np.where(positive)
    true_v = yb[positive][:, 1:5]
    pred_v = 1 / (1 + np.exp(-np.clip(p[positive][:, 1:5], -50, 50)))
    iou = box_iou(true_v, pred_v, rr, cc)

    print("\nAssigned-box localization:")
    print("Mean IoU:", float(iou.mean()))
    print("Median IoU:", float(np.median(iou)))
    print("IoU >= 0.50:", int(np.sum(iou >= 0.50)), "/", len(iou))

    print("\nTemporary test only. No model was saved.")


if __name__ == "__main__":
    main()
