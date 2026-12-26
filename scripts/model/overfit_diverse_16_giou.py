import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_diverse_160_giou import (
    load_manifest_data,
    giou_detection_loss,
)
from train_single_slot_detector import build_model
from grid_target_utils import GRID_ROWS, GRID_COLS

np.random.seed(43)
tf.random.set_seed(43)


def box_iou_for_assigned_cells(true_v, pred_v, rows, cols):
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

    gt = convert(true_v)
    pred = convert(pred_v)

    overlap = np.maximum(
        np.minimum(gt[:, 2:], pred[:, 2:])
        - np.maximum(gt[:, :2], pred[:, :2]),
        0,
    )
    intersection = overlap[:, 0] * overlap[:, 1]
    area_gt = np.prod(np.maximum(gt[:, 2:] - gt[:, :2], 0), axis=1)
    area_pred = np.prod(np.maximum(pred[:, 2:] - pred[:, :2], 0), axis=1)

    return intersection / np.maximum(
        area_gt + area_pred - intersection, 1e-9
    )


def main():
    x, y = load_manifest_data()

    counts = y[..., 0].sum(axis=(1, 2))
    positive_ids = np.flatnonzero(counts > 0)
    empty_ids = np.flatnonzero(counts == 0)

    rng = np.random.default_rng(43)
    rng.shuffle(positive_ids)
    rng.shuffle(empty_ids)

    if len(positive_ids) < 12 or len(empty_ids) < 4:
        raise RuntimeError(
            "The diverse manifest does not contain enough positive "
            "or empty images for this test."
        )

    indices = np.concatenate([positive_ids[:12], empty_ids[:4]])
    xb = x[indices]
    yb = y[indices]

    print("\n=== DIVERSE 16-IMAGE GIOU TEST ===")
    print("Unique images:", len(set(indices.tolist())))
    print("Images with people:", int(np.sum(counts[indices] > 0)))
    print("Empty images:", int(np.sum(counts[indices] == 0)))
    print("Person target cells:", int(yb[..., 0].sum()))

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=1e-3),
        loss=giou_detection_loss,
    )

    history = model.fit(
        xb,
        yb,
        epochs=200,
        batch_size=4,
        shuffle=True,
        verbose=0,
    )

    prediction = model.predict(xb, batch_size=4, verbose=0)
    p = prediction.reshape(-1, GRID_ROWS, GRID_COLS, 5)
    t = yb

    scores = 1.0 / (
        1.0 + np.exp(-np.clip(p[..., 0], -50, 50))
    )
    positive = t[..., 0] > 0.5
    negative = ~positive

    print("Initial loss:", float(history.history["loss"][0]))
    print("Best loss:", float(min(history.history["loss"])))
    print("Final loss:", float(history.history["loss"][-1]))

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

    _, rows, cols = np.where(positive)
    true_v = t[positive][:, 1:5]
    pred_v = 1.0 / (
        1.0 + np.exp(-np.clip(p[positive][:, 1:5], -50, 50))
    )
    iou = box_iou_for_assigned_cells(true_v, pred_v, rows, cols)

    print("\nLocalization:")
    print(
        "Coordinate MAE [x, y, width, height]:",
        np.mean(np.abs(pred_v - true_v), axis=0).tolist(),
    )
    print("Mean assigned-box IoU:", float(iou.mean()))
    print("Median assigned-box IoU:", float(np.median(iou)))
    print("IoU >= 0.50:", int(np.sum(iou >= 0.50)), "/", len(iou))

    print("\nTemporary experiment only. No model was saved.")


if __name__ == "__main__":
    main()
