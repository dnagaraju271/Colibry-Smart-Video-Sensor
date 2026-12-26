import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_dense_detector import load_split
from train_single_slot_detector import build_model, to_single_slot
from grid_target_utils import (
    GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT
)

np.random.seed(42)
tf.random.set_seed(42)

BOX_WEIGHT = 10.0
NEGATIVE_WEIGHT = 1.0


def balanced_detection_loss(y_true, y_pred):
    obj = y_true[..., 0]
    logits = y_pred[..., 0]

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=obj, logits=logits
    )

    pos_count = tf.reduce_sum(obj, axis=[1, 2])
    # Keep the positive loss averaged over true person cells.
    pos_loss = (
        tf.reduce_sum(bce * obj, axis=[1, 2])
        / tf.maximum(pos_count, 1.0)
    )

    # Focus background supervision on the 64 hardest negative cells.
    negative_bce = tf.where(
        obj < 0.5,
        bce,
        tf.fill(tf.shape(bce), tf.cast(-1.0, bce.dtype)),
    )
    negative_bce = tf.reshape(
        negative_bce, [-1, GRID_ROWS * GRID_COLS]
    )
    hard_negatives = tf.math.top_k(
        negative_bce, k=64, sorted=False
    ).values
    neg_loss = tf.reduce_mean(
        tf.maximum(hard_negatives, 0.0), axis=1
    )

    objectness_loss = tf.reduce_mean(
        pos_loss + NEGATIVE_WEIGHT * neg_loss
    )

    pred_coords = tf.sigmoid(y_pred[..., 1:5])
    true_coords = y_true[..., 1:5]
    error = tf.abs(pred_coords - true_coords)

    delta = 0.1
    huber = tf.where(
        error <= delta,
        0.5 * tf.square(error),
        delta * (error - 0.5 * delta),
    )

    mask = obj[..., None]
    coord_count = tf.maximum(tf.reduce_sum(obj) * 4.0, 1.0)
    box_loss = tf.reduce_sum(huber * mask) / coord_count

    return objectness_loss + BOX_WEIGHT * box_loss


def iou_boxes(true_values, pred_values, rows, cols):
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

    gt = convert(true_values)
    pred = convert(pred_values)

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
    x, y_original = load_split("train")
    counts = y_original[..., 0::VALUES_PER_SLOT].sum(axis=(1, 2, 3))

    positive_ids = np.flatnonzero(counts > 0)
    empty_ids = np.flatnonzero(counts == 0)

    rng = np.random.default_rng(42)
    rng.shuffle(positive_ids)
    rng.shuffle(empty_ids)

    ids = np.concatenate([positive_ids[:12], empty_ids[:4]])
    xb = x[ids]
    yb = to_single_slot(y_original[ids])

    print("\nSelected images:", len(ids))
    print("Positive images:", 12)
    print("Empty images:", 4)
    print("Positive target cells:", int(yb[..., 0].sum()))
    print("Box weight:", BOX_WEIGHT)
    print("Negative loss weight:", NEGATIVE_WEIGHT)

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.legacy.Adam(learning_rate=1e-3),
        loss=balanced_detection_loss,
    )

    history = model.fit(
        xb, yb,
        epochs=300,
        batch_size=4,
        shuffle=True,
        verbose=0,
    )

    raw = model.predict(xb, batch_size=4, verbose=0)
    p = raw.reshape(-1, GRID_ROWS, GRID_COLS, 5)
    t = yb

    scores = 1.0 / (1.0 + np.exp(-np.clip(p[..., 0], -50, 50)))
    positive = t[..., 0] > 0.5
    negative = ~positive

    print("\n=== BALANCED-LOSS OVERFIT TEST ===")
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
        for threshold in [0.10, 0.25, 0.50]:
            print(
                f"Count >= {threshold:.2f}:",
                int(np.sum(values >= threshold)),
            )

    _, rows, cols = np.where(positive)
    true_values = t[positive][:, 1:5]
    pred_values = 1.0 / (
        1.0 + np.exp(-np.clip(p[positive][:, 1:5], -50, 50))
    )
    iou = iou_boxes(true_values, pred_values, rows, cols)

    print("\nLocalization:")
    print("Coordinate MAE [x, y, width, height]:",
          np.mean(np.abs(pred_values - true_values), axis=0).tolist())
    print("Mean IoU:", float(iou.mean()))
    print("Median IoU:", float(np.median(iou)))
    print("IoU >= 0.50:", int(np.sum(iou >= 0.50)), "/", len(iou))

    print("\nTemporary experiment finished. No model was saved.")


if __name__ == "__main__":
    main()
