from pathlib import Path
import csv
import json

import numpy as np
import tensorflow as tf
import tf_keras as keras
from PIL import Image

from grid_target_utils import (
    GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT,
    encode_yolo_label,
)
from train_dense_detector import load_split
from train_single_slot_detector import build_model, to_single_slot

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = (
    ROOT / "runs/dataset_analysis"
    / "train_diverse_160_manifest_v2.csv"
)
RUN_DIR = ROOT / "runs/diverse_160_giou_training"

EPOCHS = 30
BATCH_SIZE = 8
LEARNING_RATE = 1e-3
GIOU_WEIGHT = 2.0


def load_manifest_data():
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST}")

    with MANIFEST.open(newline="") as f:
        rows = list(csv.DictReader(f))

    ids = [row["image_id"] for row in rows]
    if len(rows) != 160 or len(set(ids)) != len(ids):
        raise ValueError(
            f"Expected 160 unique images; got {len(rows)} rows "
            f"and {len(set(ids))} unique IDs."
        )

    images, targets = [], []
    original_box_count = 0

    for row in rows:
        image_path = ROOT / row["image_path"]
        label_path = ROOT / row["label_path"]

        with Image.open(image_path) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)

        if gray.shape != (128, 160):
            raise ValueError(
                f"Unexpected image shape for {image_path}: {gray.shape}"
            )

        target, stats = encode_yolo_label(label_path)
        original_box_count += stats["boxes"]

        images.append(gray[..., None].astype(np.float32) / 255.0)
        targets.append(target)

    x = np.stack(images).astype(np.float32)
    y_four_slot = np.stack(targets).astype(np.float32)
    y = to_single_slot(y_four_slot)

    retained = int(y[..., 0].sum())

    print("\n=== DIVERSE TRAINING DATA ===")
    print("Manifest images:", len(x))
    print("Unique image IDs:", len(set(ids)))
    print("Original labelled boxes:", original_box_count)
    print("Boxes retained in single-slot targets:", retained)
    print("Boxes lost due to cell collisions:", original_box_count - retained)
    print("Image shape:", x.shape)
    print("Target shape:", y.shape)

    return x, y


def giou_detection_loss(y_true, y_pred):
    obj = y_true[..., 0]
    logits = y_pred[..., 0]

    # Binary cross-entropy, normalized separately for positives
    # and negatives so that the many empty cells do not dominate.
    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=obj, logits=logits
    )

    pos_count = tf.reduce_sum(obj, axis=[1, 2])
    neg_count = tf.reduce_sum(1.0 - obj, axis=[1, 2])

    pos_loss = (
        tf.reduce_sum(bce * obj, axis=[1, 2])
        / tf.maximum(pos_count, 1.0)
    )
    neg_loss = (
        tf.reduce_sum(bce * (1.0 - obj), axis=[1, 2])
        / tf.maximum(neg_count, 1.0)
    )
    objectness_loss = tf.reduce_mean(pos_loss + neg_loss)

    true_v = y_true[..., 1:5]
    pred_v = tf.sigmoid(y_pred[..., 1:5])

    rows = tf.cast(tf.range(GRID_ROWS)[None, :, None], tf.float32)
    cols = tf.cast(tf.range(GRID_COLS)[None, None, :], tf.float32)

    tx = (cols + true_v[..., 0]) / GRID_COLS
    ty = (rows + true_v[..., 1]) / GRID_ROWS
    tw, th = true_v[..., 2], true_v[..., 3]

    px = (cols + pred_v[..., 0]) / GRID_COLS
    py = (rows + pred_v[..., 1]) / GRID_ROWS
    pw, ph = pred_v[..., 2], pred_v[..., 3]

    tx1 = tf.clip_by_value(tx - tw / 2, 0.0, 1.0)
    ty1 = tf.clip_by_value(ty - th / 2, 0.0, 1.0)
    tx2 = tf.clip_by_value(tx + tw / 2, 0.0, 1.0)
    ty2 = tf.clip_by_value(ty + th / 2, 0.0, 1.0)

    px1 = tf.clip_by_value(px - pw / 2, 0.0, 1.0)
    py1 = tf.clip_by_value(py - ph / 2, 0.0, 1.0)
    px2 = tf.clip_by_value(px + pw / 2, 0.0, 1.0)
    py2 = tf.clip_by_value(py + ph / 2, 0.0, 1.0)

    intersection_w = tf.maximum(
        tf.minimum(tx2, px2) - tf.maximum(tx1, px1), 0.0
    )
    intersection_h = tf.maximum(
        tf.minimum(ty2, py2) - tf.maximum(ty1, py1), 0.0
    )
    intersection = intersection_w * intersection_h

    area_true = (tx2 - tx1) * (ty2 - ty1)
    area_pred = (px2 - px1) * (py2 - py1)
    union = area_true + area_pred - intersection
    iou = intersection / (union + 1e-7)

    enclosing_x1 = tf.minimum(tx1, px1)
    enclosing_y1 = tf.minimum(ty1, py1)
    enclosing_x2 = tf.maximum(tx2, px2)
    enclosing_y2 = tf.maximum(ty2, py2)
    enclosing_area = (
        (enclosing_x2 - enclosing_x1)
        * (enclosing_y2 - enclosing_y1)
    )

    giou = iou - (
        (enclosing_area - union) / (enclosing_area + 1e-7)
    )

    positive_count = tf.maximum(tf.reduce_sum(obj), 1.0)
    giou_loss = tf.reduce_sum((1.0 - giou) * obj) / positive_count

    # Retain a coordinate regression term as well.
    error = tf.abs(pred_v - true_v)
    delta = 0.1
    huber = tf.where(
        error <= delta,
        0.5 * tf.square(error),
        delta * (error - 0.5 * delta),
    )
    coordinate_count = tf.maximum(tf.reduce_sum(obj) * 4.0, 1.0)
    coordinate_loss = tf.reduce_sum(
        huber * obj[..., None]
    ) / coordinate_count

    return (
        objectness_loss
        + GIOU_WEIGHT * giou_loss
        + coordinate_loss
    )


def main():
    np.random.seed(42)
    tf.random.set_seed(42)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # Small, diverse training set from the manifest.
    x_train, y_train = load_manifest_data()

    # Use the complete validation set, not the 160-image sample.
    x_val, y_val_four_slot = load_split("val")
    y_val = to_single_slot(y_val_four_slot)

    model = build_model()
    expected = (None, GRID_ROWS, GRID_COLS, VALUES_PER_SLOT)

    if model.output_shape != expected:
        raise ValueError(
            f"Expected model output {expected}; got {model.output_shape}"
        )

    print("\nModel input:", model.input_shape)
    print("Model output:", model.output_shape)
    print("Parameters:", model.count_params())
    print("Training epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Validation images:", len(x_val))

    model.compile(
        optimizer=keras.optimizers.legacy.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=giou_detection_loss,
    )

    best_weights = RUN_DIR / "best.weights.h5"
    history_path = RUN_DIR / "history.csv"
    model_path = RUN_DIR / "single_slot_person_detector_trained.h5"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(history_path)),
    ]

    print("\nStarting diverse 160-image experiment...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    if not best_weights.exists():
        raise RuntimeError("No best-weights checkpoint was created.")

    model.load_weights(str(best_weights))
    model.save(str(model_path), include_optimizer=False)

    summary = {
        "training_images": int(len(x_train)),
        "validation_images": int(len(x_val)),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "best_validation_loss": float(min(history.history["val_loss"])),
        "parameters": int(model.count_params()),
        "model_path": str(model_path),
        "history_path": str(history_path),
        "note": (
            "Validation loss is not detection AP. "
            "Evaluate detections separately."
        ),
    }
    (RUN_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\n=== DIVERSE 160 TRAINING COMPLETE ===")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
