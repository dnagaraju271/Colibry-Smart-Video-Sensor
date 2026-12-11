from pathlib import Path
import json

import numpy as np
import tensorflow as tf
import tf_keras as keras

from train_diverse_160_giou import load_manifest_data
from train_dense_detector import load_split
from train_single_slot_detector import build_model, to_single_slot
from grid_target_utils import GRID_ROWS, GRID_COLS, SLOTS_PER_CELL, VALUES_PER_SLOT

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "runs/diverse_160_objectness_diagnostic"

EPOCHS = 30
BATCH_SIZE = 8
LEARNING_RATE = 1e-3


def objectness_loss(y_true, y_pred):
    # Only output channel 0 is trained in this diagnostic.
    obj = y_true[..., 0]
    logits = y_pred[..., 0]

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=obj,
        logits=logits,
    )

    positive_count = tf.reduce_sum(obj, axis=[1, 2])
    negative_count = tf.reduce_sum(1.0 - obj, axis=[1, 2])

    positive_loss = (
        tf.reduce_sum(bce * obj, axis=[1, 2])
        / tf.maximum(positive_count, 1.0)
    )
    negative_loss = (
        tf.reduce_sum(bce * (1.0 - obj), axis=[1, 2])
        / tf.maximum(negative_count, 1.0)
    )

    return tf.reduce_mean(positive_loss + negative_loss)


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -50, 50)))


def main():
    np.random.seed(47)
    tf.random.set_seed(47)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    # Training: use only the unique images in the diverse manifest.
    x_train, y_train_full = load_manifest_data()
    y_train = y_train_full[..., :1]

    # Validation: use every validation image, not the small sample.
    x_val, y_val_full = load_split("val")
    y_val = to_single_slot(y_val_full)[..., :1]

    print("\n=== OBJECTNESS TRAINING SETUP ===")
    print("Training images:", len(x_train))
    print("Validation images:", len(x_val))
    print("Training target shape:", y_train.shape)
    print("Validation target shape:", y_val.shape)

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.legacy.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=objectness_loss,
    )

    best_weights = RUN_DIR / "best.weights.h5"
    history_path = RUN_DIR / "history.csv"
    model_path = RUN_DIR / "objectness_diagnostic_model.h5"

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
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(history_path)),
    ]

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
        raise RuntimeError("No best checkpoint was created.")

    model.load_weights(str(best_weights))
    model.save(str(model_path), include_optimizer=False)

    # Evaluate person-cell classification on unseen validation images.
    raw = model.predict(x_val, batch_size=8, verbose=0)
    scores = sigmoid(raw[..., 0])

    positive = y_val[..., 0] > 0.5
    negative = ~positive

    print("\n=== UNSEEN VALIDATION: OBJECTNESS ONLY ===")
    print("Validation images:", len(x_val))
    print("Person target cells:", int(positive.sum()))
    print("Background cells:", int(negative.sum()))

    for name, values in [
        ("Person cells", scores[positive]),
        ("Background cells", scores[negative]),
    ]:
        print(f"\n{name}:")
        print("Mean confidence:", float(values.mean()))
        print("Median confidence:", float(np.median(values)))
        print("95th percentile:", float(np.percentile(values, 95)))
        print("Maximum confidence:", float(values.max()))

    print("\n=== CELL CLASSIFICATION THRESHOLDS ===")
    print("Threshold | TP | FP | FN | Precision | Recall")

    results = []
    for threshold in [0.10, 0.25, 0.40, 0.50, 0.60, 0.75]:
        predicted = scores >= threshold

        tp = int(np.sum(predicted & positive))
        fp = int(np.sum(predicted & negative))
        fn = int(np.sum(~predicted & positive))

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)

        print(
            f"{threshold:9.2f} | {tp:3d} | {fp:5d} | "
            f"{fn:3d} | {precision:.5f} | {recall:.5f}"
        )

        results.append({
            "threshold": threshold,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
        })

    summary = {
        "training_images": int(len(x_train)),
        "validation_images": int(len(x_val)),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "best_validation_loss": float(min(history.history["val_loss"])),
        "person_target_cells": int(positive.sum()),
        "background_cells": int(negative.sum()),
        "threshold_metrics": results,
        "model_path": str(model_path),
        "note": (
            "Cell classification diagnostic only; box coordinates were "
            "not trained. These metrics are not person-detection AP."
        ),
    }

    (RUN_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== OBJECTNESS TEST COMPLETE ===")
    print("Best epoch:", summary["best_epoch"])
    print("Best validation loss:", summary["best_validation_loss"])
    print("Diagnostic model:", model_path)
    print("Summary:", RUN_DIR / "summary.json")
    print("Reminder: this model is not a deployable detector.")


if __name__ == "__main__":
    main()
