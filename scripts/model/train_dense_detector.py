from pathlib import Path

import numpy as np
import tensorflow as tf
import tf_keras as keras
from PIL import Image

from grid_target_utils import (
    GRID_COLS,
    GRID_ROWS,
    SLOTS_PER_CELL,
    VALUES_PER_SLOT,
    encode_yolo_label,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset/coco_person_1000/processed"
INITIAL_MODEL = (
    ROOT / "tests/compiler_smoke/dense_detector_baseline"
    / "dense_person_grid_detector.h5"
)
RUN_DIR = ROOT / "runs/dense_detector_training"

EPOCHS = 30
BATCH_SIZE = 8
LEARNING_RATE = 1e-3


def load_split(split):
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    images_by_id = {p.stem: p for p in image_dir.glob("*.png")}
    labels_by_id = {p.stem: p for p in label_dir.glob("*.txt")}

    if set(images_by_id) != set(labels_by_id):
        missing_labels = sorted(set(images_by_id) - set(labels_by_id))
        missing_images = sorted(set(labels_by_id) - set(images_by_id))
        raise RuntimeError(
            f"{split}: image/label mismatch. "
            f"Missing labels: {missing_labels[:5]}; "
            f"missing images: {missing_images[:5]}"
        )

    image_arrays = []
    target_arrays = []
    box_count = 0

    for image_id in sorted(images_by_id):
        image_path = images_by_id[image_id]
        label_path = labels_by_id[image_id]

        with Image.open(image_path) as im:
            gray = np.asarray(im.convert("L"), dtype=np.uint8)

        if gray.shape != (128, 160):
            raise ValueError(
                f"{image_path}: expected (128, 160), got {gray.shape}"
            )

        target, stats = encode_yolo_label(label_path)
        box_count += stats["boxes"]

        # Input values are normalized to [0, 1].
        image_arrays.append(gray[..., None].astype(np.float32) / 255.0)
        target_arrays.append(target)

    x = np.stack(image_arrays).astype(np.float32)
    y = np.stack(target_arrays).astype(np.float32)

    print(
        f"{split}: {len(x)} images, {box_count} boxes, "
        f"images shape={x.shape}, targets shape={y.shape}"
    )
    return x, y


def dense_detector_loss(y_true, y_pred):
    # One object class: person.
    # Empty slots are negative examples, not another object class.
    shape = (
        -1, GRID_ROWS, GRID_COLS,
        SLOTS_PER_CELL, VALUES_PER_SLOT,
    )
    y_true = tf.reshape(y_true, shape)
    y_pred = tf.reshape(y_pred, shape)

    true_obj = y_true[..., 0]
    obj_logits = y_pred[..., 0]
    probabilities = tf.sigmoid(obj_logits)

    # Focal loss is evaluated at every prediction slot.
    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=true_obj,
        logits=obj_logits,
    )

    p_t = (
        true_obj * probabilities
        + (1.0 - true_obj) * (1.0 - probabilities)
    )

    # Standard binary focal-loss alpha weighting.
    alpha_t = true_obj * 0.25 + (1.0 - true_obj) * 0.75
    focal_weight = alpha_t * tf.square(1.0 - p_t)
    focal_loss = focal_weight * bce

    # Normalize each image's loss by its person-box count.
    # Empty images use 1 as the denominator so their no-person
    # supervision remains active.
    positive_count = tf.reduce_sum(true_obj, axis=[1, 2, 3])
    objectness_per_image = (
        tf.reduce_sum(focal_loss, axis=[1, 2, 3])
        / tf.maximum(positive_count, 1.0)
    )
    objectness_loss = tf.reduce_mean(objectness_per_image)

    # Keep coordinate regression restricted to actual person slots.
    pred_coords = tf.sigmoid(y_pred[..., 1:5])
    true_coords = y_true[..., 1:5]
    error = tf.abs(pred_coords - true_coords)

    delta = 0.1
    huber = tf.where(
        error <= delta,
        0.5 * tf.square(error),
        delta * (error - 0.5 * delta),
    )

    positive_mask = true_obj[..., None]
    coordinate_count = tf.maximum(
        tf.reduce_sum(true_obj) * 4.0, 1.0
    )
    box_loss = (
        tf.reduce_sum(huber * positive_mask)
        / coordinate_count
    )

    return objectness_loss + 5.0 * box_loss


def main():
    np.random.seed(42)
    tf.random.set_seed(42)
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    if not INITIAL_MODEL.exists():
        raise FileNotFoundError(
            f"Initial model not found: {INITIAL_MODEL}"
        )

    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")

    model = keras.models.load_model(
        str(INITIAL_MODEL),
        compile=False,
    )

    print("\nModel input:", model.input_shape)
    print("Model output:", model.output_shape)
    print("Parameters:", model.count_params())

    expected_output = (
        None, GRID_ROWS, GRID_COLS,
        SLOTS_PER_CELL * VALUES_PER_SLOT,
    )
    if model.output_shape != expected_output:
        raise ValueError(
            f"Expected model output {expected_output}, "
            f"got {model.output_shape}"
        )

    # Start confidence logits low to discourage background detections.
    final_layer = model.layers[-1]
    kernel, final_bias = final_layer.get_weights()
    final_bias[0::VALUES_PER_SLOT] = -4.0
    final_layer.set_weights([kernel, final_bias])
    print("Initialized objectness biases to -4.0")

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=dense_detector_loss,
    )

    best_weights = RUN_DIR / "best.weights.h5"
    history_csv = RUN_DIR / "history.csv"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_weights),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(history_csv)),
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

    # Save an uncompiled model for later quantization/compilation.
    export_model = keras.models.clone_model(model)
    export_model.set_weights(model.get_weights())

    export_path = RUN_DIR / "dense_person_grid_detector_trained.h5"
    export_model.save(str(export_path), include_optimizer=False)

    best_val_loss = min(history.history["val_loss"])
    print("\nTraining completed.")
    print("Best validation loss:", float(best_val_loss))
    print("Training history:", history_csv)
    print("Best weights:", best_weights)
    print("Export model:", export_path)
    print(
        "Note: validation loss is not detection mAP. "
        "Bounding-box accuracy still needs separate evaluation."
    )


if __name__ == "__main__":
    main()
